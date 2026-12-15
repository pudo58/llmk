//! Pha trượt trên card: chép expert trượt lên card, xếp GEMM theo expert và tính từng token.

use super::*;
use crate::gpu::{ExpertHold, MoeGroup};
use llmk_core::ExpertStream;
use std::time::Instant;

/// Chép một expert lên card và giữ nó tới khi bỏ `ExpertHold`.
pub(super) fn hold_blob(
    job: &MissJob<'_>,
    key: ExpertKey,
    blob: &[u8],
) -> Result<Option<ExpertHold>, SessionError> {
    crate::gpu::hold_expert(crate::gpu::ExpertJob {
        key,
        blob,
        part_lens: job.part_lens,
        types: job.types,
        hidden: job.hidden,
        intermediate: job.intermediate,
    })
    .map_err(layout_err)
}

fn phase(slot: usize, since: Instant) {
    OVERLAP_US[slot].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// PREFILL_1000 mục 5: chép expert nguội trước rồi xếp chúng một lần; sau đó chép expert nóng
/// theo đúng thứ tự `hot_jobs` và xếp GEMM của từng expert ngay khi nó lên card, để card tính
/// trong lúc CPU chép expert kế. Hàng của token vẫn nhận phần nguội trước rồi phần nóng theo
/// cùng thứ tự, nên kết quả trùng từng bit với đường cũ.
pub(super) fn upload_overlap(
    job: &MissJob<'_>,
    stream: &ExpertStream<'_>,
    card: &mut CardState,
    min: usize,
    xbase: u64,
) -> Result<(), SessionError> {
    let lists = expert_lists(job.plans, job.unique.len());
    let cand: Vec<bool> = lists.iter().map(|(list, _)| list.len() >= min).collect();
    if cand.iter().any(|&c| c) {
        crate::gpu::dev_zero(job.gbuf, job.toks.len() * job.hidden * 4).map_err(layout_err)?;
    }
    let tick = Instant::now();
    for &index in stream.order() {
        if cand[index] {
            continue;
        }
        if let Some(hold) = hold_blob(job, job.unique[index], stream.get(index)?)? {
            card.holds.push(hold);
            card.on_card[index] = true;
        }
    }
    phase(0, tick);
    let tick = Instant::now();
    let none = vec![false; job.toks.len()];
    card.grouped = cold_batch(job, &cand, &card.on_card, &none)?;
    phase(1, tick);
    hot_groups(job, stream, card, lists, &cand, xbase)?;
    // Đường cũ giữ theo `stream.order()`. Mỗi lần giữ ghi dấu LRU, nên đóng lại dấu theo
    // thứ tự đó: expert bị đẩy ở lớp sau và lúc decode khớp đường cũ (trùng logits ở LRU).
    let order: Vec<ExpertKey> = stream
        .order()
        .iter()
        .filter(|&&index| card.on_card[index])
        .map(|&index| job.unique[index])
        .collect();
    crate::gpu::restamp_experts(&order);
    let short = card.on_card.iter().filter(|&&c| !c).count() as u64;
    if short > 0 {
        OVERLAP_SHORT[0].fetch_add(short, Ordering::Relaxed);
        OVERLAP_SHORT[1].fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

/// R11: expert nóng theo nhóm tối đa `moe_group_size()` expert. Giữ (và cấp `mma`) theo đúng
/// thứ tự cũ; nhóm xếp khi đủ cỡ, khi thêm expert sẽ vượt `GROUP_ROWS` hàng, trước một expert
/// chạy đường cũ, và ở cuối. Thứ tự cộng vào `gbuf` không đổi.
fn hot_groups(
    job: &MissJob<'_>,
    stream: &ExpertStream<'_>,
    card: &mut CardState,
    lists: Vec<(Vec<u32>, Vec<f32>)>,
    cand: &[bool],
    xbase: u64,
) -> Result<(), SessionError> {
    let (hidden, intermediate) = (job.hidden, job.intermediate);
    let size = moe_group_size();
    let mut at = vec![0usize; job.unique.len()];
    let space = if size > 1 {
        let mut ids = Vec::new();
        let mut ws = Vec::new();
        for (index, (list, w)) in lists.iter().enumerate() {
            if cand[index] {
                at[index] = ids.len();
                ids.extend_from_slice(list);
                ws.extend_from_slice(w);
            }
        }
        let space = crate::gpu::moe_group_begin(&ids, &ws, job.toks.len(), hidden, intermediate)
            .map_err(layout_err)?;
        if space.is_none() {
            GROUP_N[GROUP_SKIP].fetch_add(1, Ordering::Relaxed);
        }
        space
    } else {
        None
    };
    let mut pending: Vec<(ExpertKey, usize, usize)> = Vec::new();
    for (index, (list, wts)) in lists.into_iter().enumerate() {
        if !cand[index] {
            continue;
        }
        let tick = Instant::now();
        let Some(hold) = hold_blob(job, job.unique[index], stream.get(index)?)? else {
            continue;
        };
        card.holds.push(hold);
        card.on_card[index] = true;
        card.hot[index] = true;
        phase(2, tick);
        let tick = Instant::now();
        let rows = list.len().next_multiple_of(16);
        if space.is_some() && rows <= crate::gpu::GROUP_ROWS {
            // Cấp `mma` như đường cũ sẽ cấp cho expert này, cùng thời điểm.
            crate::gpu::mma_reserve(list.len(), hidden, intermediate).map_err(layout_err)?;
            let used: usize = pending.iter().map(|p| p.2.next_multiple_of(16)).sum();
            if used + rows > crate::gpu::GROUP_ROWS {
                group_flush(job, space, &mut pending, xbase)?;
            }
            pending.push((job.unique[index], at[index], list.len()));
            if pending.len() >= size {
                group_flush(job, space, &mut pending, xbase)?;
            }
        } else {
            group_flush(job, space, &mut pending, xbase)?;
            if space.is_some() {
                GROUP_N[GROUP_LEGACY].fetch_add(1, Ordering::Relaxed);
            }
            let ran = crate::gpu::moe_mma(
                &[(job.unique[index], list, wts)],
                xbase,
                job.gbuf,
                hidden,
                intermediate,
            )
            .map_err(layout_err)?;
            if !ran {
                return Err(SessionError::ExpertLayout(
                    "moe_mma: expert rời card giữa lô".into(),
                ));
            }
        }
        phase(3, tick);
    }
    let tick = Instant::now();
    group_flush(job, space, &mut pending, xbase)?;
    phase(3, tick);
    Ok(())
}

/// Xếp nhóm expert nóng đang chờ (nếu có chỗ nhóm) rồi làm rỗng danh sách.
fn group_flush(
    job: &MissJob<'_>,
    space: Option<MoeGroup>,
    pending: &mut Vec<(ExpertKey, usize, usize)>,
    xbase: u64,
) -> Result<(), SessionError> {
    let (Some(space), false) = (space, pending.is_empty()) else {
        return Ok(());
    };
    let ran = crate::gpu::moe_group_run(
        space,
        pending,
        xbase,
        job.gbuf,
        job.hidden,
        job.intermediate,
    )
    .map_err(layout_err)?;
    if !ran {
        return Err(SessionError::ExpertLayout(
            "moe_group: expert rời card giữa lô".into(),
        ));
    }
    GROUP_N[pending.len() - 1].fetch_add(1, Ordering::Relaxed);
    pending.clear();
    Ok(())
}

/// Chép mọi expert trượt lên card theo `stream.order()`; khi có GEMM (M2) thì xếp GEMM của
/// expert ngay khi nó lên card.
pub(super) fn upload_plain(
    job: &MissJob<'_>,
    stream: &ExpertStream<'_>,
    card: &mut CardState,
    gbase: Option<u64>,
    rows: &GemmRows,
) -> Result<(), SessionError> {
    for &index in stream.order() {
        let k = job.unique[index];
        let blob = stream.get(index)?;
        if let Some(hold) = hold_blob(job, k, blob)? {
            card.holds.push(hold);
            card.on_card[index] = true;
            if let Some(base) = gbase
                && !rows.users[index].is_empty()
            {
                card.gemm_done[index] = crate::gpu::multi_expert(
                    base,
                    rows.rows,
                    k,
                    rows.seg_at[index],
                    rows.users[index].len(),
                    job.hidden,
                    job.intermediate,
                )
                .map_err(layout_err)?;
            }
        }
    }
    Ok(())
}

/// M2: đọc kết quả GEMM theo expert và cộng thành đầu ra của từng token có mọi expert đã chạy.
pub(super) fn gemm_outs(
    job: &MissJob<'_>,
    gbase: Option<u64>,
    rows: &GemmRows,
    gemm_done: &[bool],
) -> Result<Vec<Option<Vec<f32>>>, SessionError> {
    let hidden = job.hidden;
    let mut gemm_out: Vec<Option<Vec<f32>>> = vec![None; job.toks.len()];
    if let Some(base) = gbase {
        let mut ys = vec![0f32; rows.rows * hidden];
        crate::gpu::multi_finish(base, hidden, job.intermediate, &mut ys).map_err(layout_err)?;
        for (t, plan) in job.plans.iter().enumerate() {
            let Some((at, ids, weights)) = plan else {
                continue;
            };
            if !at.iter().all(|&index| gemm_done[index]) {
                continue;
            }
            let mut out = vec![0f32; hidden];
            for (pos, &id) in ids.iter().enumerate() {
                let w = weights[id as usize];
                let row = rows.row_of[t][pos];
                for (o, v) in out.iter_mut().zip(&ys[row * hidden..(row + 1) * hidden]) {
                    *o += w * *v;
                }
            }
            gemm_out[t] = Some(out);
        }
    }
    Ok(gemm_out)
}

/// Đầu ra phần trượt của từng token: `Some(rỗng)` khi đã nằm ở hàng của token trong `gbuf`
/// (`on_dev`), `Some(v)` khi tính trên host, `None` khi token không có expert trượt.
#[allow(clippy::too_many_arguments)]
pub(super) fn token_outs(
    job: &MissJob<'_>,
    blobs: &[&[u8]],
    card: &CardState,
    gemm_out: &mut [Option<Vec<f32>>],
    (gpu_miss, overlap): (bool, bool),
    on_dev: &mut [bool],
    computed: &mut u64,
) -> Result<Vec<Option<Vec<f32>>>, SessionError> {
    let (hidden, intermediate) = (job.hidden, job.intermediate);
    let mut outs = Vec::with_capacity(job.toks.len());
    for (t, (tok, plan)) in job.toks.iter().zip(job.plans).enumerate() {
        let Some((at, ids, weights)) = plan else {
            outs.push(None);
            continue;
        };
        if let Some(out) = gemm_out[t].take() {
            outs.push(Some(out));
            continue;
        }
        let all_on_card = at.iter().all(|&index| card.on_card[index]);
        if card.grouped[t] && all_on_card {
            on_dev[t] = true;
            outs.push(Some(Vec::new()));
            continue;
        }
        if gpu_miss && all_on_card {
            // Bước B: expert nóng đã xếp vào `gbuf` qua `moe_mma`; ở đây chỉ expert nguội.
            let cold: Vec<usize> = (0..at.len()).filter(|&pos| !card.hot[at[pos]]).collect();
            if cold.is_empty() {
                on_dev[t] = true;
                outs.push(Some(Vec::new()));
                continue;
            }
        }
        // Mục 5: phần nóng đã cộng vào hàng của token, chép DtoD phần nguội sẽ đè lên nó.
        // Token có phần nguội mà card không nhận theo lô thì tính trên CPU.
        if gpu_miss && !overlap && all_on_card {
            let cold: Vec<usize> = (0..at.len()).filter(|&pos| !card.hot[at[pos]]).collect();
            let keys: Vec<ExpertKey> = cold.iter().map(|&pos| job.unique[at[pos]]).collect();
            let scales: Vec<f32> = cold.iter().map(|&pos| weights[ids[pos] as usize]).collect();
            let queued = crate::gpu::moe_routed_begin(
                &keys,
                &scales,
                &tok.x,
                tok.xd,
                hidden,
                intermediate,
                None,
            )
            .map_err(layout_err)?;
            if let Some(ptr) = queued {
                crate::gpu::dev_copy(job.gbuf + (t * hidden * 4) as u64, ptr, hidden * 4)
                    .map_err(layout_err)?;
                on_dev[t] = true;
                outs.push(Some(Vec::new()));
                continue;
            }
        }
        let mine: Vec<&[u8]> = at.iter().map(|&index| blobs[index]).collect();
        let mut out = vec![0f32; hidden];
        let mut fallback = Vec::new();
        let input = if tok.x.is_empty() && tok.xd != 0 {
            fallback.resize(hidden, 0.);
            crate::gpu::dev_read(tok.xd, &mut fallback).map_err(layout_err)?;
            &fallback
        } else {
            &tok.x
        };
        routed_batched(
            &mine,
            ids,
            weights,
            job.part_lens,
            job.types,
            hidden,
            intermediate,
            input,
            &mut out,
        )
        .map_err(layout_err)?;
        *computed += ids.len() as u64;
        outs.push(Some(out));
    }
    Ok(outs)
}

/// Token dùng từng expert trượt của lớp (theo chỉ số `unique`) và trọng số tương ứng.
pub(super) fn expert_lists(
    plans: &[Option<MissPlan>],
    experts: usize,
) -> Vec<(Vec<u32>, Vec<f32>)> {
    let mut lists: Vec<(Vec<u32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); experts];
    for (t, plan) in plans.iter().enumerate() {
        if let Some((at, ids, weights)) = plan {
            for (pos, &index) in at.iter().enumerate() {
                lists[index].0.push(t as u32);
                lists[index].1.push(weights[ids[pos] as usize]);
            }
        }
    }
    lists
}

/// PREFILL_1000 mục 2: expert nguội (không thuộc `hot`) của mọi token xếp chung vài lần launch,
/// ghi thẳng vào hàng của token trong `gbuf`, thay cho bốn launch và một lần chép DtoD mỗi
/// token. Chỉ nhận token có mọi expert nguội đã lên card và không thuộc `skip`. Trả cờ từng
/// token đã xếp; caller vẫn phải kiểm mọi expert của token đã lên card trước khi dùng kết quả.
pub(super) fn cold_batch(
    job: &MissJob<'_>,
    hot: &[bool],
    on_card: &[bool],
    skip: &[bool],
) -> Result<Vec<bool>, SessionError> {
    let MissJob {
        toks,
        plans,
        unique,
        hidden,
        intermediate,
        gbuf,
        ..
    } = *job;
    let mut grouped = vec![false; toks.len()];
    let mut cold_toks = Vec::new();
    let mut who = Vec::new();
    for (t, (tok, plan)) in toks.iter().zip(plans).enumerate() {
        let Some((at, ids, weights)) = plan else {
            continue;
        };
        let cold: Vec<usize> = (0..at.len()).filter(|&pos| !hot[at[pos]]).collect();
        if skip[t] || cold.is_empty() || tok.xd == 0 || !cold.iter().all(|&pos| on_card[at[pos]]) {
            continue;
        }
        cold_toks.push(crate::gpu::ColdTok {
            keys: cold.iter().map(|&pos| unique[at[pos]]).collect(),
            scales: cold.iter().map(|&pos| weights[ids[pos] as usize]).collect(),
            x_dev: tok.xd,
            dst: gbuf + (t * hidden * 4) as u64,
        });
        who.push(t);
    }
    if !cold_toks.is_empty()
        && crate::gpu::moe_cold(&cold_toks, hidden, intermediate).map_err(layout_err)?
    {
        for t in who {
            grouped[t] = true;
        }
    }
    Ok(grouped)
}
