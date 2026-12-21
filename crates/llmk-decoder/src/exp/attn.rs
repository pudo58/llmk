use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::rope::{imrope, imrope_apply, imrope_table};
use super::state::ExpState;
use super::weights::AttnWeights;
use crate::norm::rms_norm;
use llmk_consts::decoder::exp::attn::DOT_LANES;

mod scores;
use scores::*;
mod batch;
pub(crate) use batch::*;

/// Chọn khối điểm cao và phần đuôi chưa đủ khối. `n_pos <= top_tokens` thì giữ mọi vị trí.
pub fn select_blocks(
    scores: &[f32],
    n_pos: usize,
    compress: usize,
    top_tokens: usize,
) -> Vec<usize> {
    if compress <= 1 || n_pos <= top_tokens {
        return (0..n_pos).collect();
    }
    let n_blocks = n_pos / compress;
    let keep = (top_tokens / compress).min(n_blocks).min(scores.len());
    let mut order: Vec<usize> = (0..n_blocks.min(scores.len())).collect();
    let rank = |&a: &usize, &b: &usize| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    };
    if keep < order.len() {
        if scores.iter().all(|v| v.is_finite()) {
            // Chỉ cần tập top-k. ID phá hoà tạo thứ tự toàn phần như sort cũ.
            order.select_nth_unstable_by(keep, rank);
        } else {
            order.sort_by(rank);
        }
    }
    order.truncate(keep);
    order.sort_unstable();
    let mut pos = Vec::new();
    for block in order {
        let start = block * compress;
        pos.extend(start..(start + compress).min(n_pos));
    }
    pos.extend((n_blocks * compress)..n_pos);
    pos
}

pub fn step(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    w: &AttnWeights,
    x: &[f32],
) -> Result<Vec<f32>, ExpError> {
    let slot = state.attn_slot[layer]
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không phải attention")))?;
    let head = cfg.head_dim;
    let q_dim = cfg.n_q * head * 2;
    let kv_dim = cfg.n_kv * head;
    let mut qg = vec![0f32; q_dim];
    let mut k = vec![0f32; kv_dim];
    let mut v = vec![0f32; kv_dim];
    // q, k, v và khoá indexer cùng đọc `x`: gộp một lần đợi card thay vì bốn.
    let mut idx_raw = vec![0f32; cfg.indexer_dim];
    if w.idx_k.is_some() {
        super::tensor::gemv_many(
            session,
            &w.proj4()?,
            x,
            &mut [&mut qg, &mut k, &mut v, &mut idx_raw],
        )?;
    } else {
        super::tensor::gemv_many(session, &w.proj, x, &mut [&mut qg, &mut k, &mut v])?;
    }
    let attn = core(session, cfg, state, w, slot, x, &qg, k, v, &idx_raw)?;
    let mut out = vec![0f32; cfg.hidden];
    w.out.gemv(session, &attn, &mut out)?;
    Ok(out)
}

/// Thời gian các pha attention trên đường GPU (µs, cộng dồn tới `attn_note`):
/// đợi card + đọc q/k/v, đọc inject, lõi CPU, xếp GEMV output.
static ATTN_US: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn attn_tick(phase: usize, since: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    ATTN_US[phase].fetch_add(
        now.duration_since(*since).as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    *since = now;
}

/// `attn_wait_ms=.. attn_inj_ms=.. attn_core_ms=.. attn_out_ms=..`, rồi đặt lại.
pub fn attn_note() -> String {
    let take = |i: usize| ATTN_US[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
    format!(
        "attn_wait_ms={:.2} attn_inj_ms={:.2} attn_core_ms={:.2} attn_out_ms={:.2} g2_pick_ms={:.2}",
        take(0),
        take(1),
        take(2),
        take(3),
        take(4)
    )
}

/// Attention với `x` đã nằm trên card (mixed của HC, L1): q/k/v/indexer-k trong một lần
/// đợi (đọc kèm `inject`), lõi trên CPU, GEMV output ở lại card. Trả con trỏ device của
/// đầu ra; `None` khi lớp cần `x` trên host (indexer q) hoặc trọng số không ở card.
pub fn step_dev(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    w: &AttnWeights,
    x_dev: u64,
    inject: &mut [f32],
) -> Result<Option<u64>, ExpError> {
    step_dev_pre(session, cfg, state, layer, w, x_dev, inject, None)
}

/// q indexer thô (`[m, indexer_heads * indexer_dim]`) và khoá indexer mới (`[m, indexer_dim]`).
pub type IdxPre = (Vec<f32>, Vec<f32>);

/// Bước 9: q indexer thô và khoá indexer mới của `m` token liên tiếp có `x` trên card (token
/// `i` ở `x_base + i * stride` f32): mỗi token một lượt GEMV, cả lô một lần đợi card.
/// `None` khi ma trận không ở card.
pub fn indexer_batch(
    session: &Session,
    cfg: &ExpConfig,
    w: &AttnWeights,
    x_base: u64,
    stride: usize,
    m: usize,
) -> Result<Option<IdxPre>, ExpError> {
    let since = std::time::Instant::now();
    let qd = cfg.indexer_heads * cfg.indexer_dim;
    let qp = w.indexer()?.q.bytes(session);
    let mut q = vec![0f32; m * qd];
    let mut k = vec![0f32; m * cfg.indexer_dim];
    let ok = crate::gpu::try_gemv_rows_dev(
        &[(qp, qd), (w.proj4()?[3].bytes(session), cfg.indexer_dim)],
        cfg.hidden,
        (x_base, stride, m),
        &mut [&mut q, &mut k],
    )?;
    IDX_US.fetch_add(
        since.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    Ok(ok.then_some((q, k)))
}

/// Như `step_dev`; `pre` là (q indexer thô, khoá indexer mới) của token này đã tính trước
/// (`indexer_batch`), dùng khi vượt `indexer_topk` vị trí.
#[allow(clippy::too_many_arguments)]
pub fn step_dev_pre(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    w: &AttnWeights,
    x_dev: u64,
    inject: &mut [f32],
    pre: Option<(&[f32], &[f32])>,
) -> Result<Option<u64>, ExpError> {
    let slot = state.attn_slot[layer]
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không phải attention")))?;
    let head = cfg.head_dim;
    let q_dim = cfg.n_q * head * 2;
    let kv_dim = cfg.n_kv * head;
    let compress = w.plan.compress;
    let n_pos = state.k_cache[slot].len() / kv_dim.max(1) + 1;
    use super::plan::AttentionKernel;
    let kernel = w.plan.select(n_pos, pre.is_some());
    if kernel == AttentionKernel::HostSparse {
        return Ok(None);
    }
    if kernel != AttentionKernel::HostDense {
        let sparse = kernel != AttentionKernel::Dense;
        let direct = matches!(kernel, AttentionKernel::Direct | AttentionKernel::Pipeline);
        let pipeline = kernel == AttentionKernel::Pipeline;
        let mut sel: Vec<u32> = Vec::new();
        let old_idx = state.idx_k[slot].len();
        let old_blk = state.idx_blk[slot].len();
        if sparse && !pipeline {
            let since = std::time::Instant::now();
            let heads_dim = cfg.indexer_heads * cfg.indexer_dim;
            let qp = w.indexer()?.q.bytes(session);
            let mut q_raw = vec![0f32; heads_dim];
            let mut idx_new = vec![0f32; cfg.indexer_dim];
            if let Some((q, k)) =
                pre.filter(|(q, k)| q.len() == heads_dim && k.len() == idx_new.len())
            {
                q_raw.copy_from_slice(q);
                idx_new.copy_from_slice(k);
            } else if !crate::gpu::try_gemv_many_dev(
                &[
                    (qp, heads_dim),
                    (w.proj4()?[3].bytes(session), cfg.indexer_dim),
                ],
                x_dev,
                cfg.hidden,
                &mut [&mut q_raw, &mut idx_new],
            )? {
                return Ok(None);
            }
            state.idx_k[slot].extend_from_slice(&idx_new);
            let pos = state.tokens.len() as u32;
            let picked = positions_q(cfg, state, w, slot, q_raw, pos, n_pos)?;
            sel = picked.into_iter().map(|p| p as u32).collect();
            IDX_US.fetch_add(
                since.elapsed().as_micros() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        // L11: lõi attention trên card; host chỉ nhận k/v/khoá indexer mới để giữ KV cache
        // host (dùng khi quay về đường CPU, ví dụ ngữ cảnh dài cần indexer).
        let pos = state.tokens.len() as u32;
        let table: Vec<f32> =
            imrope_table(head, pos, cfg.rope_dim, cfg.rope_base, cfg.rope_sections)
                .into_iter()
                .flat_map(|(s, c)| [s, c])
                .collect();
        let q_norm = session.resident(w.q_norm);
        let k_norm = session.resident(w.k_norm);
        let mut proj = proj_rows(session, cfg, w);
        // D5 đã nối khoá vào idx_k khi chọn sel. Ma trận rỗng để attn_inner
        // bỏ cả GEMV thứ tư và DtoH khoá, giữ nguyên thứ tự chọn và cộng.
        if !sel.is_empty() && super::ffn::MissOnCpu::active() {
            proj[3] = (&[], 0);
        }
        let mut kv_new = vec![0f32; 2 * kv_dim + proj[3].1];
        let mut since = std::time::Instant::now();
        let pos_count = n_pos / compress.max(1);
        let raw = &mut state.idx_k[slot];
        let blocks = &mut state.idx_blk[slot];
        let lanes = &mut state.idx_lanes[slot];
        let mut pick = |query: &[f32], key: &[f32]| -> Result<Vec<u32>, String> {
            // Chỉ tính trên CPU. Driver đang giữ khoá runtime CUDA.
            let tick = std::time::Instant::now();
            let result = (|| -> Result<Vec<u32>, ExpError> {
                if raw.len() != (n_pos - 1) * 128 || key.len() != 128 || query.len() != 512 {
                    return Err(ExpError::Layout("indexer decode lệch kích thước".into()));
                }
                raw.extend_from_slice(key);
                if blocks.len() < pos_count * 128 {
                    let norm = &w.indexer()?.k_norm;
                    indexer_blocks(cfg, raw, blocks, pos_count, compress, norm)?;
                }
                let mut q = query.to_vec();
                let norm = &w.indexer()?.q_norm;
                indexer_query(cfg, &mut q, norm, pos)?;
                // Đường khác có thể đã thêm khoá vào nhóm 8 cuối.
                pack_indexer(lanes, blocks, pos_count);
                let scores = indexer_scores(&q, lanes, pos_count);
                let picked = select_blocks(&scores, n_pos, compress, cfg.indexer_topk);
                Ok(picked.into_iter().map(|v| v as u32).collect())
            })();
            ATTN_US[4].fetch_add(
                tick.elapsed().as_micros() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            result.map_err(|e| e.to_string())
        };
        let index: Option<(&[u8], crate::gpu::PickBlocks<'_>)> = if pipeline {
            Some((w.indexer()?.q.bytes(session), &mut pick))
        } else {
            None
        };
        let result = crate::gpu::try_attn_dev(crate::gpu::AttnJob {
            proj,
            out: w.out.bytes(session),
            hidden: cfg.hidden,
            x_dev,
            q_norm,
            k_norm,
            table: &table,
            slot,
            n_q: cfg.n_q,
            n_kv: cfg.n_kv,
            head,
            eps: cfg.eps,
            k_cache: &state.k_cache[slot],
            v_cache: &state.v_cache[slot],
            kv_new: &mut kv_new,
            inject: &mut *inject,
            sel: &sel,
            direct,
            index,
        });
        if sparse && !matches!(result, Ok(Some(_))) {
            state.idx_k[slot].truncate(old_idx);
            state.idx_blk[slot].truncate(old_blk);
            state.idx_lanes[slot].clear();
            return Ok(result?);
        }
        if let Some(y) = result? {
            attn_tick(0, &mut since);
            let (k, rest) = kv_new.split_at(kv_dim);
            let (v, idx) = rest.split_at(kv_dim);
            let p_new = state.k_cache[slot].len() / kv_dim;
            state.k_cache[slot].extend_from_slice(k);
            state.v_cache[slot].extend_from_slice(v);
            if !sparse {
                state.idx_k[slot].extend_from_slice(idx);
            }
            push_lanes(&mut state.k_lanes[slot], k, p_new, head);
            attn_tick(2, &mut since);
            return Ok(Some(y));
        }
    }
    let weights = proj_rows(session, cfg, w);
    // Không có khoá indexer thì bỏ GEMV thứ tư.
    let count = if w.idx_k.is_some() { 4 } else { 3 };
    let out_w = w.out.bytes(session);
    let mut qg = vec![0f32; q_dim];
    let mut k = vec![0f32; kv_dim];
    let mut v = vec![0f32; kv_dim];
    let mut idx_raw = vec![0f32; cfg.indexer_dim];
    let mut since = std::time::Instant::now();
    if !crate::gpu::try_gemv_many_dev(
        &weights[..count],
        x_dev,
        cfg.hidden,
        &mut [&mut qg[..], &mut k[..], &mut v[..], &mut idx_raw[..]][..count],
    )? {
        return Ok(None);
    }
    attn_tick(0, &mut since);
    crate::gpu::mix_read(inject, None)?;
    attn_tick(1, &mut since);
    // Đã loại trường hợp indexer cần q, nên lõi không đọc `x`.
    let attn = core(session, cfg, state, w, slot, &[], &qg, k, v, &idx_raw)?;
    attn_tick(2, &mut since);
    let y = crate::gpu::gemv_enqueue(out_w, cfg.hidden, &attn)?
        .ok_or_else(|| ExpError::Layout(format!("attn_output lớp {layer} rời card")))?;
    attn_tick(3, &mut since);
    Ok(Some(y))
}

/// q, k, v và khoá indexer cùng số hàng; thiếu khoá indexer thì phần tử cuối là `(&[], 0)`.
fn proj_rows<'a>(session: &'a Session, cfg: &ExpConfig, w: &AttnWeights) -> [(&'a [u8], usize); 4] {
    let head = cfg.head_dim;
    let rows = [cfg.n_q * head * 2, cfg.n_kv * head, cfg.n_kv * head];
    let [q, k, v] = w.proj;
    let idx = w
        .idx_k
        .map_or((&[][..], 0), |m| (m.bytes(session), cfg.indexer_dim));
    [
        (q.bytes(session), rows[0]),
        (k.bytes(session), rows[1]),
        (v.bytes(session), rows[2]),
        idx,
    ]
}

/// RMS/RoPE q k, ghi KV cache, chọn vị trí, softmax từng head. Trả `attn` trước GEMV output.
#[allow(clippy::too_many_arguments)]
fn core(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    w: &AttnWeights,
    slot: usize,
    x: &[f32],
    qg: &[f32],
    mut k: Vec<f32>,
    v: Vec<f32>,
    idx_raw: &[f32],
) -> Result<Vec<f32>, ExpError> {
    let head = cfg.head_dim;
    let kv_dim = cfg.n_kv * head;
    let q_norm = &w.q_norm_f32;
    let k_norm = &w.k_norm_f32;
    let mut q = vec![0f32; cfg.n_q * head];
    let mut gate = vec![0f32; cfg.n_q * head];
    let mut scratch = vec![0f32; head];
    for h in 0..cfg.n_q {
        let src = h * head * 2;
        q[h * head..(h + 1) * head].copy_from_slice(&qg[src..src + head]);
        gate[h * head..(h + 1) * head].copy_from_slice(&qg[src + head..src + head * 2]);
        rms_norm(&q[h * head..(h + 1) * head], q_norm, cfg.eps, &mut scratch)?;
        q[h * head..(h + 1) * head].copy_from_slice(&scratch);
    }
    for h in 0..cfg.n_kv {
        let mut normed = vec![0f32; head];
        rms_norm(&k[h * head..(h + 1) * head], k_norm, cfg.eps, &mut normed)?;
        k[h * head..(h + 1) * head].copy_from_slice(&normed);
    }
    let pos = state.tokens.len() as u32;
    // L10: bảng sin/cos tính một lần cho mọi head q và k (trước đây mỗi head tính lại).
    let table = imrope_table(head, pos, cfg.rope_dim, cfg.rope_base, cfg.rope_sections);
    for h in 0..cfg.n_q {
        imrope_apply(&mut q[h * head..(h + 1) * head], &table);
    }
    for h in 0..cfg.n_kv {
        imrope_apply(&mut k[h * head..(h + 1) * head], &table);
    }
    state.k_cache[slot].extend_from_slice(&k);
    let p_new = state.k_cache[slot].len() / kv_dim - 1;
    push_lanes(&mut state.k_lanes[slot], &k, p_new, head);
    state.v_cache[slot].extend_from_slice(&v);
    state.idx_k[slot].extend_from_slice(idx_raw);
    let n_pos = state.k_cache[slot].len() / kv_dim;
    let tick = std::time::Instant::now();
    let selected = positions(session, cfg, state, w, slot, x, pos, n_pos)?;
    IDX_US.fetch_add(
        tick.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    let tick = std::time::Instant::now();
    let attn = core_attend(cfg, state, slot, &q, &gate, &selected, n_pos);
    CORE_US.fetch_add(
        tick.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    Ok(attn)
}

/// Thời gian (µs) chọn vị trí bằng indexer và lõi softmax CPU của `core` (cộng dồn).
static IDX_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CORE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(attn_idx_ms, attn_cpu_ms)` từ lần gọi trước, rồi đặt lại.
pub fn take_core_ms() -> (f64, f64) {
    let take = |a: &std::sync::atomic::AtomicU64| {
        a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0
    };
    (take(&IDX_US), take(&CORE_US))
}

/// Softmax từng head trên các vị trí `selected`, nhân cổng sigmoid. Trả `attn`.
fn core_attend(
    cfg: &ExpConfig,
    state: &ExpState,
    slot: usize,
    q: &[f32],
    gate: &[f32],
    selected: &[usize],
    n_pos: usize,
) -> Vec<f32> {
    let head = cfg.head_dim;
    let kv_dim = cfg.n_kv * head;
    let scale = 1.0 / (head as f32).sqrt();
    let group = cfg.n_q / cfg.n_kv;
    let mut attn = vec![0f32; cfg.n_q * head];
    let k_cache = &state.k_cache[slot];
    let v_cache = &state.v_cache[slot];
    let k_lanes = &state.k_lanes[slot];
    // Mọi vị trí theo thứ tự (ngữ cảnh ngắn): dùng bản xếp làn, 8 vị trí một vector.
    let dense =
        selected.len() == n_pos && k_lanes.len() >= n_pos.div_ceil(DOT_LANES) * kv_dim * DOT_LANES;
    let attn_ptr = super::ffn::OutPtr(attn.as_mut_ptr());
    // Chia head cho pool; trong một phần, các head cùng kv chạy chung (L9) để mỗi khối K/V
    // chỉ đọc một lần. Thứ tự cộng của từng head giữ nguyên như bản một-head-một-lượt.
    llmk_cpu::parallel_for(cfg.n_q, &|start, end| {
        let ns = selected.len();
        let mut scores: Vec<f32> = Vec::new();
        let mut h0 = start;
        while h0 < end {
            let kv = h0 / group;
            let h1 = end.min((kv + 1) * group);
            let nh = h1 - h0;
            scores.clear();
            scores.resize(nh * ns, 0.0);
            let qs: Vec<&[f32]> = (h0..h1).map(|h| &q[h * head..(h + 1) * head]).collect();
            if dense {
                let blk_len = kv_dim * DOT_LANES;
                let full = n_pos / DOT_LANES;
                for b in 0..full {
                    let at = b * blk_len + kv * head * DOT_LANES;
                    let blk = &k_lanes[at..at + head * DOT_LANES];
                    for (r, qh) in qs.iter().enumerate() {
                        let d = dot_block(qh, blk);
                        let row = &mut scores[r * ns + b * DOT_LANES..r * ns + (b + 1) * DOT_LANES];
                        for (s, d) in row.iter_mut().zip(d) {
                            *s = d * scale;
                        }
                    }
                }
                for p in full * DOT_LANES..n_pos {
                    let at = p * kv_dim + kv * head;
                    for (r, qh) in qs.iter().enumerate() {
                        scores[r * ns + p] = dot(qh, &k_cache[at..at + head]) * scale;
                    }
                }
            } else {
                for (r, qh) in qs.iter().enumerate() {
                    let row = &mut scores[r * ns..(r + 1) * ns];
                    let (groups, rest) = selected.as_chunks::<DOT_LANES>();
                    let mut idx = 0;
                    for c in groups {
                        let rows: [&[f32]; DOT_LANES] = std::array::from_fn(|j| {
                            let at = c[j] * kv_dim + kv * head;
                            &k_cache[at..at + head]
                        });
                        for d in dot_lanes(qh, &rows) {
                            row[idx] = d * scale;
                            idx += 1;
                        }
                    }
                    for &p in rest {
                        let at = p * kv_dim + kv * head;
                        row[idx] = dot(qh, &k_cache[at..at + head]) * scale;
                        idx += 1;
                    }
                }
            }
            for r in 0..nh {
                softmax(&mut scores[r * ns..(r + 1) * ns]);
            }
            // SAFETY: phần này chỉ ghi `attn[h0*head..h1*head]`; các phần không chồng nhau.
            let outs =
                unsafe { std::slice::from_raw_parts_mut(attn_ptr.get().add(h0 * head), nh * head) };
            for (idx, &p) in selected.iter().enumerate() {
                let at = p * kv_dim + kv * head;
                let vrow = &v_cache[at..at + head];
                for (r, out) in outs.chunks_exact_mut(head).enumerate() {
                    let w = scores[r * ns + idx];
                    for (o, v) in out.iter_mut().zip(vrow) {
                        *o += w * v;
                    }
                }
            }
            for (r, out) in outs.chunks_exact_mut(head).enumerate() {
                let h = h0 + r;
                let mut g = gate[h * head..(h + 1) * head].to_vec();
                llmk_cpu::sigmoid_inplace(&mut g);
                for (a, g) in out.iter_mut().zip(&g) {
                    *a *= g;
                }
            }
            h0 = h1;
        }
    });
    attn
}

#[cfg(test)]
mod tests;
