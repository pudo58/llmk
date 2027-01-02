//! Pha 2 của MoE theo lô: expert trượt của cả lô.

use super::*;
use crate::gpu::ExpertHold;
use llmk_core::ExpertStream;
use std::time::Instant;

/// Expert trượt của một token, theo thứ tự trượt: (chỉ số trong `unique`, ID, trọng số).
pub(super) type MissPlan = (Vec<usize>, Vec<u32>, Vec<f32>);

/// Bước A: đầu ra phần trượt của từng token và buffer card giữ chúng (0 khi ở host).
pub(super) type ChunkMoe = (Vec<Option<Vec<f32>>>, u64);

/// Đầu vào chung của pha trượt một lớp.
#[derive(Clone, Copy)]
pub(super) struct MissJob<'a> {
    pub(super) toks: &'a [ChunkTok],
    pub(super) plans: &'a [Option<MissPlan>],
    pub(super) unique: &'a [ExpertKey],
    pub(super) part_lens: &'a [usize],
    pub(super) types: [GemvDType; 3],
    pub(super) hidden: usize,
    pub(super) intermediate: usize,
    /// Số expert mỗi token (`cfg.top_k`), số ô đọc trong khối router.
    pub(super) top_k: usize,
    /// Hàng đầu ra trên card của từng token (0 khi tính trên host).
    pub(super) gbuf: u64,
    /// Vùng tạm trên card cho expert nguội tính ở CPU (`cold_host.rs`). 0: mọi expert tính trên card.
    pub(super) side: u64,
    /// Expert chỉ còn bản trên card (`Solo`): không hỏi byte.
    pub(super) solo: &'a [bool],
}

impl MissJob<'_> {
    /// Byte của expert thứ `index`; rỗng khi RAM đã trả nó và card đang giữ.
    pub(super) fn blob<'s>(
        &self,
        stream: &ExpertStream<'s>,
        index: usize,
    ) -> Result<&'s [u8], SessionError> {
        if self.solo[index] {
            return Ok(&[]);
        }
        stream.get(index)
    }
}

/// Expert của lô mà RAM không có, card còn giữ (`card_first`). Giữ chúng suốt pha trượt để không phải đọc đĩa.
struct Solo {
    at: Vec<bool>,
    keys: Vec<ExpertKey>,
    _holds: Vec<ExpertHold>,
}

impl Solo {
    fn hold(session: &Session, unique: &[ExpertKey], on: bool) -> Self {
        let mut solo = Self {
            at: vec![false; unique.len()],
            keys: Vec::new(),
            _holds: Vec::new(),
        };
        if !on {
            return solo;
        }
        for (at, &key) in solo.at.iter_mut().zip(unique) {
            if !session.in_ram(key)
                && let Some(hold) = crate::gpu::hold_cached(key)
            {
                *at = true;
                solo.keys.push(key);
                solo._holds.push(hold);
            }
        }
        solo
    }
}

/// Expert của lớp đang giữ trên card và cờ theo expert/token trong pha trượt.
pub(super) struct CardState {
    pub(super) holds: Vec<ExpertHold>,
    pub(super) on_card: Vec<bool>,
    /// Bước B: expert chạy GEMM FP16 (`moe_mma`), cộng thẳng vào `gbuf`.
    pub(super) hot: Vec<bool>,
    /// Token đã xếp phần nguội theo lô (`cold_batch`).
    pub(super) grouped: Vec<bool>,
    /// Expert nguội giao cho CPU (`cold_host.rs`).
    pub(super) hosted: Vec<bool>,
}

/// Lỗi giữa chừng cũng phải trả copy stream về chế độ đợi compute.
pub(crate) struct CopyGuard(bool);

impl CopyGuard {
    /// Đặt mốc sau mọi lần đọc expert cũ và trước shared. Router theo lô và
    /// shared chỉ đọc trọng số resident. Khi router từ chối, bỏ mốc trước
    /// khi quay về đường từng token có thể đọc expert trong cache.
    pub(crate) fn before_shared(n: usize) -> Result<Self, ExpError> {
        let early = n >= 1024 && chunk_gpu_on();
        if early {
            crate::gpu::copy_fence(true)?;
        }
        Ok(Self(early))
    }
}

impl Drop for CopyGuard {
    fn drop(&mut self) {
        if self.0 {
            let _ = crate::gpu::copy_fence(false);
        }
    }
}

pub(super) fn layout_err(err: impl std::fmt::Display) -> SessionError {
    SessionError::ExpertLayout(err.to_string())
}

/// Pha 2 của MoE theo lô: gom expert trượt của mọi token theo expert, lấy mỗi expert từ cache
/// RAM một lần, rồi tính phần CPU của từng token đúng như `gpu_route_rest` (cùng thứ tự cộng,
/// nên bit-identical). Chép expert mới lên card theo thứ tự token, mỗi expert nhiều nhất một lần.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_cpu(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    toks: &[ChunkTok],
    (gbuf, side, fence): (u64, u64, Option<CopyGuard>),
    admission: &mut Admission,
    cache: Option<&mut DecodeCache>,
) -> Result<ChunkMoe, ExpError> {
    if layer == 0 {
        admission.clock += toks.len() as u64;
    }
    let hidden = cfg.hidden;
    let mut since = Instant::now();
    let (unique, plans) = miss_plans(cfg, layer, toks)?;
    if llmk_env::PROFILE.on() && !unique.is_empty() {
        moe_hist(layer, unique.len(), &plans);
    }
    if unique.is_empty() {
        moe_tick(3, &mut since);
        moe_tick(4, &mut since);
        return Ok((vec![None; toks.len()], 0));
    }
    let budget = insert_budget();
    let skip_ram = gbuf != 0 && card_first(session, cfg.n_layers * cfg.experts);
    let solo = Solo::hold(session, &unique, skip_ram);
    let job = MissJob {
        toks,
        plans: &plans,
        unique: &unique,
        part_lens: w.part_lens.as_slice(),
        types: w.types,
        hidden,
        intermediate: cfg.ffn,
        top_k: cfg.top_k,
        gbuf,
        side,
        solo: &solo.at,
    };
    // M6: expert trượt RAM đọc song song trong lúc expert đã có được chép lên card.
    let outs = session.with_experts_stream(&unique, &solo.keys, |stream| {
        miss_layer(
            &job,
            stream,
            layer,
            &mut since,
            (budget, fence),
            admission,
            cache,
        )
    })?;
    Ok((outs, gbuf))
}

/// Expert trượt của từng token (`Routed::miss_slots`) và danh sách expert trượt riêng biệt
/// của lớp theo thứ tự gặp.
fn miss_plans(
    cfg: &ExpConfig,
    layer: usize,
    toks: &[ChunkTok],
) -> Result<(Vec<ExpertKey>, Vec<Option<MissPlan>>), ExpError> {
    let mut unique: Vec<ExpertKey> = Vec::new();
    let mut by_id = vec![usize::MAX; cfg.experts];
    let mut plans: Vec<Option<MissPlan>> = Vec::with_capacity(toks.len());
    for tok in toks {
        let route = tok.route(cfg.top_k);
        let miss: Vec<usize> = route.miss_slots().collect();
        if miss.is_empty() {
            plans.push(None);
            continue;
        }
        let mut weights = Vec::with_capacity(miss.len());
        let mut at = Vec::with_capacity(miss.len());
        let mut ids = Vec::with_capacity(miss.len());
        for &i in &miss {
            let id = route.ids()[i];
            if id as usize >= cfg.experts {
                return Err(ExpError::Layout(
                    llmk_env::tr!(
                        "moe_route trả ID expert lệch",
                        "moe_route returned a bad expert ID"
                    )
                    .into(),
                ));
            }
            weights.push(route.weight(i));
            let k = ExpertKey {
                layer: layer as u32,
                expert: id,
            };
            let index = &mut by_id[id as usize];
            if *index == usize::MAX {
                *index = unique.len();
                unique.push(k);
            }
            let index = *index;
            at.push(index);
            ids.push(id);
        }
        plans.push(Some((at, ids, weights)));
    }
    Ok((unique, plans))
}

/// M5: số token dùng mỗi expert trượt của lớp (k=1, 2, 3, 4..8, >8).
fn moe_hist(layer: usize, experts: usize, plans: &[Option<MissPlan>]) {
    let mut users = vec![0usize; experts];
    for plan in plans.iter().flatten() {
        for &index in &plan.0 {
            users[index] += 1;
        }
    }
    let mut hist = [0usize; 5];
    for &k in &users {
        hist[match k {
            0 | 1 => 0,
            2 => 1,
            3 => 2,
            4..=8 => 3,
            _ => 4,
        }] += 1;
    }
    eprintln!(
        "LLMK_PROFILE moe_hist layer={layer} experts={experts} k1={} k2={} k3={} k4_8={} gt8={}",
        hist[0], hist[1], hist[2], hist[3], hist[4]
    );
}

/// Phần trượt của một lớp khi expert của lớp đã đọc (hoặc đang đọc) từ RAM: chép lên card, tính
/// từng token, rồi (đường CPU) nhận expert mới vào cache card.
fn miss_layer(
    job: &MissJob<'_>,
    stream: &ExpertStream<'_>,
    layer: usize,
    since: &mut Instant,
    (budget, fence): (usize, Option<CopyGuard>),
    admission: &mut Admission,
    cache: Option<&mut DecodeCache>,
) -> Result<Vec<Option<Vec<f32>>>, SessionError> {
    let MissJob {
        toks,
        plans,
        unique,
        part_lens,
        hidden,
        intermediate,
        top_k,
        gbuf,
        ..
    } = *job;
    let gpu_miss = gbuf != 0;
    let mut computed = 0u64;
    // Đường card cho expert trượt: chép mọi expert của lớp lên card một lần, giữ chúng tới khi
    // mọi token tính xong, rồi tính phần "trượt" của từng token trên card (cùng kernel với
    // expert trúng). Token nào có expert không lên được card thì tính trên CPU như cũ.
    // CPU chép expert kế trong lúc card tính expert trước.
    let mut card = CardState {
        holds: Vec::new(),
        on_card: vec![false; unique.len()],
        hot: vec![false; unique.len()],
        grouped: vec![false; toks.len()],
        hosted: vec![false; unique.len()],
    };
    // GEMM xếp trong vòng chỉ đọc expert đang giữ: copy không cần đợi chúng.
    let mut guard = fence.unwrap_or(CopyGuard(false));
    if gpu_miss && !guard.0 {
        crate::gpu::copy_fence(true).map_err(layout_err)?;
        guard.0 = true;
    }
    // Bước B: expert trượt có từ `mma_min()` token trở lên chạy GEMM FP16 Tensor Core
    // trên card (`moe_mma`), cộng thẳng vào `gbuf`; đường từng token chỉ còn expert nguội.
    let xbase = toks.first().map_or(0, |tok| tok.xd);
    let mut hot_jobs: Vec<(ExpertKey, Vec<u32>, Vec<f32>)> = Vec::new();
    let min = mma_min();
    let contiguous = x_contiguous(toks.iter().map(|tok| tok.xd), hidden * 4);
    // PREFILL_1000 mục 5: xem `upload_overlap`.
    let path = miss_path(gpu_miss, min, contiguous, || {
        crate::gpu::expert_room(unique.len(), part_lens.iter().sum())
    });
    let overlap = path == MissPath::Overlap;
    let pcie_tick = Instant::now();
    if overlap {
        upload_overlap(job, stream, &mut card, min, xbase)?;
    } else if path == MissPath::Plain {
        upload_plain(job, stream, &mut card)?;
    }
    PCIE_US.fetch_add(pcie_tick.elapsed().as_micros() as u64, Ordering::Relaxed);
    let blobs: Vec<&[u8]> = (0..unique.len())
        .map(|i| job.blob(stream, i))
        .collect::<Result<_, _>>()?;
    if guard.0 {
        crate::gpu::copy_fence(false).map_err(layout_err)?;
        guard.0 = false;
    }
    if path == MissPath::Plain && min > 0 && contiguous {
        let lists = expert_lists(plans, unique.len());
        for (index, (list, wts)) in lists.into_iter().enumerate() {
            if card.on_card[index] && is_hot(list.len(), min) {
                card.hot[index] = true;
                hot_jobs.push((unique[index], list, wts));
            }
        }
        if !hot_jobs.is_empty() {
            crate::gpu::dev_zero(gbuf, toks.len() * hidden * 4).map_err(layout_err)?;
        }
    }
    if path == MissPath::Plain {
        let none = vec![false; toks.len()];
        card.grouped = cold_batch(job, &card.hot, &card.on_card, &none)?;
    }
    let outs = token_outs(job, stream, &card, (gpu_miss, overlap), &mut computed)?;
    if !hot_jobs.is_empty() {
        let ran = crate::gpu::moe_mma(&hot_jobs, xbase, gbuf, hidden, intermediate)
            .map_err(layout_err)?;
        if !ran {
            return Err(SessionError::ExpertLayout(
                llmk_env::tr!(
                    "moe_mma: expert rời card giữa lô",
                    "moe_mma: expert left the card mid-batch"
                )
                .into(),
            ));
        }
    }
    // Các kernel đọc expert đã xếp trên stream tính. Khi bỏ holds, lần ghi
    // đè slot kế phải qua copy_fence hoặc upload_queued sau các kernel này.
    // Combine đọc gbuf trên cùng stream, không qua host.
    drop(card);
    if layer_stats() {
        let hits: usize = toks.iter().map(|tok| tok.route(top_k).hit_count()).sum();
        layer_add(layer, 0, hits as u64);
        layer_add(layer, 1, computed);
        layer_add(layer, 3, since.elapsed().as_micros() as u64);
    }
    moe_tick(3, since);
    MOE_N[0].fetch_add(computed, Ordering::Relaxed);
    if gpu_miss {
        moe_tick(4, since);
        return Ok(outs);
    }
    let total = admit_misses(job, &blobs, layer, budget, admission, cache)?;
    MOE_N[1].fetch_add(total, Ordering::Relaxed);
    if layer_stats() {
        layer_add(layer, 2, total);
        layer_add(layer, 4, since.elapsed().as_micros() as u64);
    }
    moe_tick(4, since);
    Ok(outs)
}

/// Đường CPU: nhận expert trượt vào cache card theo thứ tự token, tối đa `budget` mỗi token,
/// theo chính sách G1 của decode (lượt kiểm) hoặc bộ lọc ghost. Trả số expert đã nhận.
fn admit_misses(
    job: &MissJob<'_>,
    blobs: &[&[u8]],
    layer: usize,
    budget: usize,
    admission: &mut Admission,
    mut cache: Option<&mut DecodeCache>,
) -> Result<u64, SessionError> {
    let window = admit_window();
    let mut held = vec![false; job.unique.len()];
    let mut total = 0u64;
    for (t, plan) in job.plans.iter().enumerate() {
        let Some(plan) = plan else {
            continue;
        };
        let mut inserted = 0usize;
        for &index in &plan.0 {
            if held[index] {
                continue;
            }
            let k = job.unique[index];
            if let Some(policy) = cache.as_deref_mut() {
                // D5: lượt kiểm giữ chính sách G1 của decode từng token.
                if !policy.miss_ahead(layer, k.expert, t, inserted < budget) {
                    continue;
                }
            } else {
                admission.record(t, k, inserted < budget);
                match admit(admission, k, window, inserted, budget) {
                    Decision::Take => {}
                    Decision::Skip => continue,
                    Decision::Stop => break,
                }
            }
            inserted += 1;
            held[index] = true;
            let hold = hold_blob(job, k, blobs[index])?;
            drop(hold);
        }
        total += inserted as u64;
    }
    Ok(total)
}
