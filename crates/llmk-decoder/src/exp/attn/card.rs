//! Attention của một token khi `x` nằm trên card: chọn vị trí, lõi trên card, lùi về lõi CPU.

use super::super::plan::AttentionKernel;
use super::*;

/// Như `step_dev`; `pre` là (q indexer thô, khoá indexer mới) của token này đã tính trước
/// (`indexer_batch`), dùng khi vượt `indexer_topk` vị trí. `flow`: xem `step_flow`.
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
    flow: bool,
) -> Result<Option<u64>, ExpError> {
    let slot = state.attn_slot[layer].ok_or_else(|| {
        ExpError::Layout(llmk_env::text!(
            "lớp {layer} không phải attention",
            "layer {layer} is not attention"
        ))
    })?;
    if state.long.is_some() {
        return long_step(session, cfg, state, slot, w, x_dev, inject, flow);
    }
    let n_pos = state.k_cache[slot].len() / (cfg.n_kv * cfg.head_dim).max(1) + 1;
    match w.plan.select(n_pos, pre.is_some()) {
        AttentionKernel::HostSparse => Ok(None),
        AttentionKernel::HostDense => {
            host_core(session, cfg, state, (layer, slot), w, x_dev, inject)
        }
        AttentionKernel::Dense => {
            let on_card = Card {
                n_pos,
                sel: Vec::new(),
                kernel: AttentionKernel::Dense,
            };
            match card_core(session, cfg, state, slot, w, x_dev, inject, &on_card, flow)? {
                None => host_core(session, cfg, state, (layer, slot), w, x_dev, inject),
                y => Ok(y),
            }
        }
        kernel => {
            let (keys, blocks) = (state.idx_k[slot].len(), state.idx_blk[slot].len());
            let mut on_card = Card {
                n_pos,
                sel: Vec::new(),
                kernel,
            };
            if kernel == AttentionKernel::Gather {
                let Some(sel) = gather_positions(session, cfg, state, slot, w, x_dev, pre, n_pos)?
                else {
                    return Ok(None);
                };
                on_card.sel = sel;
            }
            let run = card_core(session, cfg, state, slot, w, x_dev, inject, &on_card, flow);
            if !matches!(run, Ok(Some(_))) {
                // Đường host sẽ nối lại khoá của vị trí này.
                state.idx_k[slot].truncate(keys);
                state.idx_blk[slot].truncate(blocks);
                state.idx_lanes[slot].clear();
            }
            run
        }
    }
}

/// Cách lõi trên card chọn vị trí cho một token: mọi vị trí (`Dense`), `sel` có sẵn (`Gather`), hoặc host
/// chọn giữa bước (`Pipeline`).
struct Card {
    /// Số vị trí tính cả vị trí mới.
    n_pos: usize,
    sel: Vec<u32>,
    kernel: AttentionKernel,
}

/// Nối khoá indexer của vị trí mới vào `idx_k` và chọn các vị trí mà nó nhìn. `pre`: q và khoá đã
/// tính cho cả lô. `None`: card không nhận GEMV của indexer.
#[allow(clippy::too_many_arguments)]
fn gather_positions(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    slot: usize,
    w: &AttnWeights,
    x_dev: u64,
    pre: Option<(&[f32], &[f32])>,
    n_pos: usize,
) -> Result<Option<Vec<u32>>, ExpError> {
    let since = std::time::Instant::now();
    let heads_dim = cfg.indexer_heads * cfg.indexer_dim;
    let mut q_raw = vec![0f32; heads_dim];
    let mut key = vec![0f32; cfg.indexer_dim];
    if let Some((q, k)) = pre.filter(|(q, k)| q.len() == heads_dim && k.len() == key.len()) {
        q_raw.copy_from_slice(q);
        key.copy_from_slice(k);
    } else {
        let mats = [
            (w.indexer()?.q.bytes(session), heads_dim),
            (w.proj4()?[3].bytes(session), cfg.indexer_dim),
        ];
        let ys = &mut [&mut q_raw[..], &mut key[..]];
        if !crate::gpu::try_gemv_many_dev(&mats, x_dev, cfg.hidden, ys)? {
            return Ok(None);
        }
    }
    state.idx_k[slot].extend_from_slice(&key);
    let pos = state.tokens.len() as u32;
    let picked = positions_q(cfg, state, w, slot, q_raw, pos, n_pos)?;
    IDX_US.fetch_add(
        since.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    Ok(Some(picked.into_iter().map(|p| p as u32).collect()))
}

/// L11: lõi attention trên card; host chỉ nhận k/v/khoá indexer mới để giữ KV cache host (dùng khi
/// quay về đường CPU, ví dụ ngữ cảnh dài cần indexer). `None`: card không nhận, cache chưa đổi.
#[allow(clippy::too_many_arguments)]
fn card_core(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    slot: usize,
    w: &AttnWeights,
    x_dev: u64,
    inject: &mut [f32],
    card: &Card,
    flow: bool,
) -> Result<Option<u64>, ExpError> {
    let (head, kv_dim) = (cfg.head_dim, cfg.n_kv * cfg.head_dim);
    let pipeline = card.kernel == AttentionKernel::Pipeline;
    let pos = state.tokens.len() as u32;
    let table: Vec<f32> = cfg
        .rope_at(pos)
        .into_iter()
        .flat_map(|(s, c)| [s, c])
        .collect();
    let mut proj = proj_rows(session, cfg, w);
    // D5 đã nối khoá vào idx_k khi chọn sel. Ma trận rỗng để card bỏ cả GEMV thứ tư và DtoH khoá,
    // giữ nguyên thứ tự chọn và cộng.
    if !card.sel.is_empty() && super::super::ffn::MissOnCpu::active() {
        proj[3] = (&[], 0);
    }
    let mut kv_new = vec![0f32; 2 * kv_dim + proj[3].1];
    let mut since = std::time::Instant::now();
    let raw = &mut state.idx_k[slot];
    let blocks = &mut state.idx_blk[slot];
    let lanes = &mut state.idx_lanes[slot];
    let mut pick = |query: &[f32], key: &[f32]| -> Result<Vec<u32>, String> {
        // Chỉ tính trên CPU. Driver đang giữ khoá runtime CUDA.
        let tick = std::time::Instant::now();
        let result = pick_positions(cfg, w, card.n_pos, (raw, blocks, lanes), query, key);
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
    let y = crate::gpu::try_attn_dev(crate::gpu::AttnJob {
        proj,
        out: w.out.bytes(session),
        hidden: cfg.hidden,
        x_dev,
        q_norm: w.norms(session)[0],
        k_norm: w.norms(session)[1],
        full: w.plan.full_shape(),
        table: &table,
        slot,
        slots: state.k_cache.len(),
        n_q: cfg.n_q,
        n_kv: cfg.n_kv,
        head,
        eps: cfg.eps,
        k_cache: &state.k_cache[slot],
        v_cache: &state.v_cache[slot],
        kv_new: &mut kv_new,
        inject,
        sel: &card.sel,
        direct: pipeline,
        index,
        flow,
        put: None,
    })?;
    if y.is_none() {
        return Ok(None);
    }
    attn_tick(0, &mut since);
    if flow {
        return Ok(y);
    }
    let (k, rest) = kv_new.split_at(kv_dim);
    let (v, idx) = rest.split_at(kv_dim);
    let p_new = state.k_cache[slot].len() / kv_dim;
    state.k_cache[slot].extend_from_slice(k);
    state.v_cache[slot].extend_from_slice(v);
    if card.kernel == AttentionKernel::Dense {
        // Các đường khác đã nối khoá lúc chọn vị trí.
        state.idx_k[slot].extend_from_slice(idx);
    }
    push_lanes(&mut state.k_lanes[slot], k, p_new, head);
    attn_tick(2, &mut since);
    Ok(y)
}

/// q/k/v chiếu trên card, lõi attention trên CPU. Không dùng khi indexer cần q.
fn host_core(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    (layer, slot): (usize, usize),
    w: &AttnWeights,
    x_dev: u64,
    inject: &mut [f32],
) -> Result<Option<u64>, ExpError> {
    let kv_dim = cfg.n_kv * cfg.head_dim;
    let weights = proj_rows(session, cfg, w);
    // Không có khoá indexer thì bỏ GEMV thứ tư.
    let count = if w.idx_k.is_some() { 4 } else { 3 };
    let mut qg = vec![0f32; cfg.q_rows()];
    let mut k = vec![0f32; kv_dim];
    let mut v = vec![0f32; kv_dim];
    let mut idx_raw = vec![0f32; cfg.indexer_dim];
    let mut since = std::time::Instant::now();
    let ys = &mut [&mut qg[..], &mut k[..], &mut v[..], &mut idx_raw[..]][..count];
    if !crate::gpu::try_gemv_many_dev(&weights[..count], x_dev, cfg.hidden, ys)? {
        return Ok(None);
    }
    attn_tick(0, &mut since);
    crate::gpu::mix_read(inject, None)?;
    attn_tick(1, &mut since);
    // Đã loại trường hợp indexer cần q, nên lõi không đọc `x`.
    let attn = core(session, cfg, state, w, slot, &[], qg, k, v, &idx_raw)?;
    attn_tick(2, &mut since);
    let y =
        crate::gpu::gemv_enqueue(w.out.bytes(session), cfg.hidden, &attn)?.ok_or_else(|| {
            ExpError::Layout(llmk_env::text!(
                "attn_output lớp {layer} rời card",
                "attn_output of layer {layer} left the card"
            ))
        })?;
    attn_tick(3, &mut since);
    Ok(Some(y))
}
