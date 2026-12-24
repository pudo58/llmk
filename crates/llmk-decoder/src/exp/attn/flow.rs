//! Attention của token chạy liền (`LLMK_GPU_FLOW`): K/V mới về host ở cuối token.

use super::*;

/// Như `step_dev` nhưng không đợi K/V và `inject`. Quá `indexer_topk` vị trí, host vẫn phải đợi
/// khoá indexer để chọn block. Chỉ nhận `Dense` (khoá indexer mới về cùng K/V) và `Pipeline`
/// (khoá đã nối lúc chọn block); `None` với kernel khác, caller đi đường thường.
pub fn step_flow(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    w: &AttnWeights,
    x_dev: u64,
) -> Result<Option<u64>, ExpError> {
    use super::super::plan::AttentionKernel::{Dense, Pipeline};
    let Some(slot) = state.attn_slot[layer] else {
        return Ok(None);
    };
    if state.long.is_some() {
        let mut inject = vec![0f32; cfg.hc];
        return long_step(session, cfg, state, slot, w, x_dev, &mut inject, true);
    }
    let n_pos = state.k_cache[slot].len() / (cfg.n_kv * cfg.head_dim).max(1) + 1;
    if !matches!(w.plan.select(n_pos, false), Dense | Pipeline) {
        return Ok(None);
    }
    let mut inject = vec![0f32; cfg.hc];
    step_dev_pre(
        session,
        cfg,
        state,
        layer,
        w,
        x_dev,
        &mut inject,
        None,
        true,
    )
}

/// Nối K, V và khoá indexer của vị trí mới vào KV host. Với `Pipeline` phần khoá rỗng: khoá đã
/// nối lúc chọn block.
pub fn push_new(cfg: &ExpConfig, state: &mut ExpState, slot: usize, row: &[f32]) {
    let kv_dim = cfg.n_kv * cfg.head_dim;
    let (k, rest) = row.split_at(kv_dim);
    let (v, idx) = rest.split_at(kv_dim);
    if let Some(long) = &mut state.long {
        return long.slots[slot].push(k, v);
    }
    let at = state.k_cache[slot].len() / kv_dim.max(1);
    state.k_cache[slot].extend_from_slice(k);
    state.v_cache[slot].extend_from_slice(v);
    state.idx_k[slot].extend_from_slice(idx);
    push_lanes(&mut state.k_lanes[slot], k, at, cfg.head_dim);
}

/// Số f32 K/V và khoá indexer mới mỗi token của mọi lớp attention.
pub fn new_floats(cfg: &ExpConfig) -> usize {
    let layers = cfg.recurrent.iter().filter(|&&r| !r).count();
    layers * (2 * cfg.n_kv * cfg.head_dim + cfg.indexer_dim)
}
