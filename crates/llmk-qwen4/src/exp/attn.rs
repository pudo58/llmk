use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::rope::imrope;
use super::state::ExpState;
use super::tensor::{f32_named, gemv_named, gemv_named_many};
use crate::norm::rms_norm;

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
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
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
    gemv_named_many(
        session,
        &[
            &format!("blk.{layer}.attn_q.weight"),
            &format!("blk.{layer}.attn_k.weight"),
            &format!("blk.{layer}.attn_v.weight"),
            &format!("blk.{layer}.indexer.k_proj.weight"),
        ],
        x,
        &mut [&mut qg, &mut k, &mut v, &mut idx_raw],
    )?;
    let attn = core(session, cfg, state, layer, slot, x, &qg, k, v, &idx_raw)?;
    let mut out = vec![0f32; cfg.hidden];
    gemv_named(
        session,
        &format!("blk.{layer}.attn_output.weight"),
        &attn,
        &mut out,
    )?;
    Ok(out)
}

/// Attention với `x` đã nằm trên card (mixed của HC, L1): q/k/v/indexer-k trong một lần
/// đợi (đọc kèm `inject`), lõi trên CPU, GEMV output ở lại card. Trả con trỏ device của
/// đầu ra; `None` khi lớp cần `x` trên host (indexer q) hoặc trọng số không ở card.
pub fn step_dev(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    x_dev: u64,
    inject: &mut [f32],
) -> Result<Option<u64>, ExpError> {
    let slot = state.attn_slot[layer]
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không phải attention")))?;
    let head = cfg.head_dim;
    let q_dim = cfg.n_q * head * 2;
    let kv_dim = cfg.n_kv * head;
    let compress = cfg.compress.get(layer).copied().unwrap_or(0).max(0) as usize;
    let n_pos = state.k_cache[slot].len() / kv_dim.max(1) + 1;
    if compress > 1 && n_pos > cfg.indexer_topk {
        return Ok(None);
    }
    let names = [
        format!("blk.{layer}.attn_q.weight"),
        format!("blk.{layer}.attn_k.weight"),
        format!("blk.{layer}.attn_v.weight"),
        format!("blk.{layer}.indexer.k_proj.weight"),
    ];
    let rows = [q_dim, kv_dim, kv_dim, cfg.indexer_dim];
    let mut weights = Vec::with_capacity(names.len());
    for (name, rows) in names.iter().zip(rows) {
        weights.push((session.resident_tensor(name)?, rows));
    }
    let out_w = session.resident_tensor(&format!("blk.{layer}.attn_output.weight"))?;
    let mut qg = vec![0f32; q_dim];
    let mut k = vec![0f32; kv_dim];
    let mut v = vec![0f32; kv_dim];
    let mut idx_raw = vec![0f32; cfg.indexer_dim];
    if !crate::gpu::try_gemv_many_dev(
        &weights,
        x_dev,
        cfg.hidden,
        &mut [&mut qg, &mut k, &mut v, &mut idx_raw],
    )? {
        return Ok(None);
    }
    crate::gpu::mix_read(inject, None)?;
    // Đã loại trường hợp indexer cần q, nên lõi không đọc `x`.
    let attn = core(session, cfg, state, layer, slot, &[], &qg, k, v, &idx_raw)?;
    crate::gpu::gemv_enqueue(out_w, cfg.hidden, &attn)?
        .map(Some)
        .ok_or_else(|| ExpError::Layout(format!("attn_output lớp {layer} rời card")))
}

/// RMS/RoPE q k, ghi KV cache, chọn vị trí, softmax từng head. Trả `attn` trước GEMV output.
#[allow(clippy::too_many_arguments)]
fn core(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    slot: usize,
    x: &[f32],
    qg: &[f32],
    mut k: Vec<f32>,
    v: Vec<f32>,
    idx_raw: &[f32],
) -> Result<Vec<f32>, ExpError> {
    let head = cfg.head_dim;
    let kv_dim = cfg.n_kv * head;
    let q_norm = f32_named(session, &format!("blk.{layer}.attn_q_norm.weight"))?;
    let k_norm = f32_named(session, &format!("blk.{layer}.attn_k_norm.weight"))?;
    let mut q = vec![0f32; cfg.n_q * head];
    let mut gate = vec![0f32; cfg.n_q * head];
    let mut scratch = vec![0f32; head];
    for h in 0..cfg.n_q {
        let src = h * head * 2;
        q[h * head..(h + 1) * head].copy_from_slice(&qg[src..src + head]);
        gate[h * head..(h + 1) * head].copy_from_slice(&qg[src + head..src + head * 2]);
        rms_norm(&q[h * head..(h + 1) * head], &q_norm, cfg.eps, &mut scratch)?;
        q[h * head..(h + 1) * head].copy_from_slice(&scratch);
    }
    for h in 0..cfg.n_kv {
        let mut normed = vec![0f32; head];
        rms_norm(&k[h * head..(h + 1) * head], &k_norm, cfg.eps, &mut normed)?;
        k[h * head..(h + 1) * head].copy_from_slice(&normed);
    }
    let pos = state.tokens.len() as u32;
    for h in 0..cfg.n_q {
        imrope(
            &mut q[h * head..(h + 1) * head],
            pos,
            cfg.rope_dim,
            cfg.rope_base,
            cfg.rope_sections,
        );
    }
    for h in 0..cfg.n_kv {
        imrope(
            &mut k[h * head..(h + 1) * head],
            pos,
            cfg.rope_dim,
            cfg.rope_base,
            cfg.rope_sections,
        );
    }
    state.k_cache[slot].extend_from_slice(&k);
    state.v_cache[slot].extend_from_slice(&v);
    state.idx_k[slot].extend_from_slice(idx_raw);
    let n_pos = state.k_cache[slot].len() / kv_dim;
    let selected = positions(session, cfg, state, layer, slot, x, pos, n_pos)?;
    let scale = 1.0 / (head as f32).sqrt();
    let group = cfg.n_q / cfg.n_kv;
    let mut attn = vec![0f32; cfg.n_q * head];
    let k_cache = &state.k_cache[slot];
    let v_cache = &state.v_cache[slot];
    let attn_ptr = super::ffn::OutPtr(attn.as_mut_ptr());
    // Mỗi head độc lập; chia head cho pool. Thứ tự cộng trong head giữ nguyên.
    llmk_cpu::parallel_for(cfg.n_q, &|start, end| {
        let mut scores = Vec::with_capacity(selected.len());
        for h in start..end {
            // SAFETY: head `h` chỉ ghi `attn[h*head..(h+1)*head]`; các khoảng không chồng nhau.
            let out = unsafe { std::slice::from_raw_parts_mut(attn_ptr.get().add(h * head), head) };
            let kv = h / group;
            let qh = &q[h * head..(h + 1) * head];
            scores.clear();
            for &p in &selected {
                let at = p * kv_dim + kv * head;
                scores.push(dot(qh, &k_cache[at..at + head]) * scale);
            }
            softmax(&mut scores);
            for (w, &p) in scores.iter().zip(selected.iter()) {
                let at = p * kv_dim + kv * head;
                for (o, v) in out.iter_mut().zip(&v_cache[at..at + head]) {
                    *o += w * v;
                }
            }
            let mut g = gate[h * head..(h + 1) * head].to_vec();
            llmk_cpu::sigmoid_inplace(&mut g);
            for (a, g) in out.iter_mut().zip(&g) {
                *a *= g;
            }
        }
    });
    Ok(attn)
}

#[allow(clippy::too_many_arguments)]
fn positions(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    slot: usize,
    x: &[f32],
    pos: u32,
    n_pos: usize,
) -> Result<Vec<usize>, ExpError> {
    let compress = cfg.compress.get(layer).copied().unwrap_or(0).max(0) as usize;
    if compress <= 1 || n_pos <= cfg.indexer_topk {
        return Ok((0..n_pos).collect());
    }
    let n_blocks = n_pos / compress;
    let dim = cfg.indexer_dim;
    let k_norm = f32_named(session, &format!("blk.{layer}.indexer.k_norm.weight"))?;
    let q_norm = f32_named(session, &format!("blk.{layer}.indexer.q_norm.weight"))?;
    let mut q = vec![0f32; cfg.indexer_heads * dim];
    gemv_named(
        session,
        &format!("blk.{layer}.indexer.q_proj.weight"),
        x,
        &mut q,
    )?;
    for h in 0..cfg.indexer_heads {
        let mut normed = vec![0f32; dim];
        rms_norm(&q[h * dim..(h + 1) * dim], &q_norm, cfg.eps, &mut normed)?;
        q[h * dim..(h + 1) * dim].copy_from_slice(&normed);
        imrope(
            &mut q[h * dim..(h + 1) * dim],
            pos,
            cfg.rope_dim,
            cfg.rope_base,
            cfg.rope_sections,
        );
    }
    let raw = &state.idx_k[slot];
    let mut scores = vec![0f32; n_blocks];
    let inv = 1.0 / (dim as f32).sqrt();
    for (b, score) in scores.iter_mut().enumerate() {
        let mut mean = vec![0f32; dim];
        for m in 0..compress {
            let at = (b * compress + m) * dim;
            for i in 0..dim {
                mean[i] += raw[at + i];
            }
        }
        for v in &mut mean {
            *v /= compress as f32;
        }
        let mut normed = vec![0f32; dim];
        rms_norm(&mean, &k_norm, cfg.eps, &mut normed)?;
        imrope(
            &mut normed,
            (b * compress) as u32,
            cfg.rope_dim,
            cfg.rope_base,
            cfg.rope_sections,
        );
        let mut sum = 0.0f32;
        for h in 0..cfg.indexer_heads {
            let d = dot(&q[h * dim..(h + 1) * dim], &normed);
            sum += d.max(0.0);
        }
        *score = sum * inv;
    }
    Ok(select_blocks(&scores, n_pos, compress, cfg.indexer_topk))
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}

fn softmax(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in scores.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in scores.iter_mut() {
            *v /= sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_context_keeps_every_position() {
        let scores = [0.0, 1.0, 2.0];
        assert_eq!(
            select_blocks(&scores, 10, 4, 2048),
            (0..10).collect::<Vec<_>>()
        );
    }

    #[test]
    fn keeps_top_blocks_and_the_tail() {
        let scores = [0.1, 5.0, 0.2, 4.0, 0.0];
        let got = select_blocks(&scores, 22, 4, 8);
        assert_eq!(got, vec![4, 5, 6, 7, 12, 13, 14, 15, 20, 21]);
    }
}
