//! Vị trí và điểm của attention trên CPU: indexer, chọn khối, tích vô hướng theo làn, softmax.

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn positions(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    w: &AttnWeights,
    slot: usize,
    x: &[f32],
    pos: u32,
    n_pos: usize,
) -> Result<Vec<usize>, ExpError> {
    if let Some(window) = w.oss.as_ref().and_then(|oss| oss.window) {
        return Ok((n_pos.saturating_sub(window)..n_pos).collect());
    }
    let compress = w.plan.compress;
    if compress <= 1 || n_pos <= cfg.indexer_topk {
        return Ok((0..n_pos).collect());
    }
    let mut q = vec![0f32; cfg.indexer_heads * cfg.indexer_dim];
    w.indexer()?.q.gemv(session, x, &mut q)?;
    positions_q(cfg, state, w, slot, q, pos, n_pos)
}

/// Như `positions` nhưng q indexer thô (`indexer_heads * indexer_dim`) đã có sẵn.
#[allow(clippy::too_many_arguments)]
pub(super) fn positions_q(
    cfg: &ExpConfig,
    state: &mut ExpState,
    w: &AttnWeights,
    slot: usize,
    mut q: Vec<f32>,
    pos: u32,
    n_pos: usize,
) -> Result<Vec<usize>, ExpError> {
    let compress = w.plan.compress;
    let n_blocks = n_pos / compress.max(1);
    let dim = cfg.indexer_dim;
    let k_norm = &w.indexer()?.k_norm;
    let q_norm = &w.indexer()?.q_norm;
    indexer_query(cfg, &mut q, q_norm, pos)?;
    indexer_blocks(
        cfg,
        &state.idx_k[slot],
        &mut state.idx_blk[slot],
        n_blocks,
        compress,
        k_norm,
    )?;
    let blk = &state.idx_blk[slot];
    let mut scores = vec![0f32; n_blocks];
    let inv = 1.0 / (dim as f32).sqrt();
    let heads = cfg.indexer_heads;
    let score_ptr = super::super::ffn::OutPtr(scores.as_mut_ptr());
    // Điểm từng khối độc lập nhau: chia khối cho pool, mỗi điểm cộng đúng thứ tự cũ.
    llmk_cpu::parallel_for(n_blocks, &|start, end| {
        // SAFETY: phần này chỉ ghi `scores[start..end]`; các phần không chồng nhau.
        let out =
            unsafe { std::slice::from_raw_parts_mut(score_ptr.get().add(start), end - start) };
        for (score, b) in out.iter_mut().zip(start..end) {
            let normed = &blk[b * dim..(b + 1) * dim];
            let mut sum = 0.0f32;
            for h in 0..heads {
                let d = dot(&q[h * dim..(h + 1) * dim], normed);
                sum += d.max(0.0);
            }
            *score = sum * inv;
        }
    });
    Ok(select_blocks(&scores, n_pos, compress, cfg.indexer_topk))
}

pub(super) fn indexer_query(
    cfg: &ExpConfig,
    q: &mut [f32],
    q_norm: &[f32],
    pos: u32,
) -> Result<(), ExpError> {
    let dim = cfg.indexer_dim;
    let table = imrope_table(dim, pos, cfg.rope_dim, cfg.rope_base, cfg.rope_sections);
    let mut normed = vec![0f32; dim];
    for h in 0..cfg.indexer_heads {
        rms_norm(&q[h * dim..(h + 1) * dim], q_norm, cfg.eps, &mut normed)?;
        q[h * dim..(h + 1) * dim].copy_from_slice(&normed);
        imrope_apply(&mut q[h * dim..(h + 1) * dim], &table);
    }
    Ok(())
}

pub(super) fn indexer_blocks(
    cfg: &ExpConfig,
    raw: &[f32],
    blk: &mut Vec<f32>,
    n_blocks: usize,
    compress: usize,
    k_norm: &[f32],
) -> Result<(), ExpError> {
    let dim = cfg.indexer_dim;
    // Khoá khối đã đủ được tính một lần và giữ trong `idx_blk` (cùng phép tính, trùng bit).
    let have = blk.len() / dim;
    for b in have..n_blocks {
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
        rms_norm(&mean, k_norm, cfg.eps, &mut normed)?;
        imrope(
            &mut normed,
            (b * compress) as u32,
            cfg.rope_dim,
            cfg.rope_base,
            cfg.rope_sections,
        );
        blk.extend_from_slice(&normed);
    }
    Ok(())
}

/// Bổ sung các nhóm còn thiếu, ghi lại nhóm cuối có thể chưa đủ 8 khoá.
pub(super) fn pack_indexer(packed: &mut Vec<f32>, keys: &[f32], blocks: usize) {
    let start = (packed.len() / 128).saturating_sub(DOT_LANES);
    packed.resize(blocks.next_multiple_of(DOT_LANES) * 128, 0.);
    for (i, key) in keys
        .as_chunks::<128>()
        .0
        .iter()
        .enumerate()
        .take(blocks)
        .skip(start)
    {
        for (d, &val) in key.iter().enumerate() {
            packed[(i / DOT_LANES * 128 + d) * DOT_LANES + i % DOT_LANES] = val;
        }
    }
}

/// Tính 8 điểm một lần, giữ nguyên thứ tự cộng của dot và thứ tự các head.
/// Chỉ các block đã đủ tại vị trí hiện tại được đưa vào select_blocks.
pub(super) fn indexer_scores(q: &[f32], packed: &[f32], blocks: usize) -> Vec<f32> {
    let mut scores = vec![0f32; blocks];
    #[cfg(target_arch = "x86_64")]
    if q.len() == 512 && std::is_x86_feature_detected!("avx") {
        // SAFETY: CPU hỗ trợ AVX, q có bốn head, mỗi head 128 kênh.
        unsafe { score_four_heads(q, packed, &mut scores) };
        return scores;
    }
    let inv = 1. / 128f32.sqrt();
    for (chunk, keys) in scores
        .chunks_mut(DOT_LANES)
        .zip(packed.as_chunks::<1024>().0)
    {
        for head in q.as_chunks::<128>().0 {
            let ds = dot_block(head, keys);
            for (s, d) in chunk.iter_mut().zip(ds) {
                *s += d.max(0.);
            }
        }
        for s in chunk {
            *s *= inv;
        }
    }
    scores
}

/// 4 chuỗi cộng độc lập, cùng dùng 8 khoá. Giữ mul/add tách rời như dot.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn score_four_heads(q: &[f32], packed: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let inv = 1. / 128f32.sqrt();
    for (dst, keys) in out.chunks_mut(8).zip(packed.as_chunks::<1024>().0) {
        let mut sums = [_mm256_set1_ps(-0.0); 4];
        for (i, col) in keys.as_chunks::<8>().0.iter().enumerate() {
            // SAFETY: col chứa đúng 8 f32, loadu không đòi căn hàng.
            let k = unsafe { _mm256_loadu_ps(col.as_ptr()) };
            for h in 0..4 {
                sums[h] = _mm256_add_ps(sums[h], _mm256_mul_ps(k, _mm256_set1_ps(q[h * 128 + i])));
            }
        }
        let zero = _mm256_setzero_ps();
        let mut total = zero;
        for s in sums {
            total = _mm256_add_ps(total, _mm256_max_ps(s, zero));
        }
        let mut tmp = [0f32; 8];
        // SAFETY: tmp có đúng 8 f32, storeu không đòi căn hàng.
        unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), _mm256_mul_ps(total, _mm256_set1_ps(inv))) };
        dst.copy_from_slice(&tmp[..dst.len()]);
    }
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}

/// Ghi K của vị trí `p` (mọi kv head, `k.len() = n_kv * head`) vào bản xếp làn. Bản đang thiếu vị trí
/// trước `p` (`KvLate::lanes`) thì để nguyên: nối vào sẽ để lại chỗ trống bằng 0 ở giữa.
pub(super) fn push_lanes(lanes: &mut Vec<f32>, k: &[f32], p: usize, head: usize) {
    let blk_len = k.len() * DOT_LANES;
    let (blk, lane) = (p / DOT_LANES, p % DOT_LANES);
    if lanes.len() < p.div_ceil(DOT_LANES) * blk_len {
        return;
    }
    if lanes.len() < (blk + 1) * blk_len {
        lanes.resize((blk + 1) * blk_len, 0.0);
    }
    for (c, &val) in k.iter().enumerate() {
        let (kv, i) = (c / head, c % head);
        lanes[blk * blk_len + kv * head * DOT_LANES + i * DOT_LANES + lane] = val;
    }
}

/// Như `dot_lanes` nhưng 8 hàng K đã xếp làn: `blk[i * 8 + j] = row_j[i]` (vector hoá được).
pub(super) fn dot_block(a: &[f32], blk: &[f32]) -> [f32; DOT_LANES] {
    let start: f32 = std::iter::empty::<f32>().sum();
    let mut acc = [start; DOT_LANES];
    for (&u, col) in a.iter().zip(blk.as_chunks::<DOT_LANES>().0) {
        for j in 0..DOT_LANES {
            acc[j] += u * col[j];
        }
    }
    acc
}

/// `DOT_LANES` tích vô hướng cùng lúc; mỗi làn cộng theo đúng thứ tự (và giá trị khởi đầu)
/// của `dot` nên kết quả trùng bit, chỉ khác là các chuỗi cộng chạy song song (ILP).
pub(super) fn dot_lanes(a: &[f32], rows: &[&[f32]; DOT_LANES]) -> [f32; DOT_LANES] {
    let start: f32 = std::iter::empty::<f32>().sum();
    let mut acc = [start; DOT_LANES];
    let n = a.len();
    let rows: [&[f32]; DOT_LANES] = std::array::from_fn(|j| &rows[j][..n]);
    for (i, &u) in a.iter().enumerate() {
        for j in 0..DOT_LANES {
            acc[j] += u * rows[j][i];
        }
    }
    acc
}

/// Softmax tại chỗ. `sink` là điểm của một vị trí ảo cùng chia khối lượng.
pub(super) fn softmax_with(scores: &mut [f32], sink: Option<f32>) {
    let first = sink.unwrap_or(f32::NEG_INFINITY);
    let max = scores.iter().copied().fold(first, f32::max);
    let mut sum = sink.map_or(0.0, |sink| crate::exp::math::exp32(sink - max));
    for v in scores.iter_mut() {
        *v = crate::exp::math::exp32(*v - max);
        sum += *v;
    }
    if sum > 0.0 {
        for v in scores.iter_mut() {
            *v /= sum;
        }
    }
}
