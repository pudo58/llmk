use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::rope::{imrope, imrope_apply, imrope_table};
use super::state::ExpState;
use super::weights::{AttnOss, AttnWeights};
use crate::norm::rms_norm;
use llmk_consts::decoder::exp::attn::DOT_LANES;

mod scores;
use scores::*;
mod batch;
pub(crate) use batch::*;
mod card;
pub use card::step_dev_pre;
mod flow;
pub(crate) use flow::*;
mod full;
pub(crate) use full::*;
mod host_batch;
pub(crate) use host_batch::*;
mod long;
use long::long_step;
pub(crate) use long::{lengthen, long_batch};
mod relay;
pub(crate) use relay::*;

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
    let slot = state.attn_slot[layer].ok_or_else(|| {
        ExpError::Layout(llmk_env::text!(
            "lớp {layer} không phải attention",
            "layer {layer} is not attention"
        ))
    })?;
    let head = cfg.head_dim;
    let kv_dim = cfg.n_kv * head;
    let mut qg = vec![0f32; cfg.q_rows()];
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
    let attn = core(session, cfg, state, w, slot, x, qg, k, v, &idx_raw)?;
    let mut out = vec![0f32; cfg.hidden];
    w.out.gemv(session, &attn, &mut out)?;
    if let Some(oss) = &w.oss {
        out.iter_mut().zip(&oss.out_bias).for_each(|(x, b)| *x += b);
    }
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
    step_dev_pre(session, cfg, state, layer, w, x_dev, inject, None, false)
}

/// Nối khoá indexer `key` của vị trí mới rồi chọn các vị trí mà `query` nhìn, tăng dần. `keys` là
/// (khoá thô, khoá khối, khoá khối xếp làn) của lớp; `n_pos` tính cả vị trí mới.
fn pick_positions(
    cfg: &ExpConfig,
    w: &AttnWeights,
    n_pos: usize,
    (raw, blocks, lanes): (&mut Vec<f32>, &mut Vec<f32>, &mut Vec<f32>),
    query: &[f32],
    key: &[f32],
) -> Result<Vec<u32>, ExpError> {
    if raw.len() != (n_pos - 1) * 128 || key.len() != 128 || query.len() != 512 {
        return Err(ExpError::Layout(
            llmk_env::tr!(
                "indexer decode lệch kích thước",
                "decode indexer size mismatch"
            )
            .into(),
        ));
    }
    let compress = w.plan.compress;
    let count = n_pos / compress.max(1);
    raw.extend_from_slice(key);
    if blocks.len() < count * 128 {
        let norm = &w.indexer()?.k_norm;
        indexer_blocks(cfg, raw, blocks, count, compress, norm)?;
    }
    let mut q = query.to_vec();
    indexer_query(cfg, &mut q, &w.indexer()?.q_norm, n_pos as u32 - 1)?;
    // Đường khác có thể đã thêm khoá vào nhóm 8 cuối.
    pack_indexer(lanes, blocks, count);
    let scores = indexer_scores(&q, lanes, count);
    let picked = select_blocks(&scores, n_pos, compress, cfg.indexer_topk);
    Ok(picked.into_iter().map(|v| v as u32).collect())
}

/// q, k, v và khoá indexer cùng số hàng; thiếu khoá indexer thì phần tử cuối là `(&[], 0)`.
fn proj_rows<'a>(session: &'a Session, cfg: &ExpConfig, w: &AttnWeights) -> [(&'a [u8], usize); 4] {
    let head = cfg.head_dim;
    let rows = [cfg.q_rows(), cfg.n_kv * head, cfg.n_kv * head];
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

/// Xếp cặp chiều liền nhau `(2i, 2i + 1)` thành `(i, i + d/2)`, dạng mà RoPE, cache K và card dùng. q và k
/// đổi chỗ như nhau nên tích vô hướng giữ nguyên.
fn split_pairs(head: &mut [f32]) {
    let half = head.len() / 2;
    let old = head.to_vec();
    for (i, pair) in old.as_chunks::<2>().0.iter().enumerate() {
        head[i] = pair[0];
        head[i + half] = pair[1];
    }
}

/// Cộng bias (nếu model có) vào q, k, v vừa chiếu của một token.
fn add_bias(w: &AttnWeights, q: &mut [f32], k: &mut [f32], v: &mut [f32]) {
    let rows = q.iter_mut().chain(k).chain(v);
    rows.zip(&w.bias).for_each(|(x, b)| *x += b);
}

/// RMSNorm (nếu model có) rồi RoPE cho từng head của q (hàng thô `qg`, kèm cổng nếu có) và của `k` tại chỗ. Trả
/// `(q, cổng)`; cổng rỗng khi model không có.
fn norm_rope(
    cfg: &ExpConfig,
    w: &AttnWeights,
    qg: &[f32],
    k: &mut [f32],
    table: &[(f32, f32)],
) -> Result<(Vec<f32>, Vec<f32>), ExpError> {
    let head = cfg.head_dim;
    let q_norm = &w.q_norm_f32;
    let k_norm = &w.k_norm_f32;
    let mut q = vec![0f32; cfg.n_q * head];
    // Rỗng khi model không có cổng.
    let mut gate = vec![0f32; cfg.q_rows() - cfg.n_q * head];
    let width = cfg.q_rows() / cfg.n_q;
    let mut scratch = vec![0f32; head];
    for h in 0..cfg.n_q {
        let (qh, gh) = qg[h * width..(h + 1) * width].split_at(head);
        q[h * head..(h + 1) * head].copy_from_slice(qh);
        if !gh.is_empty() {
            gate[h * head..(h + 1) * head].copy_from_slice(gh);
        }
        if cfg.qk_norm {
            rms_norm(&q[h * head..(h + 1) * head], q_norm, cfg.eps, &mut scratch)?;
            q[h * head..(h + 1) * head].copy_from_slice(&scratch);
        }
    }
    for h in 0..if cfg.qk_norm { cfg.n_kv } else { 0 } {
        let mut normed = vec![0f32; head];
        rms_norm(&k[h * head..(h + 1) * head], k_norm, cfg.eps, &mut normed)?;
        k[h * head..(h + 1) * head].copy_from_slice(&normed);
    }
    if cfg.rope_pairs {
        q.chunks_exact_mut(head).for_each(split_pairs);
        k.chunks_exact_mut(head).for_each(split_pairs);
    }
    for h in 0..cfg.n_q {
        imrope_apply(&mut q[h * head..(h + 1) * head], table);
    }
    for h in 0..cfg.n_kv {
        imrope_apply(&mut k[h * head..(h + 1) * head], table);
    }
    Ok((q, gate))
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
    mut qg: Vec<f32>,
    mut k: Vec<f32>,
    mut v: Vec<f32>,
    idx_raw: &[f32],
) -> Result<Vec<f32>, ExpError> {
    if state.long.is_some() {
        return Err(ExpError::Layout(
            llmk_env::tr!("chuỗi dài cần card", "long sequences need a card").into(),
        ));
    }
    let head = cfg.head_dim;
    let kv_dim = cfg.n_kv * head;
    let pos = state.tokens.len() as u32;
    // L10: bảng sin/cos tính một lần cho mọi head q và k (trước đây mỗi head tính lại).
    let table = cfg.rope_at(pos);
    add_bias(w, &mut qg, &mut k, &mut v);
    let (q, gate) = norm_rope(cfg, w, &qg, &mut k, &table)?;
    state.k_cache[slot].extend_from_slice(&k);
    let p_new = state.k_cache[slot].len() / kv_dim - 1;
    if cfg.dense() && p_new > 0 && state.k_lanes[slot].is_empty() {
        // Prompt đã đọc trên card, lớp này về CPU lúc viết: xếp lại K theo làn một lần.
        for (p, row) in state.k_cache[slot]
            .chunks_exact(kv_dim)
            .enumerate()
            .take(p_new)
        {
            push_lanes(&mut state.k_lanes[slot], row, p, head);
        }
    }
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
    let attn = core_attend(
        cfg,
        state,
        slot,
        (&q, &gate),
        &selected,
        n_pos,
        w.oss.as_deref(),
    );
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

/// Các head `heads` của một token trên luồng đang gọi: softmax trên các vị trí `selected`, nhân cổng
/// sigmoid (`gate` rỗng: không cổng). `out` là phần của các head đó, vào bằng 0. `n_pos` là số vị trí
/// token này nhìn; cache của `slot` có thể dài hơn.
#[allow(clippy::too_many_arguments)]
fn attend_heads(
    cfg: &ExpConfig,
    state: &ExpState,
    slot: usize,
    (q, gate): (&[f32], &[f32]),
    selected: &[usize],
    n_pos: usize,
    oss: Option<&AttnOss>,
    heads: std::ops::Range<usize>,
    out: &mut [f32],
) {
    let head = cfg.head_dim;
    let kv_dim = cfg.n_kv * head;
    let scale = 1.0 / (head as f32).sqrt();
    let group = cfg.n_q / cfg.n_kv;
    let k_cache = &state.k_cache[slot];
    let v_cache = &state.v_cache[slot];
    let k_lanes = &state.k_lanes[slot];
    // Mọi vị trí theo thứ tự (ngữ cảnh ngắn): dùng bản xếp làn, 8 vị trí một vector.
    let dense =
        selected.len() == n_pos && k_lanes.len() >= n_pos.div_ceil(DOT_LANES) * kv_dim * DOT_LANES;
    let ns = selected.len();
    let mut scores: Vec<f32> = Vec::new();
    let mut h0 = heads.start;
    while h0 < heads.end {
        let kv = h0 / group;
        let h1 = heads.end.min((kv + 1) * group);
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
            let sink = oss.map(|oss| oss.sinks[h0 + r]);
            softmax_with(&mut scores[r * ns..(r + 1) * ns], sink);
        }
        let outs = &mut out[(h0 - heads.start) * head..(h1 - heads.start) * head];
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
        let gated = if gate.is_empty() { 0 } else { nh };
        for (r, out) in outs.chunks_exact_mut(head).take(gated).enumerate() {
            let h = h0 + r;
            let mut g = gate[h * head..(h + 1) * head].to_vec();
            llmk_cpu::sigmoid_inplace(&mut g);
            for (a, g) in out.iter_mut().zip(&g) {
                *a *= g;
            }
        }
        h0 = h1;
    }
}

/// Softmax từng head trên các vị trí `selected`, nhân cổng sigmoid (`gate` rỗng: không cổng).
/// Trả `attn`.
fn core_attend(
    cfg: &ExpConfig,
    state: &ExpState,
    slot: usize,
    (q, gate): (&[f32], &[f32]),
    selected: &[usize],
    n_pos: usize,
    oss: Option<&AttnOss>,
) -> Vec<f32> {
    let head = cfg.head_dim;
    let mut attn = vec![0f32; cfg.n_q * head];
    let attn_ptr = super::ffn::OutPtr(attn.as_mut_ptr());
    // Chia head cho pool; trong một phần, các head cùng kv chạy chung (L9) để mỗi khối K/V
    // chỉ đọc một lần. Thứ tự cộng của từng head giữ nguyên như bản một-head-một-lượt.
    llmk_cpu::parallel_for(cfg.n_q, &|start, end| {
        // SAFETY: phần này chỉ ghi `attn[start*head..end*head]`; các phần không chồng nhau.
        let out = unsafe {
            std::slice::from_raw_parts_mut(attn_ptr.get().add(start * head), (end - start) * head)
        };
        attend_heads(
            cfg,
            state,
            slot,
            (q, gate),
            selected,
            n_pos,
            oss,
            start..end,
            out,
        );
    });
    attn
}

#[cfg(test)]
mod tests;
