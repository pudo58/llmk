use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::rope::{imrope, imrope_apply, imrope_table};
use super::state::ExpState;
use super::weights::AttnWeights;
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
    super::tensor::gemv_many(
        session,
        &w.proj,
        x,
        &mut [&mut qg, &mut k, &mut v, &mut idx_raw],
    )?;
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
        &[(qp, qd), (w.proj[3].bytes(session), cfg.indexer_dim)],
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
                &[(qp, heads_dim), (w.proj[3].bytes(session), cfg.indexer_dim)],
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
        let mut kv_new = vec![0f32; 2 * kv_dim + cfg.indexer_dim];
        let mut since = std::time::Instant::now();
        let proj: [(&[u8], usize); 4] = std::array::from_fn(|i| {
            (
                w.proj[i].bytes(session),
                [q_dim, kv_dim, kv_dim, cfg.indexer_dim][i],
            )
        });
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
    let rows = [q_dim, kv_dim, kv_dim, cfg.indexer_dim];
    let weights: [(&[u8], usize); 4] = std::array::from_fn(|i| (w.proj[i].bytes(session), rows[i]));
    let out_w = w.out.bytes(session);
    let mut qg = vec![0f32; q_dim];
    let mut k = vec![0f32; kv_dim];
    let mut v = vec![0f32; kv_dim];
    let mut idx_raw = vec![0f32; cfg.indexer_dim];
    let mut since = std::time::Instant::now();
    if !crate::gpu::try_gemv_many_dev(
        &weights,
        x_dev,
        cfg.hidden,
        &mut [&mut qg, &mut k, &mut v, &mut idx_raw],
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

#[allow(clippy::too_many_arguments)]
fn positions(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    w: &AttnWeights,
    slot: usize,
    x: &[f32],
    pos: u32,
    n_pos: usize,
) -> Result<Vec<usize>, ExpError> {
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
fn positions_q(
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
    let score_ptr = super::ffn::OutPtr(scores.as_mut_ptr());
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

fn indexer_query(cfg: &ExpConfig, q: &mut [f32], q_norm: &[f32], pos: u32) -> Result<(), ExpError> {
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

fn indexer_blocks(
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
fn pack_indexer(packed: &mut Vec<f32>, keys: &[f32], blocks: usize) {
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
fn indexer_scores(q: &[f32], packed: &[f32], blocks: usize) -> Vec<f32> {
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

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}

const DOT_LANES: usize = 8;

/// Ghi K của vị trí `p` (mọi kv head, `k.len() = n_kv * head`) vào bản xếp làn.
fn push_lanes(lanes: &mut Vec<f32>, k: &[f32], p: usize, head: usize) {
    let blk_len = k.len() * DOT_LANES;
    let (blk, lane) = (p / DOT_LANES, p % DOT_LANES);
    if lanes.len() < (blk + 1) * blk_len {
        lanes.resize((blk + 1) * blk_len, 0.0);
    }
    for (c, &val) in k.iter().enumerate() {
        let (kv, i) = (c / head, c % head);
        lanes[blk * blk_len + kv * head * DOT_LANES + i * DOT_LANES + lane] = val;
    }
}

/// Như `dot_lanes` nhưng 8 hàng K đã xếp làn: `blk[i * 8 + j] = row_j[i]` (vector hoá được).
fn dot_block(a: &[f32], blk: &[f32]) -> [f32; DOT_LANES] {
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
fn dot_lanes(a: &[f32], rows: &[&[f32]; DOT_LANES]) -> [f32; DOT_LANES] {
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

/// D1–D3: giữ phép chọn block chính xác trên host, gom projection và attention trên GPU.
#[allow(clippy::too_many_arguments)]
pub(super) fn dense_batch(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    w: &AttnWeights,
    plan: &mut crate::gpu::DenseBatch,
    x: u64,
    out: u64,
    n: usize,
) -> Result<bool, ExpError> {
    let Some(slot) = state.attn_slot[layer] else {
        return Ok(false);
    };
    let base = state.k_cache[slot].len() / 512;
    let compress = w.plan.compress;
    if !w.plan.batch_allowed(base + n)
        || state.idx_k[slot].len() != base * 128
        || state.v_cache[slot].len() != base * 512
    {
        return Ok(false);
    }
    let t0 = cfg.indexer_topk.saturating_sub(base).min(n);
    let since = std::time::Instant::now();
    let mut keys = vec![0.; n * 128];
    if !crate::gpu::try_gemv_rows_dev(
        &[(w.proj[3].bytes(session), 128)],
        2048,
        (x, 2048, n),
        &mut [&mut keys],
    )? {
        return Ok(false);
    }
    let mut q = vec![0.; (n - t0) * 512];
    if t0 < n {
        let qp = w.indexer()?.q.bytes(session);
        if !crate::gpu::try_gemv_rows_dev(
            &[(qp, 512)],
            2048,
            (x + t0 as u64 * 8192, 2048, n - t0),
            &mut [&mut q],
        )? {
            return Ok(false);
        }
    }
    let mut selected = vec![Vec::new(); n];
    let before = state.idx_blk[slot].len();
    state.idx_k[slot].extend_from_slice(&keys);
    let result = (|| -> Result<bool, ExpError> {
        if !q.is_empty() {
            let k_norm = &w.indexer()?.k_norm;
            let q_norm = &w.indexer()?.q_norm;
            let blocks = (base + n) / compress;
            indexer_blocks(
                cfg,
                &state.idx_k[slot],
                &mut state.idx_blk[slot],
                blocks,
                compress,
                k_norm,
            )?;
            let mut packed = Vec::new();
            pack_indexer(&mut packed, &state.idx_blk[slot], blocks);
            for (i, row) in q.as_chunks_mut::<512>().0.iter_mut().enumerate() {
                indexer_query(cfg, row, q_norm, (base + t0 + i) as u32)?;
            }
            let results: Vec<_> = (t0..n).map(|_| std::sync::OnceLock::new()).collect();
            llmk_cpu::parallel_for(n - t0, &|start, end| {
                for i in start..end {
                    let n_pos = base + t0 + i + 1;
                    let scores =
                        indexer_scores(&q[i * 512..(i + 1) * 512], &packed, n_pos / compress);
                    let picked = select_blocks(&scores, n_pos, compress, 2048);
                    results[i]
                        .get_or_init(|| picked.into_iter().map(|p| p as u32).collect::<Vec<_>>());
                }
            });
            state.idx_lanes[slot] = packed;
            for (dst, src) in selected[t0..].iter_mut().zip(results) {
                *dst = src
                    .into_inner()
                    .ok_or_else(|| ExpError::Layout("thiếu hàng indexer".into()))?;
            }
        }
        IDX_US.fetch_add(
            since.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let mut table = Vec::with_capacity(n * cfg.rope_dim.min(256));
        for pos in base..base + n {
            for (s, c) in imrope_table(
                256,
                pos as u32,
                cfg.rope_dim,
                cfg.rope_base,
                cfg.rope_sections,
            ) {
                table.extend_from_slice(&[s, c]);
            }
        }
        let mut new_k = vec![0.; n * 512];
        let mut new_v = vec![0.; n * 512];
        if !crate::gpu::attention_dense(
            plan,
            &mut crate::gpu::DenseAttention {
                weights: [w.proj[0], w.proj[1], w.proj[2], w.out].map(|m| m.bytes(session)),
                norms: [session.resident(w.q_norm), session.resident(w.k_norm)],
                slot,
                x,
                out,
                table: &table,
                eps: cfg.eps,
                selected: &selected,
                keys: &state.k_cache[slot],
                values: &state.v_cache[slot],
                new_k: &mut new_k,
                new_v: &mut new_v,
            },
        )? {
            return Ok(false);
        }
        for (i, row) in new_k.as_chunks::<512>().0.iter().enumerate() {
            push_lanes(&mut state.k_lanes[slot], row, base + i, 256);
        }
        state.k_cache[slot].extend_from_slice(&new_k);
        state.v_cache[slot].extend_from_slice(&new_v);
        Ok(true)
    })();
    if !matches!(result, Ok(true)) {
        state.idx_k[slot].truncate(base * 128);
        state.idx_blk[slot].truncate(before);
        state.idx_lanes[slot].clear();
    }
    result
}

#[cfg(test)]
mod tests {
    #[test]
    fn incremental_indexer_matches_full_packing() {
        let keys: Vec<f32> = (0..128 * 35).map(|x| x as f32).collect();
        let mut lanes = Vec::new();
        for n in [1, 7, 8, 9, 16, 17, 31, 35] {
            pack_indexer(&mut lanes, &keys, n);
            let mut full = Vec::new();
            pack_indexer(&mut full, &keys, n);
            assert_eq!(lanes, full);
        }
    }

    #[test]
    fn partial_selection_matches_full_sort_with_ties_and_tail() {
        for n in [2049, 2052, 4095, 4096, 4101] {
            for c in [2, 4, 16, 128] {
                let scores: Vec<_> = (0..n / c).map(|i| ((i * 13) % 23) as f32).collect();
                let mut order: Vec<_> = (0..n / c).collect();
                order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                order.truncate(2048 / c);
                order.sort_unstable();
                let expected: Vec<_> = order
                    .into_iter()
                    .flat_map(|b| b * c..(b + 1) * c)
                    .chain(n / c * c..n)
                    .collect();
                assert_eq!(select_blocks(&scores, n, c, 2048), expected);
            }
        }
    }

    #[test]
    fn indexer_packed_matches_causal_prefixes() {
        let vals: Vec<f32> = (0..128 * 19)
            .map(|i| ((i * 73 + i / 13) % 197) as f32 / 99. - 1.)
            .collect();
        let mut packed = vec![0.; 128 * 24];
        for (b, key) in vals.as_chunks::<128>().0.iter().enumerate() {
            for (d, &v) in key.iter().enumerate() {
                packed[(b / 8 * 128 + d) * 8 + b % 8] = v;
            }
        }
        let q = &vals[51..51 + 512];
        for blocks in [1, 7, 8, 9, 17, 19] {
            let got = super::indexer_scores(q, &packed, blocks);
            for (s, k) in got.iter().zip(vals.as_chunks::<128>().0) {
                let want = q
                    .as_chunks::<128>()
                    .0
                    .iter()
                    .map(|h| super::dot(h, k).max(0.))
                    .sum::<f32>()
                    * (1. / 128f32.sqrt());
                assert_eq!(s.to_bits(), want.to_bits());
            }
        }
    }

    use super::*;

    #[test]
    fn dot_lanes_matches_dot_bitwise() {
        let n = 256;
        let a: Vec<f32> = (0..n)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
            .collect();
        let rows: Vec<Vec<f32>> = (0..DOT_LANES)
            .map(|j| {
                (0..n)
                    .map(|i| (((i * 53 + j * 17) % 97) as f32 - 48.0) * 0.021)
                    .collect()
            })
            .collect();
        let refs: [&[f32]; DOT_LANES] = std::array::from_fn(|j| rows[j].as_slice());
        let got = dot_lanes(&a, &refs);
        for (g, row) in got.iter().zip(&rows) {
            assert_eq!(g.to_bits(), dot(&a, row).to_bits());
        }
        let mut blk = vec![0f32; n * DOT_LANES];
        for (j, row) in rows.iter().enumerate() {
            for (i, &val) in row.iter().enumerate() {
                blk[i * DOT_LANES + j] = val;
            }
        }
        assert_eq!(dot_block(&a, &blk).map(f32::to_bits), got.map(f32::to_bits));
        let mut lanes = Vec::new();
        for (j, row) in rows.iter().enumerate() {
            push_lanes(&mut lanes, row, j, n);
        }
        assert_eq!(lanes, blk);
        let zeros = vec![0f32; n];
        let neg: Vec<f32> = vec![-0.0; n];
        let zr: [&[f32]; DOT_LANES] = std::array::from_fn(|_| neg.as_slice());
        assert_eq!(
            dot_lanes(&zeros, &zr)[0].to_bits(),
            dot(&zeros, &neg).to_bits()
        );
    }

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
