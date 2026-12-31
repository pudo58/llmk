//! Attention prefill theo lô cho hình dạng mà kernel attention trên card chưa có (`qwen3moe`): chiếu
//! q/k/v cả lô trên card, lõi trên CPU chia theo token, rồi chiếu ra cả lô trên card.

use super::*;

/// Card không có kernel attention theo lô cho lớp này, nhưng mọi hàng nhìn cả prefix nên không cần
/// indexer.
pub(crate) fn host_batch_ready(state: &ExpState, w: &AttnWeights) -> bool {
    state.long.is_none() && w.idx_k.is_none() && w.plan.host_batch()
}

/// Attention của `n` token có `x` (`[n, hidden]`) trên card; đầu ra ghi vào `ys` cùng dạng. K/V mới nối
/// vào cache host. `heads` là vùng tạm trên card cho đầu ra của lõi, cần khi phép chiếu ra không phải
/// Q4_K/Q6_K. `inject` là (vùng trên card, đích) của gain. `false`: card không nhận, cache
/// chưa đổi.
#[allow(clippy::too_many_arguments)]
pub(crate) fn host_batch(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    w: &AttnWeights,
    (x, ys, heads): (u64, u64, u64),
    n: usize,
    inject: (u64, &mut [f32]),
) -> Result<bool, ExpError> {
    let Some(slot) = state.attn_slot[layer] else {
        return Ok(false);
    };
    let (hidden, head, kv_dim) = (cfg.hidden, cfg.head_dim, cfg.n_kv * cfg.head_dim);
    let mut qg = vec![0f32; n * cfg.q_rows()];
    let mut k = vec![0f32; n * kv_dim];
    let mut v = vec![0f32; n * kv_dim];
    let mats = proj_rows(session, cfg, w);
    let projected = crate::gpu::try_gemv_rows_dev(
        &mats[..3],
        hidden,
        (x, hidden, n),
        &mut [&mut qg, &mut k, &mut v],
    )?;
    if !projected {
        return Ok(false);
    }
    crate::gpu::dev_read(inject.0, inject.1)?;
    let base = state.k_cache[slot].len() / kv_dim;
    let mut rows = Vec::with_capacity(n);
    for (t, ((qt, kt), vt)) in qg
        .chunks_exact_mut(cfg.q_rows())
        .zip(k.chunks_exact_mut(kv_dim))
        .zip(v.chunks_exact_mut(kv_dim))
        .enumerate()
    {
        let pos = (base + t) as u32;
        let table = cfg.rope_at(pos);
        add_bias(w, qt, kt, vt);
        rows.push(norm_rope(cfg, w, qt, kt, &table)?);
        push_lanes(&mut state.k_lanes[slot], kt, base + t, head);
    }
    state.k_cache[slot].extend_from_slice(&k);
    state.v_cache[slot].extend_from_slice(&v);
    let attn = lot_attend(cfg, state, slot, &rows, base, w.oss.as_deref());
    let mut out = vec![0f32; n * hidden];
    let weights = [(w.out.bytes(session), hidden)];
    let width = cfg.n_q * head;
    let projected = if heads == 0 {
        crate::gpu::try_gemm_host(&weights, width, &attn, &mut [&mut out])?
    } else {
        crate::gpu::dev_write(heads, &attn)?;
        crate::gpu::try_gemv_rows_dev(&weights, width, (heads, width, n), &mut [&mut out])?
    };
    if !projected {
        state.k_cache[slot].truncate(base * kv_dim);
        state.v_cache[slot].truncate(base * kv_dim);
        state.k_lanes[slot].truncate(base.div_ceil(DOT_LANES) * kv_dim * DOT_LANES);
        return Ok(false);
    }
    if let Some(oss) = &w.oss {
        for row in out.chunks_exact_mut(hidden) {
            row.iter_mut().zip(&oss.out_bias).for_each(|(x, b)| *x += b);
        }
    }
    crate::gpu::dev_write(ys, &out)?;
    Ok(true)
}

/// Lõi của mọi token, token `t` nhìn các vị trí `0..=base + t`. Trùng bit với `core_attend` từng token.
/// Token sau nhìn nhiều vị trí hơn, nên phần thứ `i` gồm các token `i`, `i + PARTS`, ... để các
/// luồng nhận việc đều nhau.
fn lot_attend(
    cfg: &ExpConfig,
    state: &ExpState,
    slot: usize,
    rows: &[(Vec<f32>, Vec<f32>)],
    base: usize,
    oss: Option<&AttnOss>,
) -> Vec<f32> {
    const PARTS: usize = 64;
    let width = cfg.n_q * cfg.head_dim;
    let all: Vec<usize> = (0..base + rows.len()).collect();
    let mut attn = vec![0f32; rows.len() * width];
    let ptr = super::super::ffn::OutPtr(attn.as_mut_ptr());
    llmk_cpu::parallel_for(PARTS, &|start, end| {
        for t in (start..end).flat_map(|part| (part..rows.len()).step_by(PARTS)) {
            // SAFETY: mỗi token thuộc đúng một phần và chỉ ghi hàng của nó.
            let out = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(t * width), width) };
            let (q, gate) = &rows[t];
            let n_pos = base + t + 1;
            let window = oss.and_then(|oss| oss.window).unwrap_or(n_pos);
            let seen = &all[n_pos.saturating_sub(window)..n_pos];
            attend_heads(
                cfg,
                state,
                slot,
                (q, gate),
                seen,
                n_pos,
                oss,
                0..cfg.n_q,
                out,
            );
        }
    });
    attn
}
