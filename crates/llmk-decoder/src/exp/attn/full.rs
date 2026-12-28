//! Attention prefill theo lô khi mọi lớp nhìn cả prefix và card có kernel cho độ rộng head (`FullShape`).

use super::*;

/// Attention của `n` token có `x` trên card, đầu ra vào `ys`. `inject` là (vùng trên card, đích) của
/// gain. `room`: số vị trí chuỗi sẽ có khi đọc xong prompt, để K/V chỉ cấp một lần. `None`: card không nhận, cache chưa đổi.
#[allow(clippy::too_many_arguments)]
pub(crate) fn full_batch(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    w: &AttnWeights,
    plan: &mut crate::gpu::DenseBatch,
    rope: &mut Option<(usize, Vec<f32>)>,
    (x, ys): (u64, u64),
    (n, room): (usize, usize),
    inject: (u64, &mut [f32]),
) -> Result<Option<KvLate>, ExpError> {
    let (Some(slot), Some(shape)) = (state.attn_slot[layer], w.plan.full_shape()) else {
        return Ok(None);
    };
    let base = state.k_cache[slot].len() / (cfg.n_kv * cfg.head_dim);
    // Cùng một lô thì mọi lớp dùng chung bảng RoPE.
    if rope.as_ref().is_some_and(|(pos, _)| *pos != base) {
        *rope = None;
    }
    let table = &rope
        .get_or_insert_with(|| (base, rope_rows(cfg, base, n)))
        .1;
    if cfg.residual == crate::exp::config::Residual::Single {
        // Một luồng residual: inject luôn bằng 0. Đọc về là bắt host đợi hết việc của lớp trước.
        inject.1.fill(0.0);
    } else {
        crate::gpu::dev_read(inject.0, inject.1)?;
    }
    let ran = crate::gpu::attention_full(
        plan,
        &crate::gpu::FullAttention {
            weights: [w.proj[0], w.proj[1], w.proj[2], w.out].map(|m| m.bytes(session)),
            norms: w.norms(session),
            slot,
            slots: state.k_cache.len(),
            room,
            x,
            out: ys,
            n,
            shape,
            table,
            eps: cfg.eps,
            keys: &state.k_cache[slot],
            values: &state.v_cache[slot],
        },
    )?;
    Ok(ran.then_some(KvLate {
        slot,
        base,
        n,
        lanes: false,
        kv_dim: cfg.n_kv * cfg.head_dim,
        room,
    }))
}
