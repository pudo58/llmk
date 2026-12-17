//! Router CPU cho cả lô prefill (lịch `HostRows`, model khác 256/8): chiếu router mọi token
//! một lần trên card, chọn top-k trên CPU, xếp shared từng token, rồi giao danh sách cho đường
//! expert trượt (`chunk_cpu`) như router theo lô A2.

use super::*;

/// `bufs = (x, inj, ys)` trên card như A2: `x` `[n, hidden]` (mixed của HC theo lô), `inj`
/// `[n, hc]`; `ys` nhận shared đã nhân cổng của từng token. `inject` (`[n, hc]`) cho combine.
/// `None` khi card không nhận phép chiếu hay shared, trước khi đổi residual; caller về
/// đường từng token. Mọi expert routed báo trượt.
pub(crate) fn chunk_route_host(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    (x, inj, ys): (u64, u64, u64),
    n: usize,
    inject: &mut [f32],
) -> Result<Option<Vec<ChunkTok>>, ExpError> {
    let hidden = cfg.hidden;
    let experts = cfg.experts;
    let mut since = std::time::Instant::now();
    let shared = {
        let [gate, up, down] = w.shared.map(|m| m.bytes(session));
        crate::gpu::lookup_shared(gate, up, down, cfg.ffn, hidden)
    };
    let Some(shared) = shared else {
        return Ok(None);
    };
    let too_big = || ExpError::Layout("lô prefill quá lớn".into());
    let mut logits = vec![0f32; n.checked_mul(experts).ok_or_else(too_big)?];
    let router = w.router.bytes(session);
    if !crate::gpu::try_gemv_rows_dev(
        &[(router, experts)],
        hidden,
        (x, hidden, n),
        &mut [&mut logits],
    )? {
        return Ok(None);
    }
    let mut mixed = vec![0f32; n.checked_mul(hidden).ok_or_else(too_big)?];
    crate::gpu::dev_read(x, &mut mixed)?;
    crate::gpu::dev_read(inj, inject)?;
    moe_tick(0, &mut since);
    let mut picked = vec![0u32; cfg.top_k];
    let mut toks = Vec::with_capacity(n);
    for (t, (row, xt)) in logits
        .chunks_exact_mut(experts)
        .zip(mixed.chunks_exact(hidden))
        .enumerate()
    {
        select_row(cfg.router, row, &mut picked)?;
        let gain = step_dev::gate_dot(&w.shared_gate, xt);
        let xd = x + (t * hidden * 4) as u64;
        let y =
            crate::gpu::moe_routed_begin(&[], &[], xt, xd, hidden, cfg.ffn, Some((shared, gain)))?
                .ok_or_else(|| ExpError::Layout(format!("shared lớp {layer} rời card")))?;
        // Scratch đầu ra bị token kế ghi đè: chép sang hàng của token này.
        let yt = ys + (t * hidden * 4) as u64;
        crate::gpu::dev_copy(yt, y, hidden * 4)?;
        toks.push(ChunkTok {
            y: yt,
            rb: pack_route(&picked, row),
            x: xt.to_vec(),
            xd,
        });
    }
    Ok(Some(toks))
}
