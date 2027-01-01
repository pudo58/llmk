//! Router CPU cho cả lô prefill (lịch `HostRows`, model khác 256/8): chiếu router mọi token
//! một lần trên card, chọn top-k trên CPU, xếp shared (nếu có) từng token, rồi giao danh sách cho đường
//! expert trượt (`chunk_cpu`) như router theo lô A2.

use super::*;

/// `bufs = (x, inj, ys)` trên card như A2: `x` `[n, hidden]` (mixed của HC theo lô), `inj`
/// `[n, hc]`; `ys` nhận shared đã nhân cổng của từng token, hoặc 0 khi model không có shared. `inject` (`[n, hc]`) cho combine.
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
    if w.shared.is_some() && shared_mats(session, cfg, w).is_none() {
        return Ok(None);
    }
    let too_big = || {
        ExpError::Layout(llmk_env::tr!("lô prefill quá lớn", "prefill batch is too large").into())
    };
    let mut logits = vec![0f32; n.checked_mul(experts).ok_or_else(too_big)?];
    let router = w.router_bytes(session);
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
    if w.shared.is_none() {
        crate::gpu::dev_zero(ys, n * hidden * 4)?;
    }
    let mut picked = vec![0u32; cfg.top_k];
    let mut toks = Vec::with_capacity(n);
    for (t, (row, xt)) in logits
        .chunks_exact_mut(experts)
        .zip(mixed.chunks_exact(hidden))
        .enumerate()
    {
        select_row(cfg.router, row, &mut picked)?;
        let xd = x + (t * hidden * 4) as u64;
        let yt = ys + (t * hidden * 4) as u64;
        let gone = || {
            ExpError::Layout(llmk_env::text!(
                "shared lớp {layer} rời card",
                "shared layer {layer} left the card"
            ))
        };
        if let Some(job) = shared_job(session, cfg, w, xt).ok_or_else(gone)? {
            let y = crate::gpu::moe_routed_begin(&[], &[], xt, xd, hidden, cfg.ffn, Some(job))?
                .ok_or_else(gone)?;
            // Scratch đầu ra bị token kế ghi đè: chép sang hàng của token này.
            crate::gpu::dev_copy(yt, y, hidden * 4)?;
        }
        toks.push(ChunkTok {
            y: yt,
            rb: pack_route(&picked, row),
            x: xt.to_vec(),
            xd,
        });
    }
    Ok(Some(toks))
}
