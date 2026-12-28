//! FFN thường (`qwen3`, `llama`) trên card: ba ma trận nằm ở `FfnWeights::shared`, không cổng.

use super::*;

/// Một token: xếp FFN, không đợi. Trả con trỏ đầu ra. `None` khi model có router hoặc trọng số không ở card.
pub(crate) fn dense_step(
    session: &Session,
    cfg: &ExpConfig,
    w: &FfnWeights,
    x_dev: u64,
) -> Result<Option<u64>, ExpError> {
    if w.router.is_some() {
        return Ok(None);
    }
    let Some(mats) = shared_mats(session, cfg, w) else {
        return Ok(None);
    };
    let job = Some((mats, 1.0));
    Ok(crate::gpu::moe_routed_begin(
        &[],
        &[],
        &[],
        x_dev,
        cfg.hidden,
        cfg.ffn,
        job,
    )?)
}

/// Cả lô: `x` và `ys` là `[n, hidden]` trên card. `false`: card không nhận, chưa xếp gì.
pub(crate) fn dense_lot(
    session: &Session,
    cfg: &ExpConfig,
    w: &FfnWeights,
    (x, ys): (u64, u64),
    n: usize,
) -> Result<bool, ExpError> {
    match shared_mats(session, cfg, w) {
        Some(mats) if n >= 16 => Ok(crate::gpu::ffn_lot(mats, x, ys, n)?),
        _ => Ok(false),
    }
}
