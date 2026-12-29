//! FFN thường (`qwen3`, `llama`) trên card: ba ma trận nằm ở `FfnWeights::shared`, không cổng.

use super::super::tensor::Matrix;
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

/// Một token trên CPU, cộng vào `out`. `false`: kiểu số không đi đường Q8_K, chưa tính gì.
///
/// Như `swiglu_parts`, nhưng đầu vào chỉ lượng tử một lần cho gate và up, và silu chạy vector song song.
pub(super) fn dense_host(
    session: &Session,
    cfg: &ExpConfig,
    mats: &[Matrix; 3],
    x: &[f32],
    out: &mut [f32],
) -> Result<bool, ExpError> {
    const PART: usize = 512;
    let [gate, up, down] = mats;
    if !mats.iter().all(|m| llmk_cpu::uses_q8k(m.ty)) || !cfg.ffn.is_multiple_of(256) {
        return Ok(false);
    }
    let act = llmk_cpu::Q8kAct::new_parallel(x)?;
    let run = |m: &Matrix, cols: usize, act: &llmk_cpu::Q8kAct, y: &mut [f32]| {
        llmk_cpu::gemv_q8k(m.ty, m.bytes(session), y.len(), cols, act, y)
    };
    let (mut g, mut u) = (vec![0f32; cfg.ffn], vec![0f32; cfg.ffn]);
    run(gate, cfg.hidden, &act, &mut g)?;
    run(up, cfg.hidden, &act, &mut u)?;
    let all = OutPtr(g.as_mut_ptr());
    llmk_cpu::parallel_for(cfg.ffn.div_ceil(PART), &|start, end| {
        let (from, to) = (start * PART, (end * PART).min(cfg.ffn));
        // SAFETY: các khoảng không chồng nhau, `g` sống tới khi pool join.
        let g = unsafe { std::slice::from_raw_parts_mut(all.get().add(from), to - from) };
        llmk_cpu::silu_inplace(g);
        for (g, u) in g.iter_mut().zip(&u[from..to]) {
            *g *= u;
        }
    });
    let mut y = vec![0f32; cfg.hidden];
    run(down, cfg.ffn, &llmk_cpu::Q8kAct::new_parallel(&g)?, &mut y)?;
    for (slot, value) in out.iter_mut().zip(y) {
        *slot += value;
    }
    Ok(true)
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
