use llmk_core::Session;

use super::ExpError;
use super::math::sigmoid;
use super::weights::HcWeights;
use crate::norm::rms_norm;

pub struct Mix {
    pub mixed: Vec<f32>,
    pub inject: Vec<f32>,
}

/// `HC_MIX`: RMS từng luồng, chiếu xuống, silu, cổng sigmoid, trung bình 1/hc.
#[allow(clippy::too_many_arguments)]
pub fn mix(
    session: &Session,
    residual: &[f32],
    weights: &HcWeights,
    hc: usize,
    hidden: usize,
    rank: usize,
    with_inject: bool,
    eps: f32,
) -> Result<Mix, ExpError> {
    let width = hc * hidden;
    if residual.len() != width {
        return Err(ExpError::Layout(
            llmk_env::tr!("residual HC không khớp", "HC residual mismatch").into(),
        ));
    }
    let Some([down_w, up_w]) = weights.mix else {
        return plain(residual, weights, hc, hidden, with_inject, eps);
    };
    if crate::gpu::gpu_on() {
        let norm_raw = session.resident(weights.norm);
        let down = down_w.bytes(session);
        let up = up_w.bytes(session);
        let mut mixed = vec![0f32; hidden];
        let mut inject = vec![0f32; if with_inject { hc } else { 0 }];
        if crate::gpu::try_hc(&mut crate::gpu::HcJob {
            residual,
            norm_raw,
            down,
            up,
            hc,
            hidden,
            rank,
            with_inject,
            eps,
            mixed: &mut mixed,
            inject: &mut inject,
        })? {
            return Ok(Mix { mixed, inject });
        }
    }
    let norm = &weights.norm_f32;
    if norm.len() != width {
        return Err(ExpError::Layout(llmk_env::text!(
            "HC norm không dài {width}",
            "HC norm length is not {width}"
        )));
    }
    let mut xn = vec![0f32; width];
    for s in 0..hc {
        let src = &residual[s * hidden..(s + 1) * hidden];
        let w = &norm[s * hidden..(s + 1) * hidden];
        rms_norm(src, w, eps, &mut xn[s * hidden..(s + 1) * hidden])?;
    }
    let down_rows = if with_inject { rank + hc } else { rank };
    let mut y = vec![0f32; down_rows];
    down_w.gemv(session, &xn, &mut y)?;
    let scale = 1.0 / hc as f32;
    for v in &mut y {
        *v *= scale;
    }
    let inject = if with_inject {
        y[rank..].to_vec()
    } else {
        Vec::new()
    };
    llmk_cpu::silu_inplace(&mut y[..rank]);
    let mut gate = vec![0f32; width];
    up_w.gemv(session, &y[..rank], &mut gate)?;
    llmk_cpu::sigmoid_inplace(&mut gate);
    let mut mixed = vec![0f32; hidden];
    for s in 0..hc {
        let x = &xn[s * hidden..(s + 1) * hidden];
        let g = &gate[s * hidden..(s + 1) * hidden];
        for ((m, x), g) in mixed.iter_mut().zip(x).zip(g) {
            *m += x * g;
        }
    }
    for v in &mut mixed {
        *v *= scale;
    }
    Ok(Mix { mixed, inject })
}

/// HC không trộn (một luồng): `mixed = RMSNorm(residual) · norm`, inject 0 (gain 1).
fn plain(
    residual: &[f32],
    weights: &HcWeights,
    hc: usize,
    hidden: usize,
    with_inject: bool,
    eps: f32,
) -> Result<Mix, ExpError> {
    if hc != 1 || weights.norm_f32.len() != hidden {
        return Err(ExpError::Layout(
            llmk_env::tr!(
                "HC không trộn cần một luồng",
                "HC without mixing needs one stream"
            )
            .into(),
        ));
    }
    let mut mixed = vec![0f32; hidden];
    rms_norm(residual, &weights.norm_f32, eps, &mut mixed)?;
    Ok(Mix {
        mixed,
        inject: vec![0.0; if with_inject { hc } else { 0 }],
    })
}

/// `R[s] += b * 2·sigmoid(inj[s])`.
pub fn combine(residual: &mut [f32], block: &[f32], inject: &[f32], hc: usize, hidden: usize) {
    for s in 0..hc {
        let gain = 2.0 * sigmoid(inject[s]);
        let row = &mut residual[s * hidden..(s + 1) * hidden];
        for (slot, value) in row.iter_mut().zip(block) {
            *slot += value * gain;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_inject_gain_is_exactly_one() {
        assert_eq!(2.0 * sigmoid(0.0), 1.0);
    }

    #[test]
    fn zero_inject_adds_the_block() {
        let mut residual = vec![1.0, 0.0];
        combine(&mut residual, &[3.0], &[0.0], 1, 1);
        assert!((residual[0] - 4.0).abs() < 1e-6);
        assert_eq!(residual[1], 0.0);
    }
}
