//! Gated DeltaNet thu nhỏ với trạng thái recurrent theo `ctx` (mốc 6b).

use crate::norm::{NormError, rms_norm};

#[derive(Debug)]
pub enum DeltaNetError {
    Shape,
    Norm(NormError),
}

impl std::fmt::Display for DeltaNetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape => f.write_str(llmk_env::tr!(
                "deltanet: kích thước không khớp",
                "deltanet: size mismatch"
            )),
            Self::Norm(err) => write!(f, "deltanet: {err}"),
        }
    }
}

impl std::error::Error for DeltaNetError {}

/// Trạng thái recurrent một lớp DeltaNet.
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaNetState {
    pub s: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(hidden: usize) -> Self {
        Self {
            s: vec![0.0; hidden],
        }
    }
}

/// Ma trận vuông `hidden × hidden` row-major.
pub struct DeltaNetParams<'a> {
    pub w_z: &'a [f32],
    pub w_s: &'a [f32],
    pub w_u: &'a [f32],
    pub w_o: &'a [f32],
    pub norm_weight: &'a [f32],
    pub hidden: usize,
}

fn matvec(square: &[f32], hidden: usize, x: &[f32], y: &mut [f32]) {
    for row in 0..hidden {
        let mut acc = 0f32;
        for col in 0..hidden {
            acc += square[row * hidden + col] * x[col];
        }
        y[row] = acc;
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// Một bước: RMSNorm → cổng → cập nhật state → đầu ra + residual.
pub fn deltanet_step(
    params: &DeltaNetParams<'_>,
    state: &mut DeltaNetState,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), DeltaNetError> {
    let h = params.hidden;
    if x.len() != h || state.s.len() != h || out.len() != h {
        return Err(DeltaNetError::Shape);
    }
    let need = h * h;
    if params.w_z.len() != need
        || params.w_s.len() != need
        || params.w_u.len() != need
        || params.w_o.len() != need
        || params.norm_weight.len() != h
    {
        return Err(DeltaNetError::Shape);
    }

    let mut normed = vec![0f32; h];
    rms_norm(x, params.norm_weight, 1e-6, &mut normed).map_err(DeltaNetError::Norm)?;

    let mut z_pre = vec![0f32; h];
    let mut s_pre = vec![0f32; h];
    let mut u_pre = vec![0f32; h];
    matvec(params.w_z, h, &normed, &mut z_pre);
    matvec(params.w_s, h, &normed, &mut s_pre);
    matvec(params.w_u, h, &state.s, &mut u_pre);
    for i in 0..h {
        let z = sigmoid(z_pre[i] + u_pre[i]);
        let candidate = (s_pre[i] + u_pre[i]).tanh();
        state.s[i] = z * candidate + (1.0 - z) * state.s[i];
    }

    let mut y = vec![0f32; h];
    matvec(params.w_o, h, &state.s, &mut y);
    for i in 0..h {
        out[i] = x[i] + y[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_updates_deterministically() {
        let h = 2;
        let eye = [1.0, 0.0, 0.0, 1.0];
        let zero = [0.0; 4];
        let params = DeltaNetParams {
            w_z: &zero,
            w_s: &eye,
            w_u: &zero,
            w_o: &eye,
            norm_weight: &[1.0, 1.0],
            hidden: h,
        };
        let mut state = DeltaNetState::new(h);
        let x = [1.0, 0.0];
        let mut out = [0.0; 2];
        deltanet_step(&params, &mut state, &x, &mut out).unwrap();
        assert_ne!(state.s, vec![0.0, 0.0]);
        assert!(out[0].abs() > 0.5);
    }
}
