//! RMSNorm scalar FP32.

#[derive(Debug)]
pub enum NormError {
    Shape,
}

impl std::fmt::Display for NormError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape => f.write_str(llmk_env::tr!(
                "rms_norm: hidden không khớp",
                "rms_norm: hidden size mismatch"
            )),
        }
    }
}

impl std::error::Error for NormError {}

pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<(), NormError> {
    if x.len() != out.len() || x.len() != weight.len() {
        return Err(NormError::Shape);
    }
    let mut sum_sq = 0f32;
    for v in x {
        sum_sq += v * v;
    }
    let scale = 1.0 / (sum_sq / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * scale * weight[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_weights_scale_to_rms_one() {
        let x = [3.0, 4.0];
        let w = [1.0, 1.0];
        let mut out = [0.0; 2];
        rms_norm(&x, &w, 1e-6, &mut out).unwrap();
        let rms: f32 = (out[0] * out[0] + out[1] * out[1]) / 2.0;
        assert!((rms - 1.0).abs() < 1e-4);
    }
}
