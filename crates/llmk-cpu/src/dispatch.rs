use super::gemv::{GemvError, gemv_bf16, gemv_f32, gemv_q8_0};
use super::q4k::gemv_q4_k;
use super::q5_0::gemv_q5_0;

/// Kiểu lượng tử GGUF mà `llmk-cpu` đã có GEMV scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemvDType {
    F32,
    BF16,
    Q8_0,
    Q5_0,
    Q4K,
}

/// `weight` là bytes của tensor `[rows, cols]` theo layout ggml.
pub fn gemv(
    ty: GemvDType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    match ty {
        GemvDType::F32 => gemv_f32(weight, rows, cols, x, y),
        GemvDType::BF16 => gemv_bf16(weight, rows, cols, x, y),
        GemvDType::Q8_0 => gemv_q8_0(weight, rows, cols, x, y),
        GemvDType::Q5_0 => gemv_q5_0(weight, rows, cols, x, y),
        GemvDType::Q4K => gemv_q4_k(weight, rows, cols, x, y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_matches_direct_f32() {
        let w = 2f32
            .to_le_bytes()
            .into_iter()
            .chain(3f32.to_le_bytes())
            .collect::<Vec<_>>();
        let mut y1 = [0f32];
        let mut y2 = [0f32];
        gemv_f32(&w, 1, 2, &[4.0, 5.0], &mut y1).unwrap();
        gemv(GemvDType::F32, &w, 1, 2, &[4.0, 5.0], &mut y2).unwrap();
        assert_eq!(y1, y2);
    }

    #[test]
    fn dispatch_rejects_bad_shapes_consistently() {
        let w = [0u8; 4];
        let mut y = [0f32];
        assert!(gemv(GemvDType::F32, &w, 1, 2, &[1.0], &mut y).is_err());
        assert!(gemv(GemvDType::Q4K, &w, 1, 256, &[0f32; 256], &mut y).is_err());
        assert!(gemv(GemvDType::Q8_0, &w, 1, 32, &[0f32; 32], &mut y).is_err());
    }
}