#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

use super::gemv::{GemvError, gemv_bf16, gemv_f32, gemv_q8_0};
use super::q4k::gemv_q4_k;
use super::q5_0::gemv_q5_0;
use super::q6k::{gemv_q6_k, gemv_q6_k_llama};
use super::quant::{gemv_q4_k_llama, gemv_q8_0_llama};

/// Kiểu lượng tử GGUF mà `llmk-cpu` đã có GEMV scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemvDType {
    F32,
    BF16,
    Q8_0,
    Q5_0,
    Q4K,
    Q6K,
}

/// `F32` nhân thẳng với activation float. `LlamaCompat` lượng tử hoá activation như llama.cpp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActMode {
    F32,
    LlamaCompat,
}

#[cfg(target_arch = "x86_64")]
fn force_scalar() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("LLMK_FORCE_SCALAR").is_some_and(|v| v == "1"))
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn use_avx() -> bool {
    if force_scalar() {
        return false;
    }
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// `LLMK_ACT_F32=1`: bỏ lượng tử hoá activation. Chậm hơn, nhưng logit chỉ lệch ~1e-5
/// trước nhiễu cỡ ulp, nên dùng để so hai bản build (xem `ref/LLAMACPP_BASELINE.md`).
fn default_mode() -> ActMode {
    static MODE: std::sync::OnceLock<ActMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if std::env::var_os("LLMK_ACT_F32").is_some_and(|v| v == "1") {
            ActMode::F32
        } else {
            ActMode::LlamaCompat
        }
    })
}

/// `weight` là bytes của tensor `[rows, cols]` theo layout ggml.
/// Decode thật dùng `LlamaCompat`, trừ khi đặt `LLMK_ACT_F32=1`.
pub fn gemv(
    ty: GemvDType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    gemv_mode(ty, default_mode(), weight, rows, cols, x, y)
}

pub fn gemv_mode(
    ty: GemvDType,
    mode: ActMode,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    match (ty, mode) {
        (GemvDType::F32, _) => gemv_f32(weight, rows, cols, x, y),
        (GemvDType::BF16, _) => gemv_bf16(weight, rows, cols, x, y),
        // Q5_0 chưa có dot với activation Q8_0. BF16 giữ đường float.
        (GemvDType::Q5_0, _) => gemv_q5_0(weight, rows, cols, x, y),
        (GemvDType::Q8_0, ActMode::F32) => gemv_q8_f32(weight, rows, cols, x, y),
        (GemvDType::Q8_0, ActMode::LlamaCompat) => gemv_q8_llama(weight, rows, cols, x, y),
        (GemvDType::Q4K, ActMode::F32) => gemv_q4_f32(weight, rows, cols, x, y),
        (GemvDType::Q4K, ActMode::LlamaCompat) => gemv_q4_llama(weight, rows, cols, x, y),
        (GemvDType::Q6K, ActMode::F32) => gemv_q6_k(weight, rows, cols, x, y),
        (GemvDType::Q6K, ActMode::LlamaCompat) => gemv_q6_llama(weight, rows, cols, x, y),
    }
}

fn gemv_q8_f32(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    #[cfg(target_arch = "x86_64")]
    if use_avx() {
        // SAFETY: `use_avx` đã kiểm AVX2 và FMA.
        return unsafe { super::avx2::gemv_q8_0_f32(weight, rows, cols, x, y) };
    }
    gemv_q8_0(weight, rows, cols, x, y)
}

fn gemv_q8_llama(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    #[cfg(target_arch = "x86_64")]
    if use_avx() {
        // SAFETY: `use_avx` đã kiểm AVX2 và FMA.
        return unsafe { super::avx2::gemv_q8_0_llama(weight, rows, cols, x, y) };
    }
    gemv_q8_0_llama(weight, rows, cols, x, y)
}

fn gemv_q4_f32(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    #[cfg(target_arch = "x86_64")]
    if use_avx() {
        // SAFETY: `use_avx` đã kiểm AVX2 và FMA.
        return unsafe { super::avx2::gemv_q4_k_f32(weight, rows, cols, x, y) };
    }
    gemv_q4_k(weight, rows, cols, x, y)
}

fn gemv_q6_llama(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    #[cfg(target_arch = "x86_64")]
    if use_avx() {
        // SAFETY: `use_avx` đã kiểm AVX2 và FMA.
        return unsafe { super::avx2::gemv_q6_k_llama(weight, rows, cols, x, y) };
    }
    gemv_q6_k_llama(weight, rows, cols, x, y)
}

fn gemv_q4_llama(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    #[cfg(target_arch = "x86_64")]
    if use_avx() {
        // SAFETY: `use_avx` đã kiểm AVX2 và FMA.
        return unsafe { super::avx2::gemv_q4_k_llama(weight, rows, cols, x, y) };
    }
    gemv_q4_k_llama(weight, rows, cols, x, y)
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
