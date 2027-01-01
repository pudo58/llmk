#[cfg(target_arch = "x86_64")]
use std::sync::OnceLock;

use super::gemv::{GemvError, gemv_bf16, gemv_f32, gemv_q8_0};
use super::pool::{self, RowPtr};
use super::q4k::gemv_q4_k;
use super::q5_0::gemv_q5_0;
use super::q6k::{Q6_K_BLOCK, dot_q6_k_q8_k, gemv_q6_k};
use super::quant::{
    Q4_K_BLOCK, Q8_K_BLOCK, QK_K, dot_q4_k_q8_k, gemv_q8_0_llama, quantize_row_q8_k,
};

/// Kiểu lượng tử GGUF mà `llmk-cpu` đã có GEMV scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemvDType {
    F32,
    BF16,
    Q8_0,
    Q5_0,
    Q4K,
    Q6K,
    Mxfp4,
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
    *FLAG.get_or_init(|| llmk_env::FORCE_SCALAR.on())
}

#[cfg(target_arch = "x86_64")]
pub(crate) fn use_avx() -> bool {
    if force_scalar() {
        return false;
    }
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
}

/// `LLMK_ACT_F32=1`: bỏ lượng tử hoá activation. Chậm hơn, nhưng logit chỉ lệch ~1e-5
/// trước nhiễu cỡ ulp, nên dùng để so hai bản build (xem `ref/LLAMACPP_BASELINE.md`).
fn default_mode() -> ActMode {
    static MODE: std::sync::OnceLock<ActMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        if llmk_env::ACT_F32.on() {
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
        (GemvDType::Mxfp4, ActMode::F32) => super::mxfp4::gemv_f32(weight, rows, cols, x, y),
        (GemvDType::Mxfp4, ActMode::LlamaCompat) if cols == x.len() => {
            super::mxfp4::gemv_mxfp4(weight, rows, &super::mxfp4::Q80Act::new(x)?, y)
        }
        (GemvDType::Mxfp4, _) => Err(GemvError::Shape),
        (GemvDType::Q4K, ActMode::F32) => gemv_q4_f32(weight, rows, cols, x, y),
        (GemvDType::Q6K, ActMode::F32) => gemv_q6_k(weight, rows, cols, x, y),
        (GemvDType::Q4K | GemvDType::Q6K, ActMode::LlamaCompat) => {
            gemv_q8k(ty, weight, rows, cols, &Q8kAct::new(x)?, y)
        }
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

/// Đường mặc định của `gemv` có dùng activation Q8_K cho kiểu này hay không.
pub fn uses_q8k(ty: GemvDType) -> bool {
    matches!(ty, GemvDType::Q4K | GemvDType::Q6K) && default_mode() == ActMode::LlamaCompat
}

/// Như `uses_q8k`, cho activation Q8_0 của MXFP4.
pub fn uses_q80(ty: GemvDType) -> bool {
    ty == GemvDType::Mxfp4 && default_mode() == ActMode::LlamaCompat
}

/// Một hàng activation Q8_K có thể chia sẻ chỉ đọc giữa các ma trận và khúc hàng.
#[derive(PartialEq, Eq)]
pub struct Q8kAct(Vec<u8>);

impl Q8kAct {
    pub fn new(x: &[f32]) -> Result<Self, GemvError> {
        let mut bytes = vec![0; x.len() / QK_K * Q8_K_BLOCK];
        quantize_row_q8_k(x, &mut bytes)?;
        Ok(Self(bytes))
    }

    /// `x` thành hai phần có tổng gần bằng `x`: phần thô như `new`, và phần dư cũng lượng tử 8 bit. Nhân với cả hai
    /// rồi cộng thì sai số còn cỡ 1/250 so với chỉ dùng phần thô.
    pub fn split(x: &[f32]) -> Result<[Self; 2], GemvError> {
        let coarse = Self::new(x)?;
        let mut rest = x.to_vec();
        for (block, xs) in coarse
            .0
            .as_chunks::<Q8_K_BLOCK>()
            .0
            .iter()
            .zip(rest.as_chunks_mut::<QK_K>().0)
        {
            let scale = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
            for (x, &q) in xs.iter_mut().zip(&block[4..4 + QK_K]) {
                *x -= scale * f32::from(q as i8);
            }
        }
        Ok([coarse, Self::new(&rest)?])
    }

    /// Như `new`, chia các khối cho pool đang cài. Mỗi khối lượng tử độc lập nên trùng bit.
    pub fn new_parallel(x: &[f32]) -> Result<Self, GemvError> {
        const STEP: usize = 4;
        if !x.len().is_multiple_of(QK_K) {
            return Err(GemvError::Shape);
        }
        let blocks = x.len() / QK_K;
        let mut bytes = vec![0; blocks * Q8_K_BLOCK];
        let out = super::pool::BytePtr::new(bytes.as_mut_ptr());
        let bad = std::sync::atomic::AtomicBool::new(false);
        pool::parallel_for(blocks.div_ceil(STEP), &|start, end| {
            let (from, to) = (start * STEP, (end * STEP).min(blocks));
            // SAFETY: các khoảng khối không chồng nhau, `bytes` sống tới khi pool join.
            let dst = unsafe {
                let at = out.get().add(from * Q8_K_BLOCK);
                std::slice::from_raw_parts_mut(at, (to - from) * Q8_K_BLOCK)
            };
            if quantize_row_q8_k(&x[from * QK_K..to * QK_K], dst).is_err() {
                bad.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
        if bad.into_inner() {
            return Err(GemvError::Shape);
        }
        Ok(Self(bytes))
    }

    fn map_rows(
        &self,
        weight: &[u8],
        block_bytes: usize,
        y: &mut [f32],
        dot: impl Fn(&[u8], &[u8]) -> f32 + Sync,
    ) -> Result<(), GemvError> {
        let row_bytes = self.0.len() / Q8_K_BLOCK * block_bytes;
        if y.len().checked_mul(row_bytes) != Some(weight.len()) {
            return Err(GemvError::Shape);
        }
        let y_ptr = RowPtr::new(y.as_mut_ptr());
        pool::map_rows_bytes(y.len(), weight.len(), &|start, end| {
            for row in start..end {
                let w = &weight[row * row_bytes..(row + 1) * row_bytes];
                let acc = dot(w, &self.0);
                // SAFETY: mỗi hàng chỉ có một luồng ghi, pool join trước khi trả.
                unsafe { y_ptr.get().add(row).write(acc) };
            }
        });
        Ok(())
    }

    pub(crate) fn q6_scalar(&self, weight: &[u8], y: &mut [f32]) -> Result<(), GemvError> {
        self.map_rows(weight, Q6_K_BLOCK, y, |w, a| {
            dot_q6_k_q8_k(w, a).unwrap_or(f32::NAN)
        })
    }
}

/// GEMV `LlamaCompat` với activation đã lượng tử. Chỉ nhận Q4_K và Q6_K.
/// Dùng `uses_q8k` để chọn đường này theo chế độ mặc định của `gemv`.
pub fn gemv_q8k(
    ty: GemvDType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    act: &Q8kAct,
    y: &mut [f32],
) -> Result<(), GemvError> {
    if cols != act.0.len() / Q8_K_BLOCK * QK_K || rows != y.len() {
        return Err(GemvError::Shape);
    }
    match ty {
        #[cfg(target_arch = "x86_64")]
        GemvDType::Q4K if use_avx() => act.map_rows(weight, Q4_K_BLOCK, y, |w, a| {
            // SAFETY: `use_avx` đã kiểm AVX2, FMA và F16C, hai hàng có cùng số khối.
            unsafe { super::avx2::dot_q4_k_row(w, a) }
        }),
        #[cfg(target_arch = "x86_64")]
        GemvDType::Q6K if use_avx() => act.map_rows(weight, Q6_K_BLOCK, y, |w, a| {
            // SAFETY: `use_avx` đã kiểm AVX2, FMA và F16C, hai hàng có cùng số khối.
            unsafe { super::avx2::dot_q6_k_row(w, a) }
        }),
        GemvDType::Q4K => act.map_rows(weight, Q4_K_BLOCK, y, |w, a| {
            dot_q4_k_q8_k(w, a).unwrap_or(0.0)
        }),
        GemvDType::Q6K => act.q6_scalar(weight, y),
        _ => Err(GemvError::Shape),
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

    /// Hai phần 8 bit cộng lại sát FP32 hơn hẳn một phần.
    #[test]
    fn split_activations_come_close_to_the_exact_product() {
        const ROWS: usize = 8;
        let noise = |i: usize| (i * 7919 % 2003) as f32 / 1001.5 - 1.0;
        let x: Vec<f32> = (0..2 * QK_K).map(|i| noise(i).powi(5) * 9.0).collect();
        let mut w = vec![0u8; ROWS * 2 * llmk_consts::cpu::q4k::BLOCK_BYTES];
        for (i, block) in w.chunks_mut(llmk_consts::cpu::q4k::BLOCK_BYTES).enumerate() {
            let values = std::array::from_fn(|j| noise(i * 311 + j * 13));
            super::super::q4k::pack_block_q4_k(&values, block.try_into().unwrap()).unwrap();
        }
        let run = |act: &Q8kAct| {
            let mut y = [0f32; ROWS];
            gemv_q8k(GemvDType::Q4K, &w, ROWS, x.len(), act, &mut y).unwrap();
            y
        };
        let mut exact = [0f32; ROWS];
        gemv_mode(
            GemvDType::Q4K,
            ActMode::F32,
            &w,
            ROWS,
            x.len(),
            &x,
            &mut exact,
        )
        .unwrap();
        let off = |y: [f32; ROWS]| -> f32 {
            let each = y.iter().zip(&exact).map(|(a, b)| (a - b).abs());
            each.fold(0.0, f32::max)
        };
        let [coarse, rest] = Q8kAct::split(&x).unwrap();
        let (one, more) = (run(&coarse), run(&rest));
        let both = std::array::from_fn(|i| one[i] + more[i]);
        assert!(off(both) * 50.0 < off(one), "{} {}", off(both), off(one));
    }

    #[test]
    fn dispatch_rejects_bad_shapes_consistently() {
        let w = [0u8; 4];
        let mut y = [0f32];
        assert!(gemv(GemvDType::F32, &w, 1, 2, &[1.0], &mut y).is_err());
        assert!(gemv(GemvDType::Q4K, &w, 1, 256, &[0f32; 256], &mut y).is_err());
        assert!(gemv(GemvDType::Q8_0, &w, 1, 32, &[0f32; 32], &mut y).is_err());
    }

    #[test]
    fn q8k_matches_gemv_bitwise_whole_and_chunked() {
        let rows = 17;
        let cols = 3 * QK_K;
        let x: Vec<_> = (0..cols).map(|i| (i % 37) as f32 * 0.13 - 2.1).collect();
        let act = Q8kAct::new(&x).unwrap();
        for (ty, block) in [(GemvDType::Q4K, Q4_K_BLOCK), (GemvDType::Q6K, Q6_K_BLOCK)] {
            let stride = cols / QK_K * block;
            let mut w: Vec<u8> = (0..rows * stride)
                .map(|i| (i * 47 + i / 29) as u8)
                .collect();
            for b in w.chunks_exact_mut(block) {
                if ty == GemvDType::Q4K {
                    b[..4].copy_from_slice(&[0x12, 0x24, 0x34, 0x20]);
                } else {
                    b[block - 2..].copy_from_slice(&[0x42, 0x1a]);
                }
            }
            let mut expected = vec![0.; rows];
            if default_mode() == ActMode::LlamaCompat {
                gemv(ty, &w, rows, cols, &x, &mut expected).unwrap();
            } else {
                gemv_mode(ty, ActMode::LlamaCompat, &w, rows, cols, &x, &mut expected).unwrap();
            }
            assert!(expected.iter().all(|v| v.is_finite()));
            assert!(expected.windows(2).any(|v| v[0] != v[1]));
            for step in [rows, 5, 1] {
                let mut got = vec![f32::NAN; rows];
                for (part, dst) in w.chunks(step * stride).zip(got.chunks_mut(step)) {
                    gemv_q8k(ty, part, dst.len(), cols, &act, dst).unwrap();
                }
                for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} step={step} row={i}");
                }
            }
        }
    }

    #[test]
    fn q8k_rejects_invalid_shapes_and_other_types() {
        use GemvDType::*;
        assert!(Q8kAct::new(&[0.; QK_K - 1]).is_err());
        let act = Q8kAct::new(&[0.; QK_K]).unwrap();
        let w = [0; Q4_K_BLOCK];
        let mut y = [0.];
        for ty in [F32, BF16, Q5_0, Q8_0] {
            assert!(!uses_q8k(ty));
            assert!(gemv_q8k(ty, &w, 1, QK_K, &act, &mut y).is_err());
        }
        for ty in [Q4K, Q6K] {
            assert_eq!(uses_q8k(ty), default_mode() == ActMode::LlamaCompat);
        }
        assert!(gemv_q8k(Q4K, &w, 1, QK_K + 1, &act, &mut y).is_err());
        assert!(gemv_q8k(Q4K, &w, 2, QK_K, &act, &mut y).is_err());
        assert!(gemv_q8k(Q4K, &w[1..], 1, QK_K, &act, &mut y).is_err());
    }
}
