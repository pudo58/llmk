//! MXFP4 (gpt-oss): khối 32 số 4 bit chung một số mũ, `[mũ; 1] [số; 16]`. Nhân với activation Q8_0 như llama.cpp.

use super::gemv::GemvError;
use super::pool::{self, RowPtr};
use super::quant::{Q8_0_BLOCK, QK8_0, quantize_row_q8_0};
use llmk_consts::cpu::mxfp4::{BLOCK, VALUES};

/// `2^(e - 128)`: thang của `VALUES`, là hai lần số FP4.
fn scale(e: u8) -> f32 {
    f32::from_bits(match e {
        0 => 0x0020_0000,
        1 => 0x0040_0000,
        _ => (u32::from(e) - 1) << 23,
    })
}

fn shape(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &[f32],
) -> Result<usize, GemvError> {
    let row = cols / QK8_0 * BLOCK;
    let right = cols.is_multiple_of(QK8_0) && x.len() == cols && y.len() == rows;
    if !right || row == 0 || rows.checked_mul(row) != Some(weight.len()) {
        return Err(GemvError::Shape);
    }
    Ok(row)
}

/// 16 số đầu của khối ở bốn bit thấp, 16 số sau ở bốn bit cao.
fn values(block: &[u8]) -> impl Iterator<Item = i8> + '_ {
    let low = block[1..].iter().map(|b| VALUES[usize::from(b & 15)]);
    low.chain(block[1..].iter().map(|b| VALUES[usize::from(b >> 4)]))
}

/// Nhân với activation f32, không lượng tử hoá.
pub(crate) fn gemv_f32(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    let row = shape(weight, rows, cols, x, y)?;
    let out = RowPtr::new(y.as_mut_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for r in start..end {
            let blocks = weight[r * row..(r + 1) * row].as_chunks::<BLOCK>().0;
            let sum: f32 = blocks
                .iter()
                .zip(x.as_chunks::<QK8_0>().0)
                .map(|(w, x)| {
                    let dot: f32 = values(w).zip(x).map(|(w, x)| f32::from(w) * x).sum();
                    dot * scale(w[0])
                })
                .sum();
            // SAFETY: mỗi hàng chỉ có một luồng ghi, pool join trước khi trả.
            unsafe { out.get().add(r).write(sum) };
        }
    });
    Ok(())
}

/// Activation Q8_0, thang tách riêng khỏi các số. Dùng chung cho nhiều ma trận và khúc hàng.
pub struct Q80Act {
    scales: Vec<f32>,
    values: Vec<[u8; QK8_0]>,
}

impl Q80Act {
    pub fn new(x: &[f32]) -> Result<Self, GemvError> {
        let mut act = vec![0; x.len() / QK8_0 * Q8_0_BLOCK];
        quantize_row_q8_0(x, &mut act)?;
        let blocks = act.as_chunks::<Q8_0_BLOCK>().0;
        let half =
            |b: &[u8; Q8_0_BLOCK]| super::convert::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let values = |b: &[u8; Q8_0_BLOCK]| std::array::from_fn(|i| b[2 + i]);
        Ok(Self {
            scales: blocks.iter().map(half).collect(),
            values: blocks.iter().map(values).collect(),
        })
    }
}

pub fn gemv_mxfp4(
    weight: &[u8],
    rows: usize,
    act: &Q80Act,
    y: &mut [f32],
) -> Result<(), GemvError> {
    let row = act.scales.len() * BLOCK;
    if y.len() != rows || row == 0 || rows.checked_mul(row) != Some(weight.len()) {
        return Err(GemvError::Shape);
    }
    let out = RowPtr::new(y.as_mut_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for r in start..end {
            let w = &weight[r * row..(r + 1) * row];
            // SAFETY: mỗi hàng chỉ có một luồng ghi, pool join trước khi trả.
            unsafe { out.get().add(r).write(dot(w, act)) };
        }
    });
    Ok(())
}

fn dot(weight: &[u8], act: &Q80Act) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if super::dispatch::use_avx() {
        // SAFETY: `use_avx` đã kiểm AVX2 và FMA.
        return unsafe { dot_avx(weight, act) };
    }
    dot_scalar(weight, act)
}

/// Khối chẵn và khối lẻ cộng vào hai dãy làn riêng, như bản AVX2.
fn dot_scalar(weight: &[u8], act: &Q80Act) -> f32 {
    let mut lanes = [[0f32; 8]; 2];
    let blocks = weight
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(&act.values)
        .zip(&act.scales);
    for (b, ((w, a), gain)) in blocks.enumerate() {
        let mut sums = [0i32; 8];
        for (i, (w, &a)) in values(w).zip(a).enumerate() {
            sums[i / 4] += i32::from(w) * i32::from(a as i8);
        }
        let gain = scale(w[0]) * gain;
        for (lane, sum) in lanes[b % 2].iter_mut().zip(sums) {
            *lane = gain.mul_add(sum as f32, *lane);
        }
    }
    let [even, odd] = lanes;
    even.iter().zip(odd).map(|(a, b)| a + b).sum()
}

/// SAFETY: caller đã kiểm AVX2 và FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx(weight: &[u8], act: &Q80Act) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: `VALUES` đúng 16 byte, loadu không đòi căn.
    let table = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(VALUES.as_ptr().cast())) };
    let nibble = _mm256_set1_epi8(15);
    let ones = _mm256_set1_epi16(1);
    let mut lanes = [_mm256_setzero_ps(); 2];
    let blocks = weight.as_chunks::<BLOCK>().0.iter();
    let blocks = blocks.zip(&act.values).zip(&act.scales);
    let mut turn = 0;
    for ((w, a), &gain) in blocks {
        // SAFETY: khối trọng số có 16 byte sau số mũ, activation đúng 32 byte.
        let (bits, a8) = unsafe {
            (
                _mm_loadu_si128(w.as_ptr().add(1).cast()),
                _mm256_loadu_si256(a.as_ptr().cast()),
            )
        };
        let high = _mm_srli_epi16(bits, 4);
        let ids = _mm256_and_si256(_mm256_set_m128i(high, bits), nibble);
        let w8 = _mm256_shuffle_epi8(table, ids);
        // |w| tối đa 12 nên tổng hai tích vừa 16 bit.
        let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w8), _mm256_sign_epi8(a8, w8));
        let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, ones));
        let gain = _mm256_set1_ps(scale(w[0]) * gain);
        lanes[turn] = _mm256_fmadd_ps(gain, sums, lanes[turn]);
        turn ^= 1;
    }
    let mut out = [0f32; 8];
    // SAFETY: `out` đủ 32 byte.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), _mm256_add_ps(lanes[0], lanes[1])) };
    out.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_are_powers_of_two() {
        for e in [0u8, 1, 2, 100, 128, 200, 254] {
            assert_eq!(scale(e), 2f32.powi(i32::from(e) - 128), "{e}");
        }
    }

    #[test]
    fn vector_and_scalar_dots_match_bit_for_bit() {
        let (rows, cols) = (5, 96);
        let row = cols / 32 * BLOCK;
        let mut w: Vec<u8> = (0..rows * row).map(|i| (i * 71 + i / 13) as u8).collect();
        for block in w.as_chunks_mut::<BLOCK>().0 {
            block[0] = 118 + block[1] % 9;
        }
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.7).sin() * 3.0).collect();
        let act = Q80Act::new(&x).unwrap();
        let mut got = vec![0f32; rows];
        gemv_mxfp4(&w, rows, &act, &mut got).unwrap();
        let mut exact = vec![0f32; rows];
        gemv_f32(&w, rows, cols, &x, &mut exact).unwrap();
        for (r, &got) in got.iter().enumerate() {
            let slow = dot_scalar(&w[r * row..(r + 1) * row], &act);
            assert_eq!(got.to_bits(), slow.to_bits(), "{r}");
            assert!(
                (got - exact[r]).abs() < 0.02 * exact[r].abs().max(1.0),
                "{r}"
            );
        }
        assert!(gemv_mxfp4(&w[1..], rows, &act, &mut got).is_err());
    }
}
