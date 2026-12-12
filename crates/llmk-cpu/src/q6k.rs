//! Khối Q6_K 256 phần tử / 210 byte, khớp `ggml-quants.c` (`block_q6_K`).
//!
//! Bố cục: `ql[128]` (4 bit thấp), `qh[64]` (2 bit cao), `scales[16]` (i8), `d` (f16).
//! File Q4_K_M dùng Q6_K cho `output.weight` và một phần `ffn_down` / `attn_v`.
//! Đường llama.cpp nhân với activation Q8_K (`ggml_vec_dot_q6_K_q8_K`, bản generic).

use super::convert::f16_to_f32;
use super::gemv::GemvError;
use super::pool::{self, RowPtr};
use super::quant::{Q8_K_BLOCK, quantize_row_q8_k};

pub const QK_K: usize = 256;
pub const Q6_K_BLOCK: usize = 210;

const QL: usize = 0;
const QH: usize = 128;
const SCALES: usize = 192;
const D: usize = 208;

/// Giá trị nguyên có dấu (-32..=31) của 256 phần tử, đúng thứ tự trong hàng.
fn unpack_q6k(block: &[u8]) -> [i8; QK_K] {
    let mut out = [0i8; QK_K];
    for half in 0..2 {
        let ql = &block[QL + half * 64..QL + half * 64 + 64];
        let qh = &block[QH + half * 32..QH + half * 32 + 32];
        let y = &mut out[half * 128..half * 128 + 128];
        for l in 0..32 {
            let h = qh[l];
            y[l] = ((ql[l] & 0xF) | ((h & 3) << 4)) as i8 - 32;
            y[l + 32] = ((ql[l + 32] & 0xF) | (((h >> 2) & 3) << 4)) as i8 - 32;
            y[l + 64] = ((ql[l] >> 4) | (((h >> 4) & 3) << 4)) as i8 - 32;
            y[l + 96] = ((ql[l + 32] >> 4) | (((h >> 6) & 3) << 4)) as i8 - 32;
        }
    }
    out
}

fn scales(block: &[u8]) -> [i8; QK_K / 16] {
    let mut sc = [0i8; QK_K / 16];
    for (slot, &b) in sc.iter_mut().zip(&block[SCALES..SCALES + 16]) {
        *slot = b as i8;
    }
    sc
}

fn d_of(block: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([block[D], block[D + 1]]))
}

/// Giải một khối ra 256 float: `d * scale[i/16] * q[i]`, cùng thứ tự nhân với ggml.
pub fn dequant_block_q6_k(block: &[u8], out: &mut [f32]) -> Result<(), GemvError> {
    if block.len() != Q6_K_BLOCK || out.len() != QK_K {
        return Err(GemvError::Shape);
    }
    let d = d_of(block);
    let sc = scales(block);
    let q = unpack_q6k(block);
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = d * f32::from(sc[i / 16]) * f32::from(q[i]);
    }
    Ok(())
}

fn check_shape(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &[f32],
) -> Result<usize, GemvError> {
    if !cols.is_multiple_of(QK_K) || x.len() != cols || y.len() != rows {
        return Err(GemvError::Shape);
    }
    let row_bytes = cols / QK_K * Q6_K_BLOCK;
    if weight.len() != rows * row_bytes {
        return Err(GemvError::Shape);
    }
    Ok(row_bytes)
}

fn dot_q6_k_f32_row(row: &[u8], x: &[f32]) -> f32 {
    let mut deq = [0f32; QK_K];
    let mut acc = 0f32;
    for (block, xb) in row
        .as_chunks::<Q6_K_BLOCK>()
        .0
        .iter()
        .zip(x.as_chunks::<QK_K>().0)
    {
        // Shape đã kiểm: khối đúng 210 byte, `deq` đúng 256.
        if dequant_block_q6_k(block, &mut deq).is_err() {
            return f32::NAN;
        }
        for (w, v) in deq.iter().zip(xb) {
            acc += w * v;
        }
    }
    acc
}

/// Tích một hàng Q6_K với activation Q8_K, theo `ggml_vec_dot_q6_K_q8_K` bản generic.
pub fn dot_q6_k_q8_k(weight_row: &[u8], act: &[u8]) -> Result<f32, GemvError> {
    if !weight_row.len().is_multiple_of(Q6_K_BLOCK)
        || !act.len().is_multiple_of(Q8_K_BLOCK)
        || weight_row.len() / Q6_K_BLOCK != act.len() / Q8_K_BLOCK
    {
        return Err(GemvError::Shape);
    }
    let mut sums = [0f32; 8];
    for (wb, ab) in weight_row
        .as_chunks::<Q6_K_BLOCK>()
        .0
        .iter()
        .zip(act.as_chunks::<Q8_K_BLOCK>().0)
    {
        let aux32 = q6k_block_ints(wb, ab);
        let yd = f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
        let d = d_of(wb) * yd;
        for (sum, &lane) in sums.iter_mut().zip(&aux32) {
            *sum += d * (lane as f32);
        }
    }
    let mut sumf = 0f32;
    for lane in sums {
        sumf += lane;
    }
    Ok(sumf)
}

/// Phần nguyên `aux32[8]` của một khối: phần tử `i` cộng vào làn `i % 8`.
pub fn q6k_block_ints(q6_block: &[u8], q8_block: &[u8]) -> [i32; 8] {
    let a = unpack_q6k(q6_block);
    let sc = scales(q6_block);
    let q8 = &q8_block[4..4 + QK_K];
    let mut aux32 = [0i32; 8];
    for (group, &scale) in sc.iter().enumerate() {
        let scale = i32::from(scale);
        for half in 0..2 {
            let base = group * 16 + half * 8;
            for l in 0..8 {
                // ggml giữ tích trong i16 trước khi nhân scale; |q8·a| ≤ 127·32 vừa i16.
                let prod = i16::from(q8[base + l] as i8) * i16::from(a[base + l]);
                aux32[l] += scale * i32::from(prod);
            }
        }
    }
    aux32
}

/// \(y = W x\) với `x` f32 (`ActMode::F32`).
pub fn gemv_q6_k(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    let row_bytes = check_shape(weight, rows, cols, x, y)?;
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            let acc = dot_q6_k_f32_row(&weight[row * row_bytes..(row + 1) * row_bytes], x);
            // SAFETY: `y` dài `rows`; mỗi hàng do đúng một luồng ghi; `map_rows` join trước khi trả.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

/// \(y = W x\) với `x` lượng tử Q8_K như llama.cpp (`ActMode::LlamaCompat`).
pub fn gemv_q6_k_llama(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    let row_bytes = check_shape(weight, rows, cols, x, y)?;
    let mut act = vec![0u8; cols / QK_K * Q8_K_BLOCK];
    quantize_row_q8_k(x, &mut act)?;
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            let w = &weight[row * row_bytes..(row + 1) * row_bytes];
            let acc = dot_q6_k_q8_k(w, &act).unwrap_or(f32::NAN);
            // SAFETY: như `gemv_q6_k`.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::f32_to_f16;

    fn unit_block() -> Vec<u8> {
        let mut b = vec![0u8; Q6_K_BLOCK];
        b[SCALES..SCALES + 16].fill(1);
        b[D..D + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        b
    }

    /// Giá trị kỳ vọng suy trực tiếp từ công thức trong `dequantize_row_q6_K`.
    #[test]
    fn dequant_places_bits_like_ggml() {
        let mut b = unit_block();
        b[QL] = 0x21; // phần tử 0: thấp 1; phần tử 64: thấp 2
        b[QL + 32] = 0x43; // phần tử 32: thấp 3; phần tử 96: thấp 4
        b[QH] = 0b11_10_01_00; // cao 0, 1, 2, 3 cho phần tử 0, 32, 64, 96
        b[QL + 64] = 0x05; // nửa sau: phần tử 128 thấp 5
        b[QH + 32] = 0x03; // phần tử 128 cao 3
        b[SCALES + 8] = 2; // phần tử 128..144 nhân 2
        let mut out = [0f32; QK_K];
        dequant_block_q6_k(&b, &mut out).unwrap();
        assert_eq!(out[0], -31.0);
        assert_eq!(out[32], 3.0 + 16.0 - 32.0);
        assert_eq!(out[64], 2.0 + 32.0 - 32.0);
        assert_eq!(out[96], 4.0 + 48.0 - 32.0);
        assert_eq!(out[128], 2.0 * (5.0 + 48.0 - 32.0));
        assert_eq!(out[1], -32.0);
        assert_eq!(out[129], -64.0);
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    fn random_block(state: &mut u64) -> Vec<u8> {
        let mut b = vec![0u8; Q6_K_BLOCK];
        for v in &mut b[..SCALES] {
            *v = lcg(state) as u8;
        }
        for v in &mut b[SCALES..D] {
            *v = ((lcg(state) % 81) as i32 - 40) as i8 as u8;
        }
        b[D..D + 2].copy_from_slice(&f32_to_f16(0.003).to_le_bytes());
        b
    }

    #[test]
    fn llama_dot_integers_match_dequant() {
        let mut state = 7u64;
        let block = random_block(&mut state);
        let x: Vec<f32> = (0..QK_K)
            .map(|_| (lcg(&mut state) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let mut act = vec![0u8; Q8_K_BLOCK];
        quantize_row_q8_k(&x, &mut act).unwrap();
        // Tổng các làn = Σ scale·q6·q8, tính độc lập bằng i64 từ bản giải lượng tử.
        let aux = q6k_block_ints(&block, &act);
        let lanes: i64 = aux.iter().map(|v| i64::from(*v)).sum();
        let mut deq = [0f32; QK_K];
        let mut unit = block.clone();
        unit[D..D + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        dequant_block_q6_k(&unit, &mut deq).unwrap();
        let direct: i64 = deq
            .iter()
            .zip(&act[4..4 + QK_K])
            .map(|(w, q)| (*w as i64) * i64::from(*q as i8))
            .sum();
        assert_eq!(lanes, direct);
    }

    #[test]
    fn llama_and_float_paths_agree() {
        let mut state = 11u64;
        let rows = 3;
        let cols = 2 * QK_K;
        let weight: Vec<u8> = (0..rows * cols / QK_K)
            .flat_map(|_| random_block(&mut state))
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|_| (lcg(&mut state) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let mut float = vec![0f32; rows];
        let mut llama = vec![0f32; rows];
        gemv_q6_k(&weight, rows, cols, &x, &mut float).unwrap();
        gemv_q6_k_llama(&weight, rows, cols, &x, &mut llama).unwrap();
        for row in 0..rows {
            let mut deq = vec![0f32; cols];
            for b in 0..cols / QK_K {
                let off = (row * cols / QK_K + b) * Q6_K_BLOCK;
                dequant_block_q6_k(
                    &weight[off..off + Q6_K_BLOCK],
                    &mut deq[b * QK_K..(b + 1) * QK_K],
                )
                .unwrap();
            }
            let scale: f32 = deq.iter().zip(&x).map(|(w, v)| (w * v).abs()).sum();
            assert!(
                (float[row] - llama[row]).abs() <= 0.02 * scale + 1e-3,
                "row {row}"
            );
        }
    }

    #[test]
    fn rejects_bad_shapes() {
        let b = unit_block();
        let mut y = [0f32];
        assert!(gemv_q6_k(&b, 1, 255, &[0f32; 255], &mut y).is_err());
        assert!(gemv_q6_k_llama(&b, 1, QK_K, &[0f32; QK_K], &mut [0f32; 2]).is_err());
    }
}
