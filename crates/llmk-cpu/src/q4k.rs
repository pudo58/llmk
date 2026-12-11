//! Khối Q4_K 256 phần tử / 144 byte, khớp `ggml-quants.c`.

use super::convert::f16_to_f32;
use super::gemv::GemvError;
use super::pool::{self, F32Ptr, RowPtr, SrcPtr};

const QK_K: usize = 256;
const BLOCK_BYTES: usize = 144;

fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

fn dot_q4k_block(block: &[u8], x: &[f32]) -> Result<f32, GemvError> {
    if block.len() != BLOCK_BYTES || x.len() != QK_K {
        return Err(GemvError::Shape);
    }
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let min = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&block[4..16]);
    let q = &block[16..144];
    let mut acc = 0f32;
    let mut q_off = 0usize;
    let mut is = 0usize;
    for chunk in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, &scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
        let d1 = d * f32::from(sc1);
        let m1f = min * f32::from(m1);
        let d2 = d * f32::from(sc2);
        let m2f = min * f32::from(m2);
        let x_base = chunk * 64;
        for l in 0..32 {
            let w0 = d1 * f32::from(q[q_off + l] & 0xF) - m1f;
            let w1 = d2 * f32::from(q[q_off + l] >> 4) - m2f;
            acc += w0 * x[x_base + l];
            acc += w1 * x[x_base + 32 + l];
        }
        q_off += 32;
        is += 2;
    }
    Ok(acc)
}

/// \(y = W x\). `cols` phải chia hết cho 256.
pub fn gemv_q4_k(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if !cols.is_multiple_of(QK_K) || x.len() != cols || y.len() != rows {
        return Err(GemvError::Shape);
    }
    let blocks = cols / QK_K;
    let row_bytes = blocks * BLOCK_BYTES;
    if weight.len() != rows * row_bytes {
        return Err(GemvError::Shape);
    }
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let weight_ptr = SrcPtr::new(weight.as_ptr());
    let x_ptr = F32Ptr::new(x.as_ptr());
    pool::map_rows(rows, &|start, end| {
        for row in start..end {
            let mut acc = 0f32;
            for block in 0..blocks {
                // SAFETY: shape đã kiểm; mỗi luồng đọc một hàng.
                let block_bytes = unsafe {
                    std::slice::from_raw_parts(
                        weight_ptr.get().add(row * row_bytes + block * BLOCK_BYTES),
                        BLOCK_BYTES,
                    )
                };
                let x_block = unsafe { std::slice::from_raw_parts(x_ptr.get().add(block * QK_K), QK_K) };
                acc += dot_q4k_block(block_bytes, x_block).unwrap_or(0.0);
            }
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

/// Giải một khối ra 256 float — dùng test và đối chiếu fixture.
pub fn dequant_block_q4_k(block: &[u8], out: &mut [f32]) -> Result<(), GemvError> {
    if block.len() != BLOCK_BYTES || out.len() != QK_K {
        return Err(GemvError::Shape);
    }
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let min = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&block[4..16]);
    let q = &block[16..144];
    let mut y = 0usize;
    let mut q_off = 0usize;
    let mut is = 0usize;
    for _ in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, &scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, &scales);
        let d1 = d * f32::from(sc1);
        let m1f = min * f32::from(m1);
        let d2 = d * f32::from(sc2);
        let m2f = min * f32::from(m2);
        for l in 0..32 {
            out[y] = d1 * f32::from(q[q_off + l] & 0xF) - m1f;
            y += 1;
        }
        for l in 0..32 {
            out[y] = d2 * f32::from(q[q_off + l] >> 4) - m2f;
            y += 1;
        }
        q_off += 32;
        is += 2;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemv_f32;

    fn block_all_ones() -> Vec<u8> {
        let mut b = vec![0u8; BLOCK_BYTES];
        b[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        b[2..4].copy_from_slice(&0u16.to_le_bytes());
        for i in 0..4 {
            b[4 + i] = 1;
            b[8 + i] = 0;
        }
        for i in 0..4 {
            b[4 + 8 + i] = 1;
        }
        b[16..144].fill(0x11);
        b
    }

    #[test]
    fn dequant_and_gemv_agree_on_unit_block() {
        let block = block_all_ones();
        let mut w = vec![0f32; QK_K];
        dequant_block_q4_k(&block, &mut w).unwrap();
        for v in &w {
            assert!((*v - 1.0).abs() < 1e-5, "got {v}");
        }
        let weight = block;
        let x = vec![1f32; QK_K];
        let mut y = [0f32];
        gemv_q4_k(&weight, 1, QK_K, &x, &mut y).unwrap();
        assert!((y[0] - 256.0).abs() < 0.1);
        let mut y2 = [0f32];
        gemv_f32(
            &w.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>(),
            1,
            QK_K,
            &x,
            &mut y2,
        )
        .unwrap();
        assert!((y[0] - y2[0]).abs() < 0.2);
    }

    #[test]
    fn two_rows_share_blocks_independently() {
        let b = block_all_ones();
        let weight = [b.as_slice(), b.as_slice()].concat();
        let mut x = vec![1f32; QK_K];
        let mut y = [0f32; 2];
        gemv_q4_k(&weight, 2, QK_K, &x, &mut y).unwrap();
        assert!((y[0] - 256.0).abs() < 0.1);
        assert!((y[1] - 256.0).abs() < 0.1);
        x[0] = 2.0;
        let mut y1 = [0f32; 2];
        gemv_q4_k(&weight, 2, QK_K, &x, &mut y1).unwrap();
        assert!(y1[0] > y[0] && y1[1] > y[1]);
        assert!((y1[0] - y1[1]).abs() < 1e-5);
    }

    #[test]
    fn rejects_non_multiple_cols() {
        let b = block_all_ones();
        let mut y = [0f32];
        assert!(gemv_q4_k(&b, 1, 255, &[0f32; 255], &mut y).is_err());
        assert!(gemv_q4_k(&b, 1, QK_K, &[0f32; QK_K], &mut [0f32; 2]).is_err());
    }

    #[test]
    fn scale_min_high_subblock_indices() {
        let mut scales = [0u8; 12];
        for i in 0..4 {
            scales[i] = 1;
            scales[8 + i] = 1;
        }
        for j in 0..8 {
            let (sc, m) = super::get_scale_min_k4(j, &scales);
            assert_eq!(sc, 1, "j={j}");
            assert_eq!(m, 0, "j={j}");
        }
    }
}