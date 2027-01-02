//! Khối Q5_0: 32 phần tử / 22 byte.

use super::convert::f16_to_f32;
use super::gemv::GemvError;
use llmk_consts::cpu::q5_0::{BLOCK_BYTES, QK};

pub fn gemv_q5_0(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if !cols.is_multiple_of(QK) || x.len() != cols || y.len() != rows {
        return Err(GemvError::Shape);
    }
    let blocks = cols / QK;
    let row_bytes = blocks * BLOCK_BYTES;
    if !super::gemv::matrix_fits(rows, row_bytes, weight.len()) {
        return Err(GemvError::Shape);
    }
    for (row, out) in y.iter_mut().enumerate().take(rows) {
        let mut acc = 0f32;
        let row_off = row * row_bytes;
        for block in 0..blocks {
            let off = row_off + block * BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([weight[off], weight[off + 1]]));
            let qh = u32::from_le_bytes([
                weight[off + 2],
                weight[off + 3],
                weight[off + 4],
                weight[off + 5],
            ]);
            let qs = &weight[off + 6..off + BLOCK_BYTES];
            let x_base = block * QK;
            for j in 0..QK / 2 {
                let xh_0 = ((qh >> j) << 4) & 0x10;
                let xh_1 = (qh >> (j + 12)) & 0x10;
                let x0 = (((qs[j] & 0x0F) as u32) | xh_0).wrapping_sub(16) as i32;
                let x1 = (((qs[j] >> 4) as u32) | xh_1).wrapping_sub(16) as i32;
                acc += d * (x0 as f32) * x[x_base + j];
                acc += d * (x1 as f32) * x[x_base + j + QK / 2];
            }
        }
        *out = acc;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q5_0_zero_block() {
        let mut w = vec![0u8; BLOCK_BYTES];
        w[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        let x = [0f32; 32];
        let mut y = [1f32];
        gemv_q5_0(&w, 1, 32, &x, &mut y).unwrap();
        assert_eq!(y[0], 0.0);
    }

    #[test]
    fn q5_0_is_deterministic_across_calls() {
        let mut w = vec![0u8; BLOCK_BYTES];
        w[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        w[6] = 0x08;
        let x = [1.0f32; 32];
        let mut y1 = [0f32];
        let mut y2 = [0f32];
        gemv_q5_0(&w, 1, 32, &x, &mut y1).unwrap();
        gemv_q5_0(&w, 1, 32, &x, &mut y2).unwrap();
        assert_eq!(y1, y2);
        assert!(y1[0].is_finite());
    }

    #[test]
    fn q5_0_two_rows() {
        let block = vec![0u8; BLOCK_BYTES];
        let weight = [block.as_slice(), block.as_slice()].concat();
        let x = [0f32; 32];
        let mut y = [1.0, 2.0];
        gemv_q5_0(&weight, 2, 32, &x, &mut y).unwrap();
        assert_eq!(y, [0.0, 0.0]);
    }
}
