use std::fmt;

use super::convert::{bf16_to_f32, f16_to_f32};
use super::pool::{self, RowPtr};

#[derive(Debug)]
pub enum GemvError {
    Shape,
    Device(String),
}

impl fmt::Display for GemvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape => f.write_str(llmk_env::tr!(
                "kích thước ma trận không khớp vector",
                "matrix size does not match the vector"
            )),
            Self::Device(msg) => write!(f, "GPU: {msg}"),
        }
    }
}

impl std::error::Error for GemvError {}

pub(crate) fn matrix_fits(rows: usize, row_bytes: usize, len: usize) -> bool {
    rows.checked_mul(row_bytes) == Some(len)
}

#[test]
fn wrapped_matrix_bytes_do_not_fit_empty_weights() {
    let side = 1usize << (usize::BITS / 2);
    assert!(!matrix_fits(side, side, 0));
    assert!(matrix_fits(2, 34, 68));
}

pub fn gemv_f32(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if x.len() != cols || y.len() != rows || !matrix_fits(rows, cols * 4, weight.len()) {
        return Err(GemvError::Shape);
    }
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let row_bytes = cols * 4;
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            let w_row = &weight[row * row_bytes..(row + 1) * row_bytes];
            let mut acc = 0f32;
            for (w, input) in w_row.as_chunks::<4>().0.iter().zip(x) {
                acc += f32::from_le_bytes(*w) * input;
            }
            // SAFETY: `y` dài `rows`; mỗi hàng do đúng một luồng ghi; `map_rows` join trước khi trả.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

pub fn gemv_bf16(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if x.len() != cols || y.len() != rows || !matrix_fits(rows, cols * 2, weight.len()) {
        return Err(GemvError::Shape);
    }
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let row_bytes = cols * 2;
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            let w_row = &weight[row * row_bytes..(row + 1) * row_bytes];
            let mut acc = 0f32;
            for (bits, input) in w_row.as_chunks::<2>().0.iter().zip(x) {
                acc += bf16_to_f32(u16::from_le_bytes(*bits)) * input;
            }
            // SAFETY: `y` dài `rows`; mỗi hàng do đúng một luồng ghi; `map_rows` join trước khi trả.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

pub fn gemv_q8_0(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if !cols.is_multiple_of(32) || x.len() != cols || y.len() != rows {
        return Err(GemvError::Shape);
    }
    let blocks = cols / 32;
    let row_bytes = blocks * 34;
    if !matrix_fits(rows, row_bytes, weight.len()) {
        return Err(GemvError::Shape);
    }
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            let w_row = &weight[row * row_bytes..(row + 1) * row_bytes];
            let mut acc = 0f32;
            for (block, xb) in w_row.as_chunks::<34>().0.iter().zip(x.as_chunks::<32>().0) {
                let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                let mut partial = 0f32;
                for (&q, v) in block[2..].iter().zip(xb) {
                    partial += f32::from(q as i8) * v;
                }
                acc += d * partial;
            }
            // SAFETY: `y` dài `rows`; mỗi hàng do đúng một luồng ghi; `map_rows` join trước khi trả.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_dot() {
        let w = 2f32
            .to_le_bytes()
            .into_iter()
            .chain(3f32.to_le_bytes())
            .collect::<Vec<_>>();
        let mut y = [0f32];
        gemv_f32(&w, 1, 2, &[4.0, 5.0], &mut y).unwrap();
        assert_eq!(y[0], 23.0);
    }

    #[test]
    fn bf16_dot_uses_exact_values() {
        let w = [0x3f80u16, 0x4000]
            .into_iter()
            .flat_map(|h| h.to_le_bytes())
            .collect::<Vec<_>>();
        let mut y = [0f32];
        gemv_bf16(&w, 1, 2, &[3.0, 4.0], &mut y).unwrap();
        assert_eq!(y[0], 11.0);
    }

    #[test]
    fn q8_0_one_block() {
        let mut weight = vec![0u8; 34];
        weight[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        weight[2] = 1u8;
        weight[3] = (-2i8) as u8;
        let mut x = [0f32; 32];
        x[0] = 4.0;
        x[1] = 0.5;
        let mut y = [0f32];
        gemv_q8_0(&weight, 1, 32, &x, &mut y).unwrap();
        assert_eq!(y[0], 3.0);
        assert!(gemv_q8_0(&weight, 1, 16, &x[..16], &mut y).is_err());
    }

    #[test]
    fn wide_gemv_matches_with_pool() {
        const ROWS: usize = 1024;
        const COLS: usize = 4;
        let mut weight = Vec::with_capacity(ROWS * COLS * 4);
        for row in 0..ROWS {
            for col in 0..COLS {
                let value = row as f32 * 0.001 + col as f32;
                weight.extend_from_slice(&value.to_le_bytes());
            }
        }
        let x = [1.0, -1.0, 0.5, 2.0];
        let mut serial = vec![0f32; ROWS];
        gemv_f32(&weight, ROWS, COLS, &x, &mut serial).unwrap();
        let pool = crate::WorkerPool::new(2);
        let mut parallel = vec![0f32; ROWS];
        pool.install(|| gemv_f32(&weight, ROWS, COLS, &x, &mut parallel).unwrap());
        assert_eq!(serial, parallel);
    }
}
