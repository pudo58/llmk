//! N-gram: 16 hàng từ `(t, t-1, t-2)`, conv ngắn, cổng vào 4 nhánh (mốc 6d).

use llmk_core::Session;

use crate::residual4::{Residual4Error, branch_scatter};
pub use llmk_consts::decoder::ngram::NGRAM_ROWS;

#[derive(Debug)]
pub enum NgramError {
    Session(llmk_core::SessionError),
    Residual4(Residual4Error),
    Shape,
}

impl std::fmt::Display for NgramError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Session(err) => write!(f, "ngram: {err}"),
            Self::Residual4(err) => write!(f, "ngram: {err}"),
            Self::Shape => f.write_str(llmk_env::tr!(
                "ngram: kích thước không khớp",
                "ngram: size mismatch"
            )),
        }
    }
}

impl std::error::Error for NgramError {}

impl From<llmk_core::SessionError> for NgramError {
    fn from(err: llmk_core::SessionError) -> Self {
        Self::Session(err)
    }
}

/// Chỉ số 16 hàng engram deterministic (fixture mốc 6 dùng cùng công thức).
pub fn ngram_row_indices(token: u32, prev1: u32, prev2: u32, table_rows: u32) -> [u32; NGRAM_ROWS] {
    let rows = table_rows.max(1);
    let mut out = [0u32; NGRAM_ROWS];
    for (i, slot) in out.iter_mut().enumerate().take(NGRAM_ROWS) {
        let mix = token
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(prev1.rotate_left(((i % 5) + 1) as u32))
            .wrapping_add(prev2.wrapping_mul(i as u32 + 3));
        *slot = mix % rows;
    }
    out
}

/// Conv1d kernel 3 trên chuỗi 16 hàng đã gather; mỗi hàng `row_dim` → chiều `hidden`.
pub fn ngram_conv16(rows: &[f32], row_dim: usize, hidden: usize, kernel: &[f32; 3]) -> Vec<f32> {
    debug_assert_eq!(rows.len(), NGRAM_ROWS * row_dim);
    let mut out = vec![0f32; hidden];
    let centers = [5usize, 8, 11];
    for (slot, &center) in centers.iter().enumerate() {
        let k = kernel[slot];
        for offset in 0..3 {
            let row = center + offset - 1;
            if row >= NGRAM_ROWS {
                continue;
            }
            let base = row * row_dim;
            for h in 0..hidden.min(row_dim) {
                out[h] += k * rows[base + h];
            }
        }
    }
    out
}

/// Gather từ `Session`, conv, rải vào bốn nhánh.
#[allow(clippy::too_many_arguments)]
pub fn ngram_inject(
    session: &mut Session,
    tensor_name: &str,
    row_indices: &[u32; NGRAM_ROWS],
    row_dim: usize,
    hidden: usize,
    kernel: &[f32; 3],
    branch_gates: &[f32; 4],
    branches: [&mut [f32]; 4],
) -> Result<(), NgramError> {
    if row_dim == 0 || hidden == 0 || hidden > row_dim {
        return Err(NgramError::Shape);
    }
    let nbytes = NGRAM_ROWS * row_dim * 4;
    let mut raw = vec![0u8; nbytes];
    session.gather_tensor_rows(tensor_name, row_indices, &mut raw)?;
    let chunks = raw.as_chunks::<4>();
    debug_assert_eq!(chunks.1.len(), 0);
    let gathered: Vec<f32> = chunks.0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let delta = ngram_conv16(&gathered, row_dim, hidden, kernel);
    branch_scatter(branch_gates, &delta, branches).map_err(NgramError::Residual4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_indices_stay_in_table() {
        let idx = ngram_row_indices(99, 7, 3, 64);
        assert!(idx.iter().all(|&r| r < 64));
    }
}
