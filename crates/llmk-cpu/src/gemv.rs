use std::fmt;

use super::convert::{bf16_to_f32, f16_to_f32};

#[derive(Debug)]
pub enum GemvError {
    Shape,
}

impl fmt::Display for GemvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("kích thước ma trận không khớp vector")
    }
}

impl std::error::Error for GemvError {}

pub fn gemv_f32(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if x.len() != cols || y.len() != rows || weight.len() != rows * cols * 4 {
        return Err(GemvError::Shape);
    }
    for (row, out) in y.iter_mut().enumerate() {
        let mut acc = 0f32;
        for (col, input) in x.iter().enumerate() {
            let i = (row * cols + col) * 4;
            let w = f32::from_le_bytes(weight[i..i + 4].try_into().expect("4 byte"));
            acc += w * input;
        }
        *out = acc;
    }
    Ok(())
}

pub fn gemv_bf16(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if x.len() != cols || y.len() != rows || weight.len() != rows * cols * 2 {
        return Err(GemvError::Shape);
    }
    for (row, out) in y.iter_mut().enumerate() {
        let mut acc = 0f32;
        for (col, input) in x.iter().enumerate() {
            let i = (row * cols + col) * 2;
            let bits = u16::from_le_bytes(weight[i..i + 2].try_into().expect("2 byte"));
            acc += bf16_to_f32(bits) * input;
        }
        *out = acc;
    }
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
    if weight.len() != rows * row_bytes {
        return Err(GemvError::Shape);
    }
    for (row, out) in y.iter_mut().enumerate() {
        let mut acc = 0f32;
        for block in 0..blocks {
            let off = row * row_bytes + block * 34;
            let d = f16_to_f32(u16::from_le_bytes(
                weight[off..off + 2].try_into().expect("2 byte"),
            ));
            let mut partial = 0f32;
            for j in 0..32 {
                let q = weight[off + 2 + j] as i8;
                partial += f32::from(q) * x[block * 32 + j];
            }
            acc += d * partial;
        }
        *out = acc;
    }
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
}
