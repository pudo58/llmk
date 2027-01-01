use std::collections::HashMap;

use crate::cache::{CacheError, RandomRead};

/// Đọc đúng các hàng được chọn. Hàng lặp chỉ chuyển một lần, rồi chép vào mọi chỗ cần.
///
/// Byte trả về là byte đi từ thiết bị, không phải byte của cả bảng.
pub fn gather_rows<R: RandomRead>(
    reader: &mut R,
    base: u64,
    row_bytes: u64,
    indices: &[u32],
    dst: &mut [u8],
) -> Result<u64, CacheError> {
    let row = usize::try_from(row_bytes).map_err(|_| CacheError::Overflow)?;
    let need = indices.len().checked_mul(row).ok_or(CacheError::Overflow)?;
    if dst.len() != need {
        return Err(CacheError::Io(
            llmk_env::tr!("độ dài gather không khớp", "gather length mismatch").into(),
        ));
    }
    if row == 0 || indices.is_empty() {
        return Ok(0);
    }
    let mut first = HashMap::new();
    let mut moved = 0u64;
    for (i, index) in indices.iter().copied().enumerate() {
        let at = i * row;
        if let Some(src) = first.get(&index).copied() {
            dst.copy_within(src..src + row, at);
            continue;
        }
        let pos = base
            .checked_add(
                u64::from(index)
                    .checked_mul(row_bytes)
                    .ok_or(CacheError::Overflow)?,
            )
            .ok_or(CacheError::Overflow)?;
        reader.read_at(pos, &mut dst[at..at + row])?;
        moved = moved.checked_add(row_bytes).ok_or(CacheError::Overflow)?;
        first.insert(index, at);
    }
    Ok(moved)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem {
        data: Vec<u8>,
        moved: u64,
    }

    impl RandomRead for Mem {
        fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), CacheError> {
            let start = usize::try_from(offset).map_err(|_| CacheError::Overflow)?;
            let end = start.checked_add(dst.len()).ok_or(CacheError::Overflow)?;
            let src = self
                .data
                .get(start..end)
                .ok_or_else(|| CacheError::Io("vượt file".into()))?;
            dst.copy_from_slice(src);
            self.moved += dst.len() as u64;
            Ok(())
        }
    }

    #[test]
    fn repeated_rows_move_once_and_the_rest_of_the_table_stays_put() {
        let data: Vec<u8> = (0..5u8).flat_map(|row| [row, row, row, row]).collect();
        let mut mem = Mem { data, moved: 0 };
        let mut dst = [0u8; 12];
        let moved = gather_rows(&mut mem, 0, 4, &[2, 0, 2], &mut dst).unwrap();
        assert_eq!(moved, 8);
        assert_eq!(mem.moved, 8);
        assert_eq!(dst, [2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2]);
    }
}
