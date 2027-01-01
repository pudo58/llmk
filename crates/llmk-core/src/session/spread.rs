//! Cách xếp expert lớn trong RAM để ổ đĩa ghi thẳng vào chỗ của nó.
//!
//! Đọc không đệm đòi chỗ trong file, địa chỉ nhận và độ dài đều căn `DIRECT_ALIGN`. Xếp liền ba ma trận thì phải
//! đọc vào buffer riêng rồi chép sang, và lúc CPU đang tính expert khác thì lần chép đó làm chậm cả hai. Ở đây
//! mỗi ma trận nằm lệch đúng bằng chỗ của nó trong file, có phần thừa hai đầu. Vị trí của chúng ghi ở cuối vùng.

use crate::cache::CacheError;
use llmk_consts::engine::io::{DIRECT_ALIGN, SPREAD_EXTRA, SPREAD_MARK};

/// Một lần đọc căn lề: chỗ trong file, vùng nhận, và số byte đầu của vùng phải đọc được (cuối file có thể
/// ngắn hơn cả vùng).
pub(crate) type Aligned<'a> = (u64, &'a mut [u8], usize);

/// Chia `dst` cho các ma trận `(chỗ trong file, số byte)` và ghi vị trí của chúng vào cuối `dst`.
pub(crate) fn place<'a>(
    dst: &'a mut [u8],
    parts: [(u64, usize); 3],
) -> Result<Vec<Aligned<'a>>, CacheError> {
    let short = || {
        CacheError::Io(
            llmk_env::tr!(
                "vùng nhận expert quá ngắn",
                "expert receive buffer is too short"
            )
            .into(),
        )
    };
    let tail = dst.len().checked_sub(4 * 8).ok_or_else(short)?;
    let (mut body, tail) = dst.split_at_mut(tail);
    tail[..8].copy_from_slice(&SPREAD_MARK.to_le_bytes());
    let mut at = body.as_ptr().align_offset(DIRECT_ALIGN);
    body = body.get_mut(at..).ok_or_else(short)?;
    let mut out = Vec::with_capacity(3);
    for (i, (offset, len)) in parts.into_iter().enumerate() {
        let shift = (offset % DIRECT_ALIGN as u64) as usize;
        let span = (shift + len).next_multiple_of(DIRECT_ALIGN);
        tail[8 * (i + 1)..8 * (i + 2)].copy_from_slice(&((at + shift) as u64).to_le_bytes());
        let (piece, rest) = body.split_at_mut_checked(span).ok_or_else(short)?;
        out.push((offset - shift as u64, piece, shift + len));
        (body, at) = (rest, at + span);
    }
    Ok(out)
}

/// Ba ma trận gate, up, down trong byte của một expert, xếp liền nhau hay theo `place`. `None` khi byte thiếu.
pub fn expert_parts<'a>(blob: &'a [u8], lens: &[usize]) -> Option<[&'a [u8]; 3]> {
    let lens: [usize; 3] = lens.get(..3)?.try_into().ok()?;
    let [gate, up, _] = lens;
    let starts = spread(blob, lens.iter().sum()).unwrap_or([0, gate, gate + up]);
    let mut out = [&[][..]; 3];
    for ((slot, at), len) in out.iter_mut().zip(starts).zip(lens) {
        *slot = blob.get(at..at.checked_add(len)?)?;
    }
    Some(out)
}

/// Vị trí ba ma trận khi `blob` xếp theo `place`.
fn spread(blob: &[u8], packed: usize) -> Option<[usize; 3]> {
    if blob.len() != packed + SPREAD_EXTRA {
        return None;
    }
    let (_, tail) = blob.split_last_chunk::<32>()?;
    let word = |i: usize| tail.as_chunks::<8>().0[i];
    if u64::from_le_bytes(word(0)) != SPREAD_MARK {
        return None;
    }
    Some([1, 2, 3].map(|i| u64::from_le_bytes(word(i)) as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_land_where_the_disk_can_write() {
        let lens = [5000, 4096, 9001];
        let file: Vec<u8> = (0..60_000u32).map(|i| (i * 31 % 251) as u8).collect();
        for offsets in [[1, 7777, 40_000], [0, 4096, 8192], [4095, 20_481, 50_999]] {
            let mut blob = vec![0u8; lens.iter().sum::<usize>() + SPREAD_EXTRA];
            let parts = std::array::from_fn(|i| (offsets[i], lens[i]));
            for (offset, piece, need) in place(&mut blob, parts).unwrap() {
                let align = DIRECT_ALIGN as u64;
                assert!(offset % align == 0 && piece.len().is_multiple_of(DIRECT_ALIGN));
                assert_eq!(piece.as_ptr().align_offset(DIRECT_ALIGN), 0);
                let from = &file[offset as usize..];
                let len = piece.len().min(from.len());
                assert!(need <= len);
                piece[..len].copy_from_slice(&from[..len]);
            }
            let got = expert_parts(&blob, &lens).unwrap();
            for (got, (at, len)) in got.into_iter().zip(parts) {
                assert_eq!(got, &file[at as usize..at as usize + len]);
            }
        }
        // Xếp liền như cũ, kể cả khi vùng dài hơn.
        let got = expert_parts(&file, &lens).unwrap();
        assert_eq!(got[2], &file[9096..18_097]);
        assert!(expert_parts(&file[..18_000], &lens).is_none());
        assert!(place(&mut [0; 9000], [(0, 5000); 3]).is_err());
    }
}
