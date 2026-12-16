//! Chép khối lớn bằng lệnh ghi không qua cache.

/// Chép `len` byte từ `src` sang `dst` như `copy_nonoverlapping`, nhưng phần thân ghi bằng
/// `movntdq` (không đọc dòng cache của đích trước khi ghi, không đẩy dữ liệu khác khỏi cache).
/// Dùng khi đích chỉ để thiết bị khác đọc (DMA), như buffer ghim chép expert lên card: khi đó
/// băng thông RAM là trần, bỏ lượt đọc đích giảm khoảng một phần tư lưu lượng. Kết thúc bằng
/// `sfence`, nên mọi byte đã ghi thấy được trước các lệnh ghi sau của luồng này.
///
/// # Safety
/// Như `std::ptr::copy_nonoverlapping`: `src` đọc được và `dst` ghi được `len` byte, hai vùng
/// không chồng nhau.
pub unsafe fn copy_stream(src: *const u8, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_sfence, _mm_stream_si128};
        let head = dst.align_offset(16).min(len);
        let body = (len - head) / 64 * 64;
        // SAFETY: các đoạn nằm trong `[0, len)` của hai vùng hợp lệ theo hợp đồng hàm; thân bắt
        // đầu ở `dst + head` căn 16 byte nên `_mm_stream_si128` hợp lệ; SSE2 có sẵn trên x86-64.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, head);
            let (s, d) = (src.add(head), dst.add(head));
            let mut i = 0;
            while i < body {
                let a = _mm_loadu_si128(s.add(i).cast::<__m128i>());
                let b = _mm_loadu_si128(s.add(i + 16).cast::<__m128i>());
                let c = _mm_loadu_si128(s.add(i + 32).cast::<__m128i>());
                let e = _mm_loadu_si128(s.add(i + 48).cast::<__m128i>());
                _mm_stream_si128(d.add(i).cast::<__m128i>(), a);
                _mm_stream_si128(d.add(i + 16).cast::<__m128i>(), b);
                _mm_stream_si128(d.add(i + 32).cast::<__m128i>(), c);
                _mm_stream_si128(d.add(i + 48).cast::<__m128i>(), e);
                i += 64;
            }
            let done = head + body;
            std::ptr::copy_nonoverlapping(src.add(done), dst.add(done), len - done);
            _mm_sfence();
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // SAFETY: như hợp đồng hàm.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn copy_stream_matches_copy() {
        let src: Vec<u8> = (0..5000u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        for off in 0..20 {
            for len in [0, 1, 15, 16, 17, 63, 64, 65, 200, 1000, 4096, 4979] {
                let len = len.min(src.len() - off);
                let mut dst = vec![0u8; len + 40];
                // SAFETY: hai vùng riêng, đủ `len` byte.
                unsafe {
                    super::copy_stream(src[off..].as_ptr(), dst[off % 7..].as_mut_ptr(), len)
                };
                assert_eq!(&dst[off % 7..off % 7 + len], &src[off..off + len]);
                assert!(dst[..off % 7].iter().all(|&b| b == 0));
                assert!(dst[off % 7 + len..].iter().all(|&b| b == 0));
            }
        }
    }
}
