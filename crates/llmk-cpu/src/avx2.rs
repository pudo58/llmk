//! AVX2 + FMA. Chỉ gọi sau `is_x86_feature_detected`.
//! Tích nguyên Q8_0, Q4_K và Q6_K khớp scalar; scale f32 dùng FMA.

use std::arch::x86_64::*;

use super::convert::f16_to_f32;
use super::gemv::GemvError;
use super::pool::{self, F32Ptr, RowPtr, SrcPtr};
use super::q4k::dequant_block_q4_k;
use super::q6k::Q6_K_BLOCK;
use super::quant::{self, Q4_K_BLOCK, Q8_0_BLOCK, Q8_K_BLOCK, QK_K, QK8_0};

#[target_feature(enable = "avx2")]
unsafe fn hsum_i32(v: __m256i) -> i32 {
    let mut tmp = [0i32; 8];
    // SAFETY: `tmp` đủ 32 byte và được căn theo storeu.
    unsafe { _mm256_storeu_si256(tmp.as_mut_ptr().cast(), v) };
    tmp.iter().sum()
}

#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let mut tmp = [0f32; 8];
    // SAFETY: `tmp` đủ 32 byte.
    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), v) };
    tmp.iter().sum()
}

/// SAFETY: caller đã kiểm AVX2. `wq` và `aq` mỗi cái đúng 32 byte.
#[target_feature(enable = "avx2")]
pub unsafe fn dot_q8_0_block_i32(wq: &[u8], aq: &[u8]) -> i32 {
    // SAFETY: slice 32 byte, loadu không đòi căn.
    unsafe {
        let w = _mm256_loadu_si256(wq.as_ptr().cast());
        let a = _mm256_loadu_si256(aq.as_ptr().cast());
        let w_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
        let w_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
        let a_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a));
        let a_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a, 1));
        let sum = _mm256_add_epi32(_mm256_madd_epi16(w_lo, a_lo), _mm256_madd_epi16(w_hi, a_hi));
        hsum_i32(sum)
    }
}

fn f16_at(bytes: &[u8]) -> f32 {
    let mut buf = [0u8; 2];
    buf.copy_from_slice(&bytes[..2]);
    f16_to_f32(u16::from_le_bytes(buf))
}

/// Xếp byte thứ `i` và `i + 8` của mỗi nửa 128 bit cạnh nhau, để `maddubs` cộng đúng hai phần tử cùng làn
/// `i % 8`.
#[target_feature(enable = "avx2")]
fn by_lane(v: __m256i) -> __m256i {
    let pairs = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5,
        13, 6, 14, 7, 15,
    );
    _mm256_shuffle_epi8(v, pairs)
}

/// `a[l] * sa + b[l] * sb` cho tám làn i16.
#[target_feature(enable = "avx2")]
fn scale_pair(a: __m128i, b: __m128i, sa: i16, sb: i16) -> __m256i {
    let pairs = _mm256_set_m128i(_mm_unpackhi_epi16(a, b), _mm_unpacklo_epi16(a, b));
    let both = i32::from(sa) & 0xffff | i32::from(sb) << 16;
    _mm256_madd_epi16(pairs, _mm256_set1_epi32(both))
}

/// Tám làn `Σ scale * q4 * q8` của một khối (phần tử `i` vào làn `i % 8`, như bản scalar) và tổng phần `min`.
///
/// SAFETY: caller đã kiểm AVX2. Khối đúng kích thước.
#[target_feature(enable = "avx2")]
unsafe fn q4k_lanes(q4_block: &[u8], q8_block: &[u8]) -> (__m256i, i32) {
    debug_assert!(q4_block.len() >= Q4_K_BLOCK && q8_block.len() >= Q8_K_BLOCK);
    let mut scales12 = [0u8; 12];
    scales12.copy_from_slice(&q4_block[4..16]);
    let (scales, mins) = unpack_scales(&scales12);
    let m15 = _mm256_set1_epi8(15);
    let mut acc = _mm256_setzero_si256();
    // SAFETY: q4 đủ 128 byte từ byte 16, q8 đủ 256 byte từ byte 4, rồi 16 tổng i16.
    unsafe {
        let (q4, q8) = (q4_block.as_ptr().add(16), q8_block.as_ptr().add(4));
        for j in 0..QK_K / 64 {
            let bits = _mm256_loadu_si256(q4.add(j * 32).cast());
            let low = _mm256_and_si256(bits, m15);
            let high = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m15);
            let act = |at: usize| by_lane(_mm256_loadu_si256(q8.add(at).cast()));
            // Mỗi i16 là tổng hai tích, mỗi làn của một thang là bốn tích: tối đa 4 * 15 * 128, vừa i16.
            let a = _mm256_maddubs_epi16(by_lane(low), act(j * 64));
            let b = _mm256_maddubs_epi16(by_lane(high), act(j * 64 + 32));
            let fold = |v| _mm_add_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            let (sa, sb) = (i16::from(scales[2 * j]), i16::from(scales[2 * j + 1]));
            acc = _mm256_add_epi32(acc, scale_pair(fold(a), fold(b), sa, sb));
        }
        // Tổng của 32 phần tử nhân `min` của nhóm đó.
        let sums = _mm256_loadu_si256(q8.add(QK_K).cast());
        let mins = _mm_cvtepu8_epi16(_mm_loadl_epi64(mins.as_ptr().cast()));
        // `min` thứ j ứng với hai tổng liền nhau.
        let twice = _mm256_set_m128i(
            _mm_unpackhi_epi16(mins, mins),
            _mm_unpacklo_epi16(mins, mins),
        );
        (acc, hsum_i32(_mm256_madd_epi16(sums, twice)))
    }
}

/// SAFETY: caller đã kiểm AVX2. Khối đúng kích thước.
#[cfg(test)]
#[target_feature(enable = "avx2")]
unsafe fn q4k_block_ints(q4_block: &[u8], q8_block: &[u8]) -> ([i32; 8], i32) {
    let mut lanes = [0i32; 8];
    // SAFETY: như trên; `lanes` đủ 32 byte.
    unsafe {
        let (acc, mins) = q4k_lanes(q4_block, q8_block);
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
        (lanes, mins)
    }
}

fn unpack_scales(scales: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let word = |i: usize| {
        let mut buf = [0u8; 4];
        buf.copy_from_slice(&scales[i..i + 4]);
        u32::from_le_bytes(buf)
    };
    let mut utmp = [word(0), word(4), word(8), 0];
    utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
    let uaux = utmp[1] & KMASK1;
    utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
    utmp[2] = uaux;
    utmp[0] &= KMASK1;
    let mut raw = [0u8; 16];
    for (slot, value) in raw.as_chunks_mut::<4>().0.iter_mut().zip(utmp) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    sc.copy_from_slice(&raw[0..8]);
    mn.copy_from_slice(&raw[8..16]);
    (sc, mn)
}

/// SAFETY: caller đã kiểm AVX2+FMA và shape.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_q8_0_llama(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if !cols.is_multiple_of(QK8_0) || x.len() != cols || y.len() != rows {
        return Err(GemvError::Shape);
    }
    let row_bytes = cols / QK8_0 * Q8_0_BLOCK;
    if !super::gemv::matrix_fits(rows, row_bytes, weight.len()) {
        return Err(GemvError::Shape);
    }
    let mut act = vec![0u8; x.len() / QK8_0 * Q8_0_BLOCK];
    quant::quantize_row_q8_0(x, &mut act)?;
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let weight_ptr = SrcPtr::new(weight.as_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            // SAFETY: hàng `row` không chồng luồng khác; buffer sống đến hết `map_rows`.
            let acc = unsafe {
                let w =
                    std::slice::from_raw_parts(weight_ptr.get().add(row * row_bytes), row_bytes);
                dot_q8_0_row(w, &act)
            };
            // SAFETY: `y` dài `rows`; mỗi hàng do đúng một luồng ghi; `map_rows` join trước khi trả.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_0_row(weight: &[u8], act: &[u8]) -> f32 {
    let mut sumf = 0f32;
    for (wb, ab) in weight
        .as_chunks::<Q8_0_BLOCK>()
        .0
        .iter()
        .zip(act.as_chunks::<Q8_0_BLOCK>().0)
    {
        // SAFETY: mỗi khối đúng 32 byte qs.
        let sumi = unsafe { dot_q8_0_block_i32(&wb[2..34], &ab[2..34]) };
        sumf += (sumi as f32) * f16_at(wb) * f16_at(ab);
    }
    sumf
}

/// Hai số f16 liền nhau ở đầu `bytes`.
#[target_feature(enable = "avx2,f16c")]
fn f16_pair(bytes: &[u8]) -> [f32; 2] {
    let raw = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let wide = _mm_cvtph_ps(_mm_cvtsi32_si128(raw));
    [_mm_cvtss_f32(wide), _mm_cvtss_f32(_mm_movehdup_ps(wide))]
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_q4_k_row(weight: &[u8], act: &[u8]) -> f32 {
    let mut sums = _mm256_setzero_ps();
    let mut sumf = 0f32;
    for (wb, ab) in weight
        .as_chunks::<Q4_K_BLOCK>()
        .0
        .iter()
        .zip(act.as_chunks::<Q8_K_BLOCK>().0)
    {
        // SAFETY: khối đúng 144 và 292 byte.
        let (lanes, sum_min) = unsafe { q4k_lanes(wb, ab) };
        let yd = f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
        let [d, dmin] = f16_pair(wb).map(|v| v * yd);
        sums = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(lanes), sums);
        sumf -= dmin * (sum_min as f32);
    }
    // SAFETY: AVX2+FMA bật ở hàm này.
    sumf + unsafe { hsum_ps(sums) }
}

/// SAFETY: caller đã kiểm AVX2+FMA. Nhân Q8_0 với `x` f32.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_q8_0_f32(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if !cols.is_multiple_of(QK8_0) || x.len() != cols || y.len() != rows {
        return Err(GemvError::Shape);
    }
    let blocks = cols / QK8_0;
    let row_bytes = blocks * Q8_0_BLOCK;
    if !super::gemv::matrix_fits(rows, row_bytes, weight.len()) {
        return Err(GemvError::Shape);
    }
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let weight_ptr = SrcPtr::new(weight.as_ptr());
    let x_ptr = F32Ptr::new(x.as_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            // SAFETY: hàng không chồng.
            let acc = unsafe {
                let w =
                    std::slice::from_raw_parts(weight_ptr.get().add(row * row_bytes), row_bytes);
                let mut acc = 0f32;
                for block in 0..blocks {
                    let off = block * Q8_0_BLOCK;
                    let d = f16_at(&w[off..]);
                    let qs = &w[off + 2..off + 34];
                    let xv = std::slice::from_raw_parts(x_ptr.get().add(block * QK8_0), QK8_0);
                    acc += d * dot_q8_f32_block(qs, xv);
                }
                acc
            };
            // SAFETY: `y` dài `rows`; mỗi hàng do đúng một luồng ghi; `map_rows` join trước khi trả.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_f32_block(qs: &[u8], x: &[f32]) -> f32 {
    assert!(
        qs.len() >= QK8_0 && x.len() >= QK8_0,
        "khối Q8_0 thiếu phần tử"
    );
    let mut acc = _mm256_setzero_ps();
    for lane in 0..4 {
        let qtmp = &qs[lane * 8..lane * 8 + 8];
        // SAFETY: `qtmp` đủ 8 byte cho loadl; `x` có ≥ 32 phần tử (assert trên) nên đọc 8 f32
        // từ `lane * 8` không vượt; AVX2+FMA bật ở hàm này.
        unsafe {
            let qv =
                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qtmp.as_ptr().cast())));
            let xv = _mm256_loadu_ps(x.as_ptr().add(lane * 8));
            acc = _mm256_fmadd_ps(qv, xv, acc);
        }
    }
    // SAFETY: AVX2+FMA bật ở hàm này.
    unsafe { hsum_ps(acc) }
}

/// SAFETY: caller đã kiểm AVX2+FMA. Giải lượng tử scalar rồi FMA với `x`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_q4_k_f32(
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
    let row_bytes = blocks * Q4_K_BLOCK;
    if !super::gemv::matrix_fits(rows, row_bytes, weight.len()) {
        return Err(GemvError::Shape);
    }
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let weight_ptr = SrcPtr::new(weight.as_ptr());
    let x_ptr = F32Ptr::new(x.as_ptr());
    pool::map_rows_bytes(rows, weight.len(), &|start, end| {
        for row in start..end {
            // SAFETY: shape đã kiểm nên hàng `row` và từng khối `x` nằm trong buffer, sống tới khi
            // `map_rows` trả; `dot_f32_256` cần AVX2+FMA, đã kiểm trước khi vào hàm này.
            let acc = unsafe {
                let w =
                    std::slice::from_raw_parts(weight_ptr.get().add(row * row_bytes), row_bytes);
                let mut acc = 0f32;
                let mut deq = [0f32; QK_K];
                for block in 0..blocks {
                    let b = &w[block * Q4_K_BLOCK..(block + 1) * Q4_K_BLOCK];
                    if dequant_block_q4_k(b, &mut deq).is_err() {
                        acc = 0.0;
                        break;
                    }
                    let xv = std::slice::from_raw_parts(x_ptr.get().add(block * QK_K), QK_K);
                    acc += dot_f32_256(&deq, xv);
                }
                acc
            };
            // SAFETY: `y` dài `rows`; mỗi hàng do đúng một luồng ghi; `map_rows` join trước khi trả.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

/// Tám làn khớp `q6k::q6k_block_ints`: phần tử `i` cộng vào làn `i % 8`.
///
/// SAFETY: caller đã kiểm AVX2. Khối Q6_K (210 byte) và Q8_K (292 byte).
#[target_feature(enable = "avx2")]
unsafe fn q6k_lanes(block: &[u8], q8_block: &[u8]) -> __m256i {
    debug_assert!(block.len() >= Q6_K_BLOCK);
    debug_assert!(q8_block.len() >= 4 + QK_K);
    let m15 = _mm256_set1_epi8(15);
    let ones = _mm256_set1_epi8(1);
    let mut acc = _mm256_setzero_si256();
    // SAFETY: caller giữ khối đủ ql[128] + qh[64] + 16 scale, và q8 đủ 256 byte từ byte 4.
    unsafe {
        let act = q8_block.as_ptr().add(4);
        for half in 0..2 {
            let ql = block.as_ptr().add(half * 64);
            let low = _mm256_loadu_si256(ql.cast());
            let next = _mm256_loadu_si256(ql.add(32).cast());
            let high = _mm256_loadu_si256(block.as_ptr().add(128 + half * 32).cast());
            // Giá trị 0..3 và 0..12 dịch trong một byte, không tràn sang byte kế.
            let bits = |mask: i8| _mm256_and_si256(high, _mm256_set1_epi8(mask));
            let top = |v| _mm256_and_si256(_mm256_srli_epi16(v, 4), m15);
            let quads = [
                (_mm256_and_si256(low, m15), _mm256_slli_epi16(bits(3), 4)),
                (_mm256_and_si256(next, m15), _mm256_slli_epi16(bits(12), 2)),
                (top(low), bits(48)),
                (top(next), _mm256_srli_epi16(bits(-64), 2)),
            ];
            for (g, (q4, q2)) in quads.into_iter().enumerate() {
                let q8 = by_lane(_mm256_loadu_si256(act.add(half * 128 + g * 32).cast()));
                let q6 = by_lane(_mm256_or_si256(q4, q2));
                // Giá trị thật là q6 - 32. Mỗi i16 là tổng hai tích: tối đa 2 * 63 * 128, vừa i16.
                let shift = _mm256_slli_epi16(_mm256_maddubs_epi16(ones, q8), 5);
                let sum = _mm256_sub_epi16(_mm256_maddubs_epi16(q6, q8), shift);
                let at = 192 + half * 8 + g * 2;
                let [sa, sb] = [block[at], block[at + 1]].map(|s| i16::from(s.cast_signed()));
                let (a, b) = (
                    _mm256_castsi256_si128(sum),
                    _mm256_extracti128_si256(sum, 1),
                );
                acc = _mm256_add_epi32(acc, scale_pair(a, b, sa, sb));
            }
        }
    }
    acc
}

/// SAFETY: như `q6k_lanes`.
#[cfg(test)]
#[target_feature(enable = "avx2")]
unsafe fn q6k_block_ints(block: &[u8], q8_block: &[u8]) -> [i32; 8] {
    let mut lanes = [0i32; 8];
    // SAFETY: như trên; `lanes` đủ 32 byte.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), q6k_lanes(block, q8_block)) };
    lanes
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_q6_k_row(weight: &[u8], act: &[u8]) -> f32 {
    let mut sums = _mm256_setzero_ps();
    for (wb, ab) in weight
        .as_chunks::<Q6_K_BLOCK>()
        .0
        .iter()
        .zip(act.as_chunks::<Q8_K_BLOCK>().0)
    {
        // SAFETY: mỗi khối đúng 210 và 292 byte.
        let lanes = unsafe { q6k_lanes(wb, ab) };
        let yd = f32::from_le_bytes([ab[0], ab[1], ab[2], ab[3]]);
        let d = f16_pair(&wb[206..210])[1] * yd;
        // Nhân rồi cộng, làm tròn riêng như bản scalar.
        let part = _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(lanes));
        sums = _mm256_add_ps(sums, part);
    }
    // SAFETY: AVX2+FMA bật ở hàm này. Cộng các làn theo thứ tự 0..8.
    unsafe { hsum_ps(sums) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_256(w: &[f32], x: &[f32]) -> f32 {
    assert!(w.len() >= QK_K && x.len() >= QK_K, "khối f32 thiếu phần tử");
    let mut acc = _mm256_setzero_ps();
    for lane in 0..(QK_K / 8) {
        // SAFETY: `w` và `x` có ≥ 256 phần tử (assert trên); AVX2+FMA bật ở hàm này.
        unsafe {
            let wv = _mm256_loadu_ps(w.as_ptr().add(lane * 8));
            let xv = _mm256_loadu_ps(x.as_ptr().add(lane * 8));
            acc = _mm256_fmadd_ps(wv, xv, acc);
        }
    }
    // SAFETY: AVX2+FMA bật ở hàm này.
    unsafe { hsum_ps(acc) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dot_q8_0_block_i32, q4k_block_ints, quantize_row_q8_0, quantize_row_q8_k};
    use crate::{GemvDType, Q8kAct, gemv_q8k};

    fn avx() -> bool {
        crate::dispatch::use_avx()
    }

    #[test]
    fn q8_0_avx_integer_matches_scalar() {
        if !avx() {
            return;
        }
        let mut x = [0f32; 32];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = (i as f32) * 0.1 - 1.0;
        }
        let mut a = [0u8; Q8_0_BLOCK];
        let mut b = [0u8; Q8_0_BLOCK];
        quantize_row_q8_0(&x, &mut a).unwrap();
        quantize_row_q8_0(&x.map(|v| v * 0.5), &mut b).unwrap();
        let scalar = dot_q8_0_block_i32(&a[2..], &b[2..]);
        // SAFETY: test chỉ chạy khi CPU có AVX2.
        let simd = unsafe { super::dot_q8_0_block_i32(&a[2..], &b[2..]) };
        assert_eq!(scalar, simd);
    }

    #[test]
    fn q4k_avx_integers_match_scalar() {
        if !avx() {
            return;
        }
        let mut block = vec![0u8; Q4_K_BLOCK];
        block[..2].copy_from_slice(&crate::f32_to_f16(0.7).to_le_bytes());
        block[2..4].copy_from_slice(&crate::f32_to_f16(0.02).to_le_bytes());
        for i in 0..12 {
            block[4 + i] = (i as u8).wrapping_mul(17);
        }
        for (i, byte) in block.iter_mut().enumerate().skip(16) {
            *byte = (i as u8).wrapping_mul(3);
        }
        let x: Vec<f32> = (0..256).map(|i| ((i % 19) as f32) - 8.0).collect();
        let mut act = vec![0u8; Q8_K_BLOCK];
        quantize_row_q8_k(&x, &mut act).unwrap();
        let scalar = q4k_block_ints(&block, &act).unwrap();
        // SAFETY: test chỉ chạy khi CPU có AVX2.
        let simd = unsafe { super::q4k_block_ints(&block, &act) };
        assert_eq!(scalar.0, simd.0);
        assert_eq!(scalar.1, simd.1);
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state >> 33
    }

    fn random_q6_block(state: &mut u64) -> Vec<u8> {
        let mut block = vec![0u8; Q6_K_BLOCK];
        for byte in &mut block[..208] {
            *byte = lcg(state) as u8;
        }
        block[208..210].copy_from_slice(&crate::f32_to_f16(0.003).to_le_bytes());
        block
    }

    #[test]
    fn q6k_avx_lanes_match_scalar() {
        if !avx() {
            return;
        }
        let mut state = 7u64;
        let x: Vec<f32> = (0..QK_K)
            .map(|_| (lcg(&mut state) % 2001) as f32 / 1000.0 - 1.0)
            .collect();
        let mut act = vec![0u8; Q8_K_BLOCK];
        quantize_row_q8_k(&x, &mut act).unwrap();
        for _ in 0..4 {
            let block = random_q6_block(&mut state);
            let scalar = crate::q6k::q6k_block_ints(&block, &act);
            // SAFETY: test chỉ chạy khi CPU có AVX2; khối đủ 210 và 292 byte.
            let simd = unsafe { super::q6k_block_ints(&block, &act) };
            assert_eq!(scalar, simd);
        }
    }

    /// Mọi phần tử ở giá trị lớn nhất: tổng trong i16 không được tràn, và mỗi làn vẫn khớp bản scalar.
    #[test]
    fn extreme_values_do_not_overflow() {
        if !avx() {
            return;
        }
        let mut state = 3u64;
        for q8 in [127u8, 129, 0] {
            let mut act = vec![0u8; Q8_K_BLOCK];
            act[..4].copy_from_slice(&1f32.to_le_bytes());
            act[4..4 + QK_K].fill(q8);
            let sum = (16 * i16::from(q8.cast_signed())).to_le_bytes();
            act[4 + QK_K..].as_chunks_mut::<2>().0.fill(sum);
            for fill in [0u8, 0xff] {
                let q4 = vec![fill; Q4_K_BLOCK];
                let mut q6 = vec![fill; Q6_K_BLOCK];
                for scale in &mut q6[192..208] {
                    *scale = [127u8, 128][(lcg(&mut state) % 2) as usize];
                }
                // SAFETY: test chỉ chạy khi CPU có AVX2; các khối đủ cỡ.
                let simd = unsafe { super::q4k_block_ints(&q4, &act) };
                assert_eq!(q4k_block_ints(&q4, &act).unwrap(), simd, "{q8} {fill}");
                // SAFETY: như trên.
                let simd = unsafe { super::q6k_block_ints(&q6, &act) };
                assert_eq!(crate::q6k::q6k_block_ints(&q6, &act), simd, "{q8} {fill}");
            }
        }
    }

    #[test]
    fn parallel_quantization_matches_one_thread() {
        let x: Vec<f32> = (0..QK_K * 13)
            .map(|i| (i as f32 * 0.7).sin() * 5.0)
            .collect();
        let pool = crate::pool::WorkerPool::new(4);
        let many = pool.install(|| Q8kAct::new_parallel(&x).unwrap());
        assert!(many == Q8kAct::new(&x).unwrap());
        assert!(Q8kAct::new_parallel(&x[1..]).is_err());
    }

    #[test]
    fn q6k_avx_gemv_matches_scalar_on_one_row_and_a_full_split() {
        if !avx() {
            return;
        }
        let mut state = 11u64;
        for &(rows, cols) in &[(1usize, QK_K), (2, QK_K * 2), (1024, QK_K)] {
            let weight: Vec<u8> = (0..rows * cols / QK_K)
                .flat_map(|_| random_q6_block(&mut state))
                .collect();
            let x: Vec<f32> = (0..cols)
                .map(|_| (lcg(&mut state) % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let mut scalar = vec![0f32; rows];
            let mut simd = vec![0f32; rows];
            crate::q6k::gemv_q6_k_llama(&weight, rows, cols, &x, &mut scalar).unwrap();
            let pool = crate::pool::WorkerPool::new(4);
            pool.install(|| {
                let act = Q8kAct::new(&x).unwrap();
                gemv_q8k(GemvDType::Q6K, &weight, rows, cols, &act, &mut simd).unwrap();
            });
            assert_eq!(scalar, simd);
        }
    }

    #[test]
    fn q6k_avx_rejects_a_short_row() {
        if !avx() {
            return;
        }
        let weight = vec![0u8; Q6_K_BLOCK];
        let mut y = [0f32; 2];
        let act = Q8kAct::new(&[0f32; QK_K]).unwrap();
        let err = gemv_q8k(GemvDType::Q6K, &weight, 2, QK_K, &act, &mut y);
        assert!(err.is_err());
    }
}
