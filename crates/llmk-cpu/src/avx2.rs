//! AVX2 + FMA. Chỉ gọi sau `is_x86_feature_detected`.
//! Tích nguyên Q8_0 và Q4_K khớp scalar; scale f32 dùng FMA.

use std::arch::x86_64::*;

use super::convert::f16_to_f32;
use super::gemv::GemvError;
use super::pool::{self, F32Ptr, RowPtr, SrcPtr};
use super::q4k::dequant_block_q4_k;
use super::quant::{self, Q4_K_BLOCK, Q8_0_BLOCK, Q8_K_BLOCK, QK8_0, QK_K};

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

/// SAFETY: caller đã kiểm AVX2. Khối đúng kích thước.
#[target_feature(enable = "avx2")]
pub unsafe fn q4k_block_ints(q4_block: &[u8], q8_block: &[u8]) -> ([i32; 8], i32) {
    let mut scales12 = [0u8; 12];
    scales12.copy_from_slice(&q4_block[4..16]);
    let q4 = &q4_block[16..144];
    let q8 = &q8_block[4..4 + QK_K];
    let bsums = &q8_block[4 + QK_K..];
    let (scales, mins) = unpack_scales(&scales12);
    let mut aux8 = [0i8; QK_K];
    let mut a_off = 0;
    let mut q_off = 0;
    for _ in 0..(QK_K / 64) {
        for l in 0..32 {
            aux8[a_off + l] = (q4[q_off + l] & 0xF) as i8;
        }
        a_off += 32;
        for l in 0..32 {
            aux8[a_off + l] = (q4[q_off + l] >> 4) as i8;
        }
        a_off += 32;
        q_off += 32;
    }
    let mut sum_min = 0i32;
    for j in 0..(QK_K / 16) {
        let mut buf = [0u8; 2];
        buf.copy_from_slice(&bsums[j * 2..j * 2 + 2]);
        sum_min += i32::from(i16::from_le_bytes(buf)) * i32::from(mins[j / 2]);
    }
    // SAFETY: mỗi nhóm 8 byte nằm trong `q8` và `aux8`.
    let acc = unsafe {
        let mut acc = _mm256_setzero_si256();
        let mut elem = 0usize;
        for scale in scales {
            let scale_v = _mm256_set1_epi32(i32::from(scale));
            for _ in 0..4 {
                let qv = _mm256_cvtepi8_epi32(_mm_loadl_epi64(q8.as_ptr().add(elem).cast()));
                let av = _mm256_cvtepi8_epi32(_mm_loadl_epi64(aux8.as_ptr().add(elem).cast()));
                let prod = _mm256_mullo_epi32(qv, av);
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(prod, scale_v));
                elem += 8;
            }
        }
        acc
    };
    let mut aux32 = [0i32; 8];
    // SAFETY: `aux32` đủ 8 i32.
    unsafe { _mm256_storeu_si256(aux32.as_mut_ptr().cast(), acc) };
    (aux32, sum_min)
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
    if weight.len() != rows * row_bytes {
        return Err(GemvError::Shape);
    }
    let mut act = vec![0u8; x.len() / QK8_0 * Q8_0_BLOCK];
    quant::quantize_row_q8_0(x, &mut act)?;
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let weight_ptr = SrcPtr::new(weight.as_ptr());
    pool::map_rows(rows, &|start, end| {
        for row in start..end {
            // SAFETY: hàng `row` không chồng luồng khác; buffer sống đến hết `map_rows`.
            let acc = unsafe {
                let w = std::slice::from_raw_parts(weight_ptr.get().add(row * row_bytes), row_bytes);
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

/// SAFETY: caller đã kiểm AVX2+FMA và shape.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn gemv_q4_k_llama(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if !cols.is_multiple_of(QK_K) || x.len() != cols || y.len() != rows {
        return Err(GemvError::Shape);
    }
    let row_bytes = cols / QK_K * Q4_K_BLOCK;
    if weight.len() != rows * row_bytes {
        return Err(GemvError::Shape);
    }
    let mut act = vec![0u8; x.len() / QK_K * Q8_K_BLOCK];
    quant::quantize_row_q8_k(x, &mut act)?;
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let weight_ptr = SrcPtr::new(weight.as_ptr());
    pool::map_rows(rows, &|start, end| {
        for row in start..end {
            // SAFETY: hàng không chồng; weight và act sống đến hết vòng.
            let acc = unsafe {
                let w = std::slice::from_raw_parts(weight_ptr.get().add(row * row_bytes), row_bytes);
                dot_q4_k_row(w, &act)
            };
            // SAFETY: `y` dài `rows`; mỗi hàng do đúng một luồng ghi; `map_rows` join trước khi trả.
            unsafe { y_ptr.get().add(row).write(acc) };
        }
    });
    Ok(())
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_row(weight: &[u8], act: &[u8]) -> f32 {
    let mut sums = _mm256_setzero_ps();
    let mut sumf = 0f32;
    for (wb, ab) in weight
        .as_chunks::<Q4_K_BLOCK>()
        .0
        .iter()
        .zip(act.as_chunks::<Q8_K_BLOCK>().0)
    {
        // SAFETY: khối đúng 144 và 292 byte.
        let (aux32, sum_min) = unsafe { q4k_block_ints(wb, ab) };
        let mut d_bytes = [0u8; 4];
        d_bytes.copy_from_slice(&ab[0..4]);
        let yd = f32::from_le_bytes(d_bytes);
        let d = f16_at(wb) * yd;
        let dmin = f16_at(&wb[2..]) * yd;
        // SAFETY: `aux32` đúng 8 i32 = 32 byte; loadu không đòi căn; AVX2+FMA bật ở hàm này.
        unsafe {
            let aux_f = _mm256_cvtepi32_ps(_mm256_loadu_si256(aux32.as_ptr().cast()));
            sums = _mm256_fmadd_ps(_mm256_set1_ps(d), aux_f, sums);
        }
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
    if weight.len() != rows * row_bytes {
        return Err(GemvError::Shape);
    }
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let weight_ptr = SrcPtr::new(weight.as_ptr());
    let x_ptr = F32Ptr::new(x.as_ptr());
    pool::map_rows(rows, &|start, end| {
        for row in start..end {
            // SAFETY: hàng không chồng.
            let acc = unsafe {
                let w = std::slice::from_raw_parts(weight_ptr.get().add(row * row_bytes), row_bytes);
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
    assert!(qs.len() >= QK8_0 && x.len() >= QK8_0, "khối Q8_0 thiếu phần tử");
    let mut acc = _mm256_setzero_ps();
    for lane in 0..4 {
        let qtmp = &qs[lane * 8..lane * 8 + 8];
        // SAFETY: `qtmp` đủ 8 byte cho loadl; `x` có ≥ 32 phần tử (assert trên) nên đọc 8 f32
        // từ `lane * 8` không vượt; AVX2+FMA bật ở hàm này.
        unsafe {
            let qv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(qtmp.as_ptr().cast())));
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
    if weight.len() != rows * row_bytes {
        return Err(GemvError::Shape);
    }
    let y_ptr = RowPtr::new(y.as_mut_ptr());
    let weight_ptr = SrcPtr::new(weight.as_ptr());
    let x_ptr = F32Ptr::new(x.as_ptr());
    pool::map_rows(rows, &|start, end| {
        for row in start..end {
            // SAFETY: shape đã kiểm nên hàng `row` và từng khối `x` nằm trong buffer, sống tới khi
            // `map_rows` trả; `dot_f32_256` cần AVX2+FMA, đã kiểm trước khi vào hàm này.
            let acc = unsafe {
                let w = std::slice::from_raw_parts(weight_ptr.get().add(row * row_bytes), row_bytes);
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

    fn avx() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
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
}
