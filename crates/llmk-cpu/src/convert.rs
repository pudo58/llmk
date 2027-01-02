use std::mem::MaybeUninit;

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        let mag = (man as f32) * 2f32.powi(-24);
        return if sign == 0 { mag } else { -mag };
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Làm tròn f32 về f16 IEEE, cùng hướng `GGML_FP32_TO_FP16`. Riêng số dưới chuẩn (subnormal)
/// đứng đúng giữa hai giá trị thì làm tròn lên, khác `vcvtps2ph` (về số chẵn). Giữ như vậy:
/// thang của activation Q8_0 đi qua đây, đổi cách làm tròn là đổi logits.
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut mantissa = bits & 0x007f_ffff;
    let exp = ((bits >> 23) & 0xff) as i32;
    if exp == 0xff {
        let nan_bit = if mantissa == 0 { 0 } else { 0x200 };
        return sign | 0x7c00 | nan_bit;
    }
    let mut exp16 = exp - 127 + 15;
    if exp16 >= 0x1f {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        mantissa |= 0x0080_0000;
        let shift = (1 - exp16) as u32;
        let half = 1u32 << (shift + 12);
        let rounded = (mantissa + half) >> (shift + 13);
        return sign | (rounded as u16);
    }
    let round_bits = mantissa & 0x1fff;
    mantissa >>= 13;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (mantissa & 1) == 1) {
        mantissa += 1;
    }
    if mantissa == 0x400 {
        mantissa = 0;
        exp16 += 1;
        if exp16 >= 0x1f {
            return sign | 0x7c00;
        }
    }
    sign | ((exp16 as u16) << 10) | (mantissa as u16)
}

/// Nối `src` (f16) vào `dst`, đúng từng giá trị.
pub fn widen_half(src: &[u16], dst: &mut Vec<f32>) {
    // Mỗi phần 64 nghìn giá trị một luồng. Vùng mới của `dst` thường chưa chạm lần nào, nên phần lớn thời
    // gian là hệ điều hành cấp trang: chia luồng cũng chia việc đó.
    const PART: usize = 1 << 16;
    dst.reserve(src.len());
    let out = dst.spare_capacity_mut()[..src.len()].as_mut_ptr() as usize;
    crate::parallel_for(src.len().div_ceil(PART), &|from, to| {
        let (from, to) = (from * PART, (to * PART).min(src.len()));
        // SAFETY: các phần không chồng nhau, nằm trong chỗ vừa chừa.
        let out = unsafe {
            std::slice::from_raw_parts_mut((out as *mut MaybeUninit<f32>).add(from), to - from)
        };
        widen_part(&src[from..to], out);
    });
    // SAFETY: mọi phần đã ghi đủ `src.len()` giá trị.
    unsafe { dst.set_len(dst.len() + src.len()) };
}

/// Ghi mọi ô của `out` (dài bằng `src`).
fn widen_part(src: &[u16], out: &mut [MaybeUninit<f32>]) {
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: vừa kiểm F16C và AVX.
        done = unsafe { half::widen(src, out) };
    }
    for (x, y) in src[done..].iter().zip(&mut out[done..]) {
        y.write(f16_to_f32(*x));
    }
}

/// Làm tròn `src` về f16 như card (`cvt.rn`), cùng một cách ở mọi vị trí của mảng. CPU không có F16C thì
/// cả mảng theo `f32_to_f16`.
pub fn narrow_half(src: &[f32]) -> Vec<u16> {
    let mut out = vec![0u16; src.len()];
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("f16c") && std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: vừa kiểm F16C và AVX.
        done = unsafe { half::narrow(src, &mut out) };
        let rest = src.len() - done;
        if rest > 0 {
            // Phần lẻ cũng qua F16C: `f32_to_f16` làm tròn số dưới chuẩn theo hướng khác.
            let (mut wide, mut half) = ([0f32; 8], [0u16; 8]);
            wide[..rest].copy_from_slice(&src[done..]);
            // SAFETY: như trên.
            unsafe { half::narrow(&wide, &mut half) };
            out[done..].copy_from_slice(&half[..rest]);
            done = src.len();
        }
    }
    for (x, y) in src[done..].iter().zip(&mut out[done..]) {
        *y = f32_to_f16(*x);
    }
    out
}

/// Tám giá trị một lần. Trả số phần tử đã đổi; phần lẻ để nơi gọi làm.
#[cfg(target_arch = "x86_64")]
mod half {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    #[target_feature(enable = "avx,f16c")]
    pub(super) unsafe fn widen(src: &[u16], dst: &mut [MaybeUninit<f32>]) -> usize {
        let (from, _) = src.as_chunks::<8>();
        let (to, _) = dst.as_chunks_mut::<8>();
        for (x, y) in from.iter().zip(to) {
            // SAFETY: hai mảng tám phần tử, không cần căn.
            unsafe {
                _mm256_storeu_ps(
                    y.as_mut_ptr().cast(),
                    _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().cast())),
                )
            };
        }
        from.len() * 8
    }

    #[target_feature(enable = "avx,f16c")]
    pub(super) unsafe fn narrow(src: &[f32], dst: &mut [u16]) -> usize {
        let (from, _) = src.as_chunks::<8>();
        let (to, _) = dst.as_chunks_mut::<8>();
        for (x, y) in from.iter().zip(to) {
            // SAFETY: như trên.
            unsafe {
                let half =
                    _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(_mm256_loadu_ps(x.as_ptr()));
                _mm_storeu_si128(y.as_mut_ptr().cast(), half);
            }
        }
        from.len() * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_slices_round_trip_every_finite_value() {
        let all: Vec<u16> = (0..=u16::MAX).filter(|h| (h >> 10) & 0x1f != 31).collect();
        let mut wide = vec![7.0];
        widen_half(&all, &mut wide);
        assert_eq!(wide[0], 7.0);
        for (h, w) in all.iter().zip(&wide[1..]) {
            assert_eq!(w.to_bits(), f16_to_f32(*h).to_bits());
        }
        assert_eq!(narrow_half(&wide[1..]), all);
        // Giữa hai giá trị thì về số chẵn.
        assert_eq!(narrow_half(&[1.0 + 2f32.powi(-11); 9]), [0x3c00; 9]);
    }

    /// Phần lẻ của mảng làm tròn như phần đi theo từng tám giá trị.
    #[test]
    fn the_tail_of_a_slice_rounds_like_its_head() {
        for tie in [2f32.powi(-25), 5.0 * 2f32.powi(-25), -(2f32.powi(-25))] {
            let got = narrow_half(&[tie; 9]);
            assert!(got.iter().all(|&h| h == got[0]), "{tie:e}: {got:?}");
            assert_eq!(narrow_half(&[tie; 3]), got[..3]);
        }
    }

    #[test]
    fn subnormal_ties_round_up() {
        assert_eq!(f32_to_f16(2f32.powi(-25)), 1);
        assert_eq!(f32_to_f16(5.0 * 2f32.powi(-25)), 3);
        assert_eq!(f32_to_f16(-(2f32.powi(-25))), 0x8001);
    }

    #[test]
    fn f16_roundtrip_one_and_zero() {
        assert_eq!(f32_to_f16(0.0), 0);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f16_to_f32(f32_to_f16(1.0)), 1.0);
        assert_eq!(f16_to_f32(f32_to_f16(-2.0)), -2.0);
    }
}
