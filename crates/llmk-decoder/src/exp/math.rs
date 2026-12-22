pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = exp_neg(-x);
        1.0 / (1.0 + z)
    } else {
        let z = exp_neg(x);
        z / (1.0 + z)
    }
}

/// `exp` f64 làm tròn về f32, cùng bit trên mọi nền và trùng với `flow.ptx`.
/// Windows: `expf` của target windows-gnu đã bằng phép này trên mọi f32 (so hết 2^32 giá trị)
/// nên gọi thẳng cho nhanh. Nền khác: `expf` của glibc lệch 1 ulp ở khoảng 0,7% giá trị.
#[inline]
pub fn exp32(x: f32) -> f32 {
    if cfg!(all(windows, target_env = "gnu")) {
        x.exp()
    } else {
        f64::from(x).exp() as f32
    }
}

/// Như `exp32`, cho `ln`.
#[inline]
pub fn ln32(x: f32) -> f32 {
    if cfg!(all(windows, target_env = "gnu")) {
        x.ln()
    } else {
        f64::from(x).ln() as f32
    }
}

/// `exp32` cho `x <= 0`, trùng bit nhưng nhanh hơn khoảng 4 lần. Tính `exp` f64 bằng đa thức
/// rồi làm tròn. Khi phần bị cắt quá gần điểm giữa hai f32 (sai số đa thức có thể đổi chiều
/// làm tròn) hoặc `x` ngoài khoảng thì gọi `exp32`.
#[inline]
pub fn exp_neg(x: f32) -> f32 {
    if !(x > -87.0 && x <= 0.0) {
        return exp32(x);
    }
    // 1.5 * 2^52: cộng rồi trừ để làm tròn về số nguyên gần nhất.
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    // ln 2 tách hai phần, `n * LN2_HI` chính xác với |n| < 2^11.
    const LN2_HI: f64 = 6.931_471_803_691_238e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    let xd = f64::from(x);
    let n = (xd * std::f64::consts::LOG2_E + SHIFT) - SHIFT;
    let r = (xd - n * LN2_HI) - n * LN2_LO;
    // Taylor bậc 10 trên |r| <= ln2/2: sai số tương đối dưới 3e-13.
    let mut p = 1.0 / 3_628_800.0;
    for c in [
        1.0 / 362_880.0,
        1.0 / 40_320.0,
        1.0 / 5_040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = p * r + c;
    }
    let y = p * f64::from_bits(((1023 + n as i64) as u64) << 52);
    // 29 bit thấp của mantissa f64 bị bỏ khi làm tròn về f32 thường.
    let low = y.to_bits() & 0x1FFF_FFFF;
    if low.wrapping_sub(0x1000_0000 - 4096) <= 8192 {
        return exp32(x);
    }
    y as f32
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { ln32(1.0 + exp32(x)) }
}

pub fn l2_norm(x: &mut [f32], eps: f32) {
    let mut sum_sq = 0.0f32;
    for v in x.iter() {
        sum_sq += v * v;
    }
    let inv = 1.0 / (sum_sq + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    /// Mẫu thưa trên mọi f32 âm; bản quét đủ 2^31 giá trị ở `exp_neg_all_bits`.
    #[test]
    fn exp_neg_matches_exp_sampled() {
        for b in (0x8000_0000u32..=0xFFFF_FFFF).step_by(251) {
            let x = f32::from_bits(b);
            let (a, f) = (super::exp32(x), super::exp_neg(x));
            assert!(
                a.to_bits() == f.to_bits() || (a.is_nan() && f.is_nan()),
                "x={x:e}"
            );
        }
        assert_eq!(super::exp_neg(0.0).to_bits(), 1f32.to_bits());
    }

    #[test]
    #[ignore = "quét hết 2^31 f32 âm, khoảng 10 s trên 16 luồng"]
    fn exp_neg_all_bits() {
        let bad = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|s| {
            for k in 0..16u64 {
                let bad = &bad;
                s.spawn(move || {
                    let lo = 0x8000_0000u64 + (k << 27);
                    for b in lo..lo + (1 << 27) {
                        let x = f32::from_bits(b as u32);
                        let (a, f) = (super::exp32(x), super::exp_neg(x));
                        if a.to_bits() != f.to_bits() && !(a.is_nan() && f.is_nan()) {
                            bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        assert_eq!(bad.into_inner(), 0);
    }
}
