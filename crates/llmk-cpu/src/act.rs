//! Hàm kích hoạt trên cả mảng: sigmoid, silu. AVX2 dùng exp đa thức (Cephes), sai ~1–2 ulp;
//! scalar giữ công thức chia nhánh theo dấu như trước.
//!
//! `expf` của CRT Windows chậm và nhánh theo dấu đoán sai liên tục: một vòng sigmoid 8192
//! phần tử tốn vài trăm µs. Bản vector làm cùng việc trong vài µs.

pub fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// `v[i] = sigmoid(v[i])`.
pub fn sigmoid_inplace(v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::dispatch::use_avx() {
        // SAFETY: `use_avx` đã kiểm AVX2 và FMA.
        unsafe { x86::sigmoid_inplace(v) };
        return;
    }
    for x in v {
        *x = sigmoid_scalar(*x);
    }
}

/// `v[i] = v[i] · sigmoid(v[i])`.
pub fn silu_inplace(v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::dispatch::use_avx() {
        // SAFETY: `use_avx` đã kiểm AVX2 và FMA.
        unsafe { x86::silu_inplace(v) };
        return;
    }
    for x in v {
        *x *= sigmoid_scalar(*x);
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// exp(x) cho 8 làn. Kẹp x vào [-88.38, 88.38]; dưới mức đó cho 0 hoặc gần 0.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub(super) fn exp_ps(x: __m256) -> __m256 {
        // `min_ps`/`max_ps` trả toán hạng thứ hai khi có NaN: để `x` ở đó thì NaN đi tới kết quả.
        let x = _mm256_min_ps(_mm256_set1_ps(88.376_26), x);
        let x = _mm256_max_ps(_mm256_set1_ps(-88.376_26), x);
        let fx = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        );
        // x - fx·ln2, tách ln2 làm hai phần để giữ chính xác.
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.121_944_4e-4), r);
        let mut p = _mm256_set1_ps(1.987_569_1e-4);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.398_199_9e-3));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.333_452e-3));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.166_579_6e-2));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.166_666_65));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
        let r2 = _mm256_mul_ps(r, r);
        p = _mm256_fmadd_ps(p, r2, r);
        p = _mm256_add_ps(p, _mm256_set1_ps(1.0));
        // 2^fx qua bit mũ. fx ∈ [-127, 127]; -127 cho mũ 0, tức kết quả 0.
        let e = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e));
        _mm256_mul_ps(p, pow2)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn sigmoid_ps(x: __m256) -> __m256 {
        let one = _mm256_set1_ps(1.0);
        let z = exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x));
        _mm256_div_ps(one, _mm256_add_ps(one, z))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn sigmoid_inplace(v: &mut [f32]) {
        let (chunks, tail) = v.as_chunks_mut::<8>();
        for c in chunks {
            // SAFETY: `c` đúng 8 f32; loadu/storeu không đòi căn.
            unsafe {
                let x = _mm256_loadu_ps(c.as_ptr());
                _mm256_storeu_ps(c.as_mut_ptr(), sigmoid_ps(x));
            }
        }
        for x in tail {
            *x = super::sigmoid_scalar(*x);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn silu_inplace(v: &mut [f32]) {
        let (chunks, tail) = v.as_chunks_mut::<8>();
        for c in chunks {
            // SAFETY: `c` đúng 8 f32; loadu/storeu không đòi căn.
            unsafe {
                let x = _mm256_loadu_ps(c.as_ptr());
                _mm256_storeu_ps(c.as_mut_ptr(), _mm256_mul_ps(x, sigmoid_ps(x)));
            }
        }
        for x in tail {
            *x *= super::sigmoid_scalar(*x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_sigmoid_matches_scalar() {
        let xs: Vec<f32> = (-4000..4000).map(|i| i as f32 * 0.0271).collect();
        let mut v = xs.clone();
        sigmoid_inplace(&mut v);
        for (x, got) in xs.iter().zip(&v) {
            let want = sigmoid_scalar(*x);
            let err = (got - want).abs();
            assert!(
                err <= 4.0 * f32::EPSILON * want.max(1e-30),
                "x={x} {got} {want}"
            );
        }
    }

    #[test]
    fn vector_silu_matches_scalar_and_extremes() {
        let mut v = vec![
            -200.0f32, -90.0, -20.0, -1.0, 0.0, 1.0, 20.0, 90.0, 200.0, 3.5,
        ];
        let xs = v.clone();
        silu_inplace(&mut v);
        for (x, got) in xs.iter().zip(&v) {
            let want = x * sigmoid_scalar(*x);
            assert!(got.is_finite());
            assert!((got - want).abs() <= 4.0 * f32::EPSILON * want.abs().max(1e-30) + 1e-35);
        }
    }
}
