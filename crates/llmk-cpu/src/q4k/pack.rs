//! Nén FP32 thành khối Q4_K như `make_qkx2_quants` của ggml, không dùng ma trận tầm quan trọng.

use super::*;
use crate::f32_to_f16;

type Group = [f32; 32];

/// Mã 0..=15 gần nhất của từng số khi `x = code / inv + min`.
fn codes(x: &Group, inv: f32, min: f32) -> Group {
    x.map(|v| (inv * (v - min)).round_ties_even().clamp(0., 15.))
}

/// `(bước, -min)` của nhóm 32 số: dò 21 bước, mỗi bước giải bình phương tối thiểu có trọng số.
fn fit(x: &Group) -> (f32, f32) {
    let mean = (x.iter().map(|v| v * v).sum::<f32>() / 32.).sqrt();
    let weight = x.map(|v| mean + v.abs());
    let low = x.iter().copied().fold(0f32, f32::min);
    let high = x.iter().copied().fold(f32::MIN, f32::max);
    if high <= low {
        return (0., -low);
    }
    let loss = |step: f32, min: f32, code: &Group| {
        let mut sum = 0f32;
        for ((x, code), w) in x.iter().zip(code).zip(&weight) {
            let d = step * code + min - x;
            sum += w * d * d;
        }
        sum
    };
    let all: f32 = weight.iter().sum();
    let sum_x: f32 = weight.iter().zip(x).map(|(w, x)| w * x).sum();
    let (mut step, mut min) = ((high - low) / 15., low);
    let mut best = loss(step, min, &codes(x, 1. / step, min));
    for k in 0..=20 {
        let code = codes(x, (14. + 0.1 * k as f32) / (high - low), low);
        let (mut sum, mut square, mut cross) = (0f32, 0f32, 0f32);
        for ((x, code), w) in x.iter().zip(&code).zip(&weight) {
            sum += w * code;
            square += w * code * code;
            cross += w * code * x;
        }
        let det = all * square - sum * sum;
        if det <= 0. {
            continue;
        }
        let mut try_step = (all * cross - sum_x * sum) / det;
        let mut try_min = (square * sum_x - sum * cross) / det;
        // Định dạng chỉ trừ đi được, nên min dương thì về 0.
        if try_min > 0. {
            try_min = 0.;
            try_step = cross / square;
        }
        let err = loss(try_step, try_min, &code);
        if err < best {
            (best, step, min) = (err, try_step, try_min);
        }
    }
    (step, -min)
}

/// Nén 256 số thành một khối. Mọi số phải hữu hạn, không thì trả lỗi.
pub fn pack_block_q4_k(x: &[f32; QK_K], out: &mut [u8; BLOCK_BYTES]) -> Result<(), GemvError> {
    if !x.iter().all(|v| v.is_finite()) {
        return Err(GemvError::Shape);
    }
    let groups = x.as_chunks::<32>().0;
    let fits: [(f32, f32); 8] = std::array::from_fn(|g| fit(&groups[g]));
    let top = fits
        .iter()
        .fold((0f32, 0f32), |a, f| (a.0.max(f.0), a.1.max(f.1)));
    let level = |v: f32, top: f32| match top > 0. {
        true => (63. / top * v).round_ties_even().clamp(0., 63.) as u8,
        false => 0,
    };
    let half = [f32_to_f16(top.0 / 63.), f32_to_f16(top.1 / 63.)];
    let [d, dmin] = half.map(f16_to_f32);
    out.fill(0);
    out[..2].copy_from_slice(&half[0].to_le_bytes());
    out[2..4].copy_from_slice(&half[1].to_le_bytes());
    let (head, body) = out[4..].split_at_mut(12);
    for (g, (x, fit)) in groups.iter().zip(fits).enumerate() {
        let (scale, min) = (level(fit.0, top.0), level(fit.1, top.1));
        if g < 4 {
            head[g] |= scale;
            head[g + 4] |= min;
        } else {
            head[g + 4] |= (scale & 15) | (min & 15) << 4;
            head[g - 4] |= (scale >> 4) << 6;
            head[g] |= (min >> 4) << 6;
        }
        let step = d * f32::from(scale);
        if step == 0. {
            continue;
        }
        for (byte, x) in body[g / 2 * 32..][..32].iter_mut().zip(x) {
            let code = ((x + dmin * f32::from(min)) / step).round_ties_even();
            *byte |= (code.clamp(0., 15.) as u8) << (4 * (g % 2));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn back(x: &[f32; QK_K]) -> [f32; QK_K] {
        let (mut block, mut y) = ([0u8; BLOCK_BYTES], [0f32; QK_K]);
        pack_block_q4_k(x, &mut block).unwrap();
        dequant_block_q4_k(&block, &mut y).unwrap();
        y
    }

    #[test]
    fn a_block_already_on_the_grid_comes_back_exactly() {
        // Mỗi nhóm dùng đủ mã 0 và 15, hệ số và mức thấp nhất khác nhau giữa các nhóm.
        let mut block = [0u8; BLOCK_BYTES];
        block[..2].copy_from_slice(&f32_to_f16(1. / 1024.).to_le_bytes());
        block[2..4].copy_from_slice(&f32_to_f16(7. / 1024.).to_le_bytes());
        let scale = [63u8, 40, 17, 50, 33, 61, 22, 48];
        for (g, &s) in scale.iter().enumerate() {
            if g < 4 {
                block[4 + g] |= s;
                block[8 + g] |= s;
            } else {
                block[8 + g] |= (s & 15) | (s & 15) << 4;
                block[g] |= (s >> 4) << 6;
                block[4 + g] |= (s >> 4) << 6;
            }
        }
        for (i, byte) in block[16..].iter_mut().enumerate() {
            let code = (i % 32 % 16) as u8;
            *byte = code | (15 - code) << 4;
        }
        let mut x = [0f32; QK_K];
        dequant_block_q4_k(&block, &mut x).unwrap();
        for (x, y) in x.iter().zip(back(&x)) {
            assert!((x - y).abs() < 1e-6, "{x} {y}");
        }
    }

    #[test]
    fn smooth_weights_keep_a_small_error() {
        let x: [f32; QK_K] = std::array::from_fn(|i| {
            let i = i as f32;
            0.01 * ((i * 1.7).sin() + (i * 0.61 + 1.).sin() + (i * 2.9 + 2.).sin())
        });
        let all: f32 = x.iter().map(|v| v * v).sum();
        for k in [1f32, -64.] {
            let y = back(&x.map(|v| v * k));
            let err: f32 = x.iter().zip(y).map(|(x, y)| (x * k - y).powi(2)).sum();
            assert!(err / (all * k * k) < 0.006, "{}", err / (all * k * k));
        }
    }

    #[test]
    fn edge_blocks_are_safe() {
        assert_eq!(back(&[0.; QK_K]), [0.; QK_K]);
        assert_eq!(back(&[1e-30; QK_K]), [0.; QK_K]);
        let mut x = [0.5f32; QK_K];
        x[32..64].fill(0.);
        x[64..96].fill(-0.5);
        let y = back(&x);
        assert_eq!(y[32..64], [0.; 32]);
        assert!(x.iter().zip(y).all(|(x, y)| (x - y).abs() < 0.01));
        x[7] = f32::NAN;
        assert!(pack_block_q4_k(&x, &mut [0; BLOCK_BYTES]).is_err());
    }
}
