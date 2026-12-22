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

#[cfg(test)]
mod tests {
    use super::*;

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
