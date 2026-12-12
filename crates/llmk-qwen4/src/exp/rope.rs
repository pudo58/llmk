/// IMRoPE của ggml tại `GGML_ROPE_TYPE_IMROPE`: neoX trên `rope_dim` chiều đầu.
/// Với văn bản bốn vị trí section bằng nhau, góc trùng RoPE thường.
pub fn imrope(x: &mut [f32], pos: u32, rope_dim: usize, freq_base: f32, sections: [i32; 4]) {
    let table = imrope_table(x.len(), pos, rope_dim, freq_base, sections);
    imrope_apply(x, &table);
}

/// Xoay `x` bằng bảng `(sin, cos)` của `imrope_table` (cùng phép tính như `imrope`).
pub fn imrope_apply(x: &mut [f32], table: &[(f32, f32)]) {
    let half = table.len();
    if x.len() < 2 * half {
        return;
    }
    for (i, &(sin, cos)) in table.iter().enumerate() {
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * cos - x1 * sin;
        x[i + half] = x0 * sin + x1 * cos;
    }
}

/// Bảng `(sin, cos)` của IMRoPE cho vector dài `len` tại `pos`: chỉ phụ thuộc vị trí và
/// cấu hình, nên mọi head của một lớp dùng chung (L10). Rỗng khi không xoay.
pub fn imrope_table(
    len: usize,
    pos: u32,
    rope_dim: usize,
    freq_base: f32,
    sections: [i32; 4],
) -> Vec<(f32, f32)> {
    let n = rope_dim.min(len);
    if n < 2 || !n.is_multiple_of(2) || freq_base <= 0.0 {
        return Vec::new();
    }
    let half = n / 2;
    let theta_scale = freq_base.powf(-2.0 / n as f32);
    let sect = [
        sections[0].max(0),
        sections[1].max(0),
        sections[2].max(0),
        sections[3].max(0),
    ];
    let sect_dims = sect[0] + sect[1] + sect[2] + sect[3];
    let mut theta = [pos as f32; 4];
    let mut table = Vec::with_capacity(half);
    for i in 0..half {
        let angle = if sect_dims <= 0 {
            theta[0]
        } else {
            theta[imrope_axis((i as i32) % sect_dims, sect)]
        };
        table.push(angle.sin_cos());
        for value in &mut theta {
            *value *= theta_scale;
        }
    }
    table
}

fn imrope_axis(sector: i32, sections: [i32; 4]) -> usize {
    if sector % 3 == 1 && sector < 3 * sections[1] {
        1
    } else if sector % 3 == 2 && sector < 3 * sections[2] {
        2
    } else if sector % 3 == 0 && sector < 3 * sections[0] {
        0
    } else {
        3
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_zero_is_identity() {
        let mut x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let orig = x;
        imrope(&mut x, 0, 4, 10_000.0, [1, 1, 0, 0]);
        assert_eq!(x, orig);
    }

    #[test]
    fn equal_sections_match_plain_neox() {
        let mut a = [0.5, -0.25, 1.5, 0.75, 9.0];
        let mut b = a;
        imrope(&mut a, 3, 4, 1.0e7, [11, 11, 10, 0]);
        imrope(&mut b, 3, 4, 1.0e7, [0, 0, 0, 0]);
        for (u, v) in a.iter().zip(b.iter()) {
            assert!((u - v).abs() < 1e-6, "{u} {v}");
        }
        assert_eq!(a[4], 9.0);
    }
}
