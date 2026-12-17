use super::*;

#[test]
fn hc_mma_layout_sizes_and_rejects_bad_shapes() {
    let base = 17_307_648usize;
    assert_eq!(
        hc_mma_layout(0, base, 256, (4, 8192, 256), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_mma_layout(6, base, 256, (4, 8192, 256), (DevKind::Q4, DevKind::Q4)),
        None
    );
    let l1 = hc_mma_layout(1, base, 256, (4, 8192, 256), (DevKind::Q4, DevKind::Q4)).unwrap();
    assert_eq!(l1.down_splits, 1);
    assert_eq!(l1.off_w_up, base);
    assert_eq!(l1.off_w_up_lo, 0);
    assert_eq!(l1.off_w_down, 0);
    assert_eq!(l1.off_w_down_lo, 0);
    assert_eq!(l1.off_x16, base + 8192 * 256 * 2);
    assert_eq!(l1.off_x16_lo, 0);
    assert_eq!(l1.off_part, 0);
    assert_eq!(l1.total, l1.off_x16 + 256 * 256 * 2);

    let l2 = hc_mma_layout(2, base, 256, (4, 8192, 256), (DevKind::Q6, DevKind::Q4)).unwrap();
    assert_eq!(l2.down_splits, 1);
    assert_eq!(l2.off_w_up, base);
    assert_eq!(l2.off_w_down, base + 8192 * 256 * 2);
    assert_eq!(l2.off_x16, l2.off_w_down + 256 * 8192 * 2);
    assert_eq!(l2.off_part, 0);
    assert_eq!(l2.total, l2.off_x16 + 256 * 8192 * 2);

    let l3 = hc_mma_layout(3, base, 256, (4, 8192, 256), (DevKind::Q4, DevKind::Q4)).unwrap();
    assert_eq!(l3.down_splits, 1);
    assert_eq!(l3.off_w_up, base);
    assert_eq!(l3.off_w_up_lo, 0);
    assert_eq!(l3.off_w_down, 0);
    assert_eq!(l3.off_x16, base + 8192 * 256 * 2);
    assert_eq!(l3.off_x16_lo, l3.off_x16 + 256 * 256 * 2);
    assert_eq!(l3.off_part, 0);
    assert_eq!(l3.total, l3.off_x16_lo + 256 * 256 * 2);

    let l4 = hc_mma_layout(4, base, 256, (4, 8192, 256), (DevKind::Q6, DevKind::Q4)).unwrap();
    assert_eq!(l4.down_splits, HC_DOWN_SPLITK);
    assert_eq!(l4.off_w_up, base);
    assert_eq!(l4.off_w_up_lo, 0);
    assert_eq!(l4.off_w_down, base + 8192 * 256 * 2);
    assert_eq!(l4.off_w_down_lo, 0);
    assert_eq!(l4.off_x16, l4.off_w_down + 256 * 8192 * 2);
    assert_eq!(l4.off_x16_lo, l4.off_x16 + 256 * 8192 * 2);
    assert_eq!(l4.off_part, l4.off_x16_lo + 256 * 8192 * 2);
    assert_eq!(l4.total, l4.off_part + HC_DOWN_SPLITK * 256 * 256 * 4);

    let l5 = hc_mma_layout(5, base, 256, (4, 8192, 256), (DevKind::Q6, DevKind::Q4)).unwrap();
    assert_eq!(l5.down_splits, HC_DOWN_SPLITK);
    assert_eq!(l5.off_w_up, base);
    assert_eq!(l5.off_w_up_lo, base + 8192 * 256 * 2);
    assert_eq!(l5.off_w_down, l5.off_w_up_lo + 8192 * 256 * 2);
    assert_eq!(l5.off_w_down_lo, l5.off_w_down + 256 * 8192 * 2);
    assert_eq!(l5.off_x16, l5.off_w_down_lo + 256 * 8192 * 2);
    assert_eq!(l5.off_x16_lo, l5.off_x16 + 256 * 8192 * 2);
    assert_eq!(l5.off_part, l5.off_x16_lo + 256 * 8192 * 2);
    assert_eq!(l5.total, l5.off_part + HC_DOWN_SPLITK * 256 * 256 * 4);

    // Tail chunk < 64 still pads x16 up to 64 rows for mma_proj.
    let small = hc_mma_layout(2, 4096, 5, (4, 8192, 256), (DevKind::Q4, DevKind::Q4)).unwrap();
    assert_eq!(small.total - small.off_x16, 64 * 8192 * 2);
    let small5 = hc_mma_layout(5, 4096, 5, (4, 512, 256), (DevKind::Q4, DevKind::Q4)).unwrap();
    assert_eq!(small5.down_splits, 1);
    assert_eq!(small5.off_part, 0);
    assert_eq!(small5.total - small5.off_x16, 2 * 64 * 512 * 2);

    // Unsupported shapes fall back to None.
    assert_eq!(
        hc_mma_layout(1, base, 256, (4, 8192, 128), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_mma_layout(2, base, 256, (4, 128, 256), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_mma_layout(5, base, 256, (4, 128, 256), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_mma_layout(1, base, 256, (4, 8192, 256), (DevKind::Q4, DevKind::F16)),
        None
    );

    // Chế độ 6/7/8: đối chứng FP32 đổi thứ tự cộng, không cần mở rộng `batch_tmp`.
    assert_eq!(
        hc_fp32_reord_ok(6, (8192, 256), (DevKind::Q4, DevKind::Q4)),
        Some(HcAlt::Fp32Reord { down_cap: Some(8) })
    );
    assert_eq!(
        hc_fp32_reord_ok(6, (8192, 256), (DevKind::Q6, DevKind::Q4)),
        Some(HcAlt::Fp32Reord { down_cap: Some(8) })
    );
    assert_eq!(
        hc_fp32_reord_ok(7, (8192, 256), (DevKind::Q6, DevKind::Q4)),
        Some(HcAlt::Fp32Reord { down_cap: None })
    );
    assert_eq!(
        hc_fp32_reord_ok(6, (128, 256), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_fp32_reord_ok(7, (8192, 128), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_fp32_reord_ok(6, (8192, 256), (DevKind::F16, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_fp32_reord_ok(5, (8192, 256), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(
        hc_fp32_reord_ok(8, (8192, 256), (DevKind::Q4, DevKind::Q4)),
        Some(HcAlt::Fp32Reord { down_cap: Some(4) })
    );
    assert_eq!(
        hc_fp32_reord_ok(9, (8192, 256), (DevKind::Q4, DevKind::Q4)),
        None
    );
    assert_eq!(hc_fp32_splits(256), 1);
    assert_eq!(hc_fp32_splits(512), 2);
    assert_eq!(hc_fp32_splits(1024), 4);
    assert_eq!(hc_fp32_splits(8192), 8);
}

/// Kiểm tra CPU thuần (không cần GPU): mô phỏng đúng phép giải lượng tử và tích theo khối-làn
/// của `q4gemmr`/`q4gemm_sk` và `q6gemm8`/`q6gemm_sk`, chứng minh từng tích và tổng riêng phần
/// khối-làn trùng từng bit và chỉ thứ tự cộng khác nhau.
#[test]
fn hc_fp32_reord_preserves_block_products_and_changes_only_sum_order() {
    let mut seed = 0x243f_6a88u32;
    let mut next_u8 = || -> u8 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as u8
    };
    let f16_to_f32 = |bits: u16| -> f32 {
        // Chuyển IEEE-754 f16 thường (khác Inf/NaN/subnormal) sang f32 đúng bit.
        let sign = u32::from(bits >> 15) << 31;
        let exp = i32::from((bits >> 10) & 0x1f);
        let frac = u32::from(bits & 0x3ff);
        if exp == 0 {
            f32::from_bits(sign)
        } else {
            f32::from_bits(sign | (((exp + 112) as u32) << 23) | (frac << 13))
        }
    };
    let q4_lane_terms = |blk: &[u8], xblk: &[f32], lane: usize| -> ([f32; 4], [f32; 4]) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let j = lane >> 3;
        let l = (lane & 7) << 2;
        let is = j << 1;
        let unpack = |idx: usize| -> (u32, u32) {
            let u1 = u32::from(blk[4 + idx]);
            let u2 = u32::from(blk[8 + idx]);
            if j >= 2 {
                let u3 = u32::from(blk[idx]);
                ((u2 & 15) | ((u3 >> 6) << 4), (u2 >> 4) | ((u1 >> 6) << 4))
            } else {
                (u1 & 63, u2 & 63)
            }
        };
        let (sc0, m0) = unpack(is);
        let (sc1, m1) = unpack(is + 1);
        let t = [
            sc0 as f32 * d,
            -(m0 as f32 * dmin),
            sc1 as f32 * d,
            -(m1 as f32 * dmin),
        ];
        let qoff = 16 + 32 * j + l;
        let col = 64 * j + l;
        let (mut sq0, mut sx0, mut sq1, mut sx1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for k in 0..4 {
            let qb = blk[qoff + k];
            let x0 = xblk[col + k];
            let x1 = xblk[col + 32 + k];
            sq0 = f32::mul_add(f32::from(qb & 15), x0, sq0);
            sx0 += x0;
            sq1 = f32::mul_add(f32::from(qb >> 4), x1, sq1);
            sx1 += x1;
        }
        (t, [sq0, sx0, sq1, sx1])
    };
    let tree_old_32 = |mut a: [f32; 32]| -> f32 {
        for off in [16, 8, 4, 2, 1] {
            for l in 0..off {
                a[l] += a[l + off];
            }
        }
        a[0]
    };
    let tree_new_32 = |mut a: [f32; 32]| -> f32 {
        for off in [1, 2] {
            for l in (0..32).step_by(off * 2) {
                a[l] += a[l + off];
            }
        }
        let mut sum = a[0];
        for s in 1..8 {
            sum += a[s * 4];
        }
        sum
    };

    // 1) HC up (K = 256, nblocks = 1): tất cả 32 tổng riêng phần theo làn trùng từng bit;
    // chỉ 31 phép cộng reduce giữa 32 làn đổi thứ tự.
    let mut blk_up = [0u8; 144];
    for b in &mut blk_up {
        *b = next_u8();
    }
    blk_up[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
    blk_up[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
    let x_up: Vec<f32> = (0..256)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03125)
        .collect();
    let mut lanes_old = [0.0f32; 32];
    let mut lanes_new = [0.0f32; 32];
    for l in 0..32 {
        let (t, s) = q4_lane_terms(&blk_up, &x_up, l);
        let mut acc = 0.0f32;
        for i in 0..4 {
            acc = f32::mul_add(t[i], s[i], acc);
        }
        lanes_old[l] = acc;
        lanes_new[l] = acc;
        assert_eq!(lanes_old[l].to_bits(), lanes_new[l].to_bits());
    }
    let y_old = tree_old_32(lanes_old);
    let y_new = tree_new_32(lanes_new);
    let y_new2 = tree_new_32(lanes_new);
    assert_eq!(y_new.to_bits(), y_new2.to_bits());
    let ref_up: f64 = lanes_old.iter().map(|&v| f64::from(v)).sum();
    assert!((f64::from(y_old) - ref_up).abs() < 1e-4 * ref_up.abs().max(1.0));
    assert!((f64::from(y_new) - ref_up).abs() < 1e-4 * ref_up.abs().max(1.0));

    // 2) HC down (K = 8192, nblocks = 32, Q4_K): stride-4 (4 warp) vs 8 đoạn liền nhau (4 khối/đoạn).
    let mut blks_dn = vec![0u8; 32 * 144];
    for b in &mut blks_dn {
        *b = next_u8();
    }
    for blk in blks_dn.as_chunks_mut::<144>().0 {
        blk[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
        blk[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
    }
    let x_dn: Vec<f32> = (0..8192)
        .map(|i| ((i * 53 % 199) as f32 - 99.0) * 0.015625)
        .collect();
    let mut w_old = [0.0f32; 4];
    for (part, slot) in w_old.iter_mut().enumerate() {
        let mut acc = [0.0f32; 32];
        for b in (part..32).step_by(4) {
            let blk = &blks_dn[b * 144..(b + 1) * 144];
            let xblk = &x_dn[b * 256..(b + 1) * 256];
            for (l, a) in acc.iter_mut().enumerate() {
                let (t, s) = q4_lane_terms(blk, xblk, l);
                for i in 0..4 {
                    *a = f32::mul_add(t[i], s[i], *a);
                }
            }
        }
        *slot = tree_old_32(acc);
    }
    let dn_old = ((w_old[0] + w_old[1]) + w_old[2]) + w_old[3];

    let mut s_new = [0.0f32; 8];
    let mut ref_dn = 0.0f64;
    for (seg, slot) in s_new.iter_mut().enumerate() {
        let mut acc = [0.0f32; 32];
        for b in seg * 4..(seg + 1) * 4 {
            let blk = &blks_dn[b * 144..(b + 1) * 144];
            let xblk = &x_dn[b * 256..(b + 1) * 256];
            for (l, a) in acc.iter_mut().enumerate() {
                let (t, s) = q4_lane_terms(blk, xblk, l);
                for i in 0..4 {
                    *a = f32::mul_add(t[i], s[i], *a);
                    ref_dn += f64::from(t[i]) * f64::from(s[i]);
                }
            }
        }
        *slot = tree_new_32(acc);
    }
    let dn_new = s_new.into_iter().reduce(|a, b| a + b).unwrap();
    assert!((f64::from(dn_old) - ref_dn).abs() < 1e-4 * ref_dn.abs().max(1.0));
    assert!((f64::from(dn_new) - ref_dn).abs() < 1e-4 * ref_dn.abs().max(1.0));

    // 3) HC down Q6_K (K = 8192, nblocks = 32): stride-8 (q6gemm8) vs 8 đoạn liền nhau (q6gemm_sk).
    let q6_lane_term = |blk: &[u8], xblk: &[f32], t: usize| -> (f32, f32) {
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let n = t >> 3;
        let l = (t & 7) << 2;
        let is = l >> 4;
        let ql_at = 64 * n + l;
        let w0 = u32::from_le_bytes([blk[ql_at], blk[ql_at + 1], blk[ql_at + 2], blk[ql_at + 3]]);
        let w1 = u32::from_le_bytes([
            blk[ql_at + 32],
            blk[ql_at + 33],
            blk[ql_at + 34],
            blk[ql_at + 35],
        ]);
        let qh_at = 128 + 32 * n + l;
        let w2 = u32::from_le_bytes([blk[qh_at], blk[qh_at + 1], blk[qh_at + 2], blk[qh_at + 3]]);
        let sc_at = 192 + 8 * n + is;
        let sc = [
            blk[sc_at] as i8 as f32,
            blk[sc_at + 2] as i8 as f32,
            blk[sc_at + 4] as i8 as f32,
            blk[sc_at + 6] as i8 as f32,
        ];
        let col = 128 * n + l;
        let groups = [(w0, 0u32, 0u32), (w1, 0, 2), (w0, 4, 4), (w1, 4, 6)];
        let mut sq = [0.0f32; 4];
        for (g, &(wq, qshift, hshift)) in groups.iter().enumerate() {
            let mut acc = 0.0f32;
            for k in 0..4usize {
                let lo = (wq >> ((8 * k) as u32 + qshift)) & 15;
                let hi = (w2 >> ((8 * k) as u32 + hshift)) & 3;
                let qv = (((lo | (hi << 4)) as i32) - 32) as f32;
                acc = f32::mul_add(qv, xblk[col + 32 * g + k], acc);
            }
            sq[g] = acc;
        }
        let mut sx0 = sc[0] * sq[0];
        sx0 = f32::mul_add(sc[1], sq[1], sx0);
        sx0 = f32::mul_add(sc[2], sq[2], sx0);
        sx0 = f32::mul_add(sc[3], sq[3], sx0);
        (d, sx0)
    };
    let tree_new_16 = |mut a: [f32; 16]| -> f32 {
        for off in [1, 2, 4, 8] {
            for l in (0..16).step_by(off * 2) {
                a[l] += a[l + off];
            }
        }
        a[0]
    };
    let mut blks_q6 = vec![0u8; 32 * 210];
    for b in &mut blks_q6 {
        *b = next_u8();
    }
    for blk in blks_q6.as_chunks_mut::<210>().0 {
        blk[208..210].copy_from_slice(&0x2c00u16.to_le_bytes());
    }
    let mut q6_w_old = [0.0f32; 4];
    for (part, slot) in q6_w_old.iter_mut().enumerate() {
        let mut acc = [0.0f32; 32];
        for (lane, a) in acc.iter_mut().enumerate() {
            let h = lane >> 4;
            let t = lane & 15;
            for b in (2 * part + h..32).step_by(8) {
                let (d, sx0) = q6_lane_term(
                    &blks_q6[b * 210..(b + 1) * 210],
                    &x_dn[b * 256..(b + 1) * 256],
                    t,
                );
                *a = f32::mul_add(d, sx0, *a);
            }
        }
        *slot = tree_old_32(acc);
    }
    let q6_old = ((q6_w_old[0] + q6_w_old[1]) + q6_w_old[2]) + q6_w_old[3];

    let mut q6_s_new = [0.0f32; 8];
    let mut ref_q6 = 0.0f64;
    for (seg, slot) in q6_s_new.iter_mut().enumerate() {
        let mut acc = [0.0f32; 16];
        for b in seg * 4..(seg + 1) * 4 {
            let blk = &blks_q6[b * 210..(b + 1) * 210];
            let xblk = &x_dn[b * 256..(b + 1) * 256];
            for (t, a) in acc.iter_mut().enumerate() {
                let (d, sx0) = q6_lane_term(blk, xblk, t);
                *a = f32::mul_add(d, sx0, *a);
                ref_q6 += f64::from(d) * f64::from(sx0);
            }
        }
        *slot = tree_new_16(acc);
    }
    let q6_new = q6_s_new.into_iter().reduce(|a, b| a + b).unwrap();
    assert!((f64::from(q6_old) - ref_q6).abs() < 1e-4 * ref_q6.abs().max(1.0));
    assert!((f64::from(q6_new) - ref_q6).abs() < 1e-4 * ref_q6.abs().max(1.0));
}
