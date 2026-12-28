//! DeltaNet trên card: GDN, tail, dense theo lô, kernel gộp, decode thưa.

use super::*;

#[test]
fn gdn_matches_the_cpu_delta_rule() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let d = 128usize;
    let n_qk = 2usize;
    let n_v = 2usize;
    let wave = |n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|i| ((i % 9) as f32 - 4.0) * scale).collect()
    };
    let q = wave(n_qk * d, 0.02);
    let k = wave(n_qk * d, 0.03);
    let v = wave(n_v * d, 0.04);
    let z = wave(n_v * d, 0.1);
    let g = vec![-0.2f32, -0.05];
    let beta = vec![0.4f32, 0.7];
    let norm = vec![1f32; d];
    let bytes = n_v * d * d * 4;
    let state = dev.alloc_zero(bytes).unwrap();
    let mut cpu_s = vec![0f32; n_v * d * d];
    let mut gpu_o = vec![0f32; n_v * d];
    for _ in 0..2 {
        dev.gdn_heads(&mut GdnLaunch {
            state,
            q: &q,
            k: &k,
            v: &v,
            z: &z,
            g: &g,
            beta: &beta,
            norm: &norm,
            n_qk,
            d,
            eps: 1e-6,
            out: &mut gpu_o,
        })
        .unwrap();
        let mut cpu_o = vec![0f32; n_v * d];
        for h in 0..n_v {
            let qk = h % n_qk;
            crate::exp::gdn(
                &q[qk * d..(qk + 1) * d],
                &k[qk * d..(qk + 1) * d],
                &v[h * d..(h + 1) * d],
                g[h],
                beta[h],
                &mut cpu_s[h * d * d..(h + 1) * d * d],
                &mut cpu_o[h * d..(h + 1) * d],
            );
            let mut normed = vec![0f32; d];
            crate::norm::rms_norm(&cpu_o[h * d..(h + 1) * d], &norm, 1e-6, &mut normed).unwrap();
            for i in 0..d {
                cpu_o[h * d + i] = normed[i] * crate::exp::sigmoid(z[h * d + i]);
            }
        }
        for (i, (want, have)) in cpu_o.iter().zip(&gpu_o).enumerate() {
            let denom = want.abs().max(1e-3);
            assert!(
                (want - have).abs() / denom < 2e-2,
                "gdn [{i}]: {have} khác {want}"
            );
        }
    }
    dev.free_ptr(state);
}

#[test]
fn delta_tail_matches_phase1_phase2_bits() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let (d, n_qk, n_v, k, hidden) = (128usize, 1usize, 2usize, 4usize, 64usize);
    let channels = (2 * n_qk + n_v) * d;
    let qkv_rows = channels + n_v * d;
    let eps = 1e-6f32;
    let wave = |n: usize, m: usize, s: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7 + m) % 13) as f32 - 6.0) * s)
            .collect()
    };
    let upload = |dev: &mut Device, v: &[f32], rows: usize, cols: usize| -> DevMat {
        let ptr = dev.alloc(v.len() * 4).unwrap();
        dev.upload(ptr, f32_bytes(v)).unwrap();
        DevMat {
            ptr,
            rows,
            cols,
            kind: DevKind::F32,
        }
    };
    let qkv = upload(
        &mut dev,
        &wave(qkv_rows * hidden, 1, 0.01),
        qkv_rows,
        hidden,
    );
    let beta = upload(&mut dev, &wave(n_v * 2 * hidden, 2, 0.02), n_v * 2, hidden);
    let proj = upload(&mut dev, &wave(hidden * n_v * d, 3, 0.01), hidden, n_v * d);
    let conv = wave(k * channels, 4, 0.05);
    let conv_ptr = dev.alloc(conv.len() * 4).unwrap();
    dev.upload(conv_ptr, f32_bytes(&conv)).unwrap();
    let norm = vec![1f32; d];
    let state_bytes = n_v * d * d * 4;
    let hist_bytes = k * channels * 4;
    let sa = dev.alloc_zero(state_bytes).unwrap();
    let ha = dev.alloc_zero(hist_bytes).unwrap();
    let sb = dev.alloc_zero(state_bytes).unwrap();
    let hb = dev.alloc_zero(hist_bytes).unwrap();
    let xd = dev.alloc(hidden * 4).unwrap();
    let bad = dev.alloc(n_v * 2 * 4).unwrap();
    let gates = |ba: &[f32]| -> (Vec<f32>, Vec<f32>) {
        let bt = (0..n_v).map(|h| 1.0 / (1.0 + (-ba[h]).exp())).collect();
        let g = (0..n_v)
            .map(|h| -(1.0 + ba[n_v + h].exp()).ln() * 0.5)
            .collect();
        (bt, g)
    };
    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    for step in 0..4 {
        let x = wave(hidden, 5 + step, 0.1);
        // Đường cũ: phase 1 (readback ba) + phase 2.
        let mut ba_a = vec![0f32; n_v * 2];
        dev.delta_phase1(
            qkv, beta, &x, 0, &conv, 0, ha, channels, k, n_qk, d, eps, &mut ba_a, None,
        )
        .unwrap();
        let (bt, g) = gates(&ba_a);
        let mut ya = vec![0f32; hidden];
        dev.delta_phase2(proj, sa, n_qk, n_v, d, eps, &norm, &g, &bt, Some(&mut ya))
            .unwrap();
        // Đường M4: ba trên card (lượt 1), rồi delta_tail (lượt 2) không readback.
        dev.upload(xd, f32_bytes(&x)).unwrap();
        dev.gemv_dev(beta, xd, bad).unwrap();
        let mut ba_b = vec![0f32; n_v * 2];
        dev.read_f32(bad, &mut ba_b).unwrap();
        assert_eq!(bits(&ba_a), bits(&ba_b), "ba lệch ở bước {step}");
        let (bt, g) = gates(&ba_b);
        let yp = dev
            .delta_tail(
                qkv, xd, conv_ptr, hb, channels, k, n_qk, d, eps, proj, sb, n_v, &norm, &g, &bt, 0,
            )
            .unwrap();
        let mut yb = vec![0f32; hidden];
        dev.read_f32(yp, &mut yb).unwrap();
        assert!(ya.iter().any(|v| *v != 0.0), "đầu ra toàn 0 ở bước {step}");
        assert_eq!(bits(&ya), bits(&yb), "delta_tail lệch bit ở bước {step}");
    }
    for ptr in [
        qkv.ptr, beta.ptr, proj.ptr, conv_ptr, sa, ha, sb, hb, xd, bad,
    ] {
        dev.free_ptr(ptr);
    }
}

#[test]
fn dense_tiles_match_f32_with_strided_tail() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let (m, n, k, s) = (67usize, 512usize, 256usize, 260usize);
    let x: Vec<f32> = (0..m * s)
        .map(|i| ((i * 73 + i / 13) % 23) as f32 - 11.)
        .collect();
    let w: Vec<u8> = (0..n * k)
        .flat_map(|i| {
            if (i * 13 + i / 21) % 7 < 3 {
                0x3c00u16
            } else {
                0xbc00u16
            }
            .to_le_bytes()
        })
        .collect();
    let a = dev.alloc(x.len() * 4).unwrap();
    let b = dev.alloc(w.len()).unwrap();
    let c = dev.alloc((m + 1) * n * 4).unwrap();
    let h = dev.alloc(m.next_multiple_of(64) * k * 2).unwrap();
    dev.upload(a, f32_bytes(&x)).unwrap();
    dev.upload(b, &w).unwrap();
    let mut got = vec![0.; (m + 1) * n];
    {
        dev.zero_dev(c, got.len() * 4).unwrap();
        dev.dense(a, s, b, c, h, m, n, k).unwrap();
        dev.finish_into(c, &mut got).unwrap();
        for (i, &v) in got[..m * n].iter().enumerate() {
            let want: f32 = (0..k)
                .map(|j| {
                    let a = x[i / n * s + j];
                    if w[2 * (i % n * k + j) + 1] == 0x3c {
                        a
                    } else {
                        -a
                    }
                })
                .sum();
            assert_eq!(v, want, "i={i}");
        }
        assert!(got[m * n..].iter().all(|&v| v == 0.));
    }
    for p in [a, b, c, h] {
        dev.free_ptr(p);
    }
}

#[test]
fn dense_recurrence_preserves_state_history_and_gate() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let sizes = [
        17 * 12288,
        17 * 64,
        8192 * 4,
        8192 * 3,
        32 * 128 * 128,
        128,
        17 * 12288,
    ];
    let bufs = sizes.map(|s| dev.alloc(s * 4).unwrap());
    let [raw, ba, conv, hist, state, norm, r] = bufs;
    let data: Vec<f32> = (0usize..32 * 128 * 128)
        .map(|i| ((i.wrapping_mul(2654435761) >> 14) % 121) as f32 / 128. - 0.5)
        .collect();
    // Mốc là đường từng token: conv, SiLU, L2 rồi `gdn_prepared` cho mỗi hàng.
    let per_token = |dev: &Device, m: usize| {
        for t in 0..m as u64 {
            let row = raw + t * 12288 * 4;
            let g = ba + t * 256;
            dev.launch_dwconv(row, hist, conv, row, 8192, 4)?;
            dev.launch_silu(row, 8192)?;
            dev.launch_l2(row, 32, 1e-6)?;
            dev.gdn_prepared(
                state,
                row,
                row + 8192,
                row + 16384,
                row + 32768,
                g,
                g + 128,
                norm,
                16,
                32,
                128,
                1e-6,
                r + t * 4096 * 4,
            )?;
        }
        Ok::<(), GpuError>(())
    };
    let mut reference: Option<Vec<u32>> = None;
    for batched in [false, true] {
        for (p, size) in bufs.into_iter().zip(sizes) {
            dev.upload(p, f32_bytes(&data[..size])).unwrap();
        }
        let mut bits = Vec::new();
        for m in [17, 1, 2, 5] {
            dev.upload(raw, f32_bytes(&data[..m * 12288])).unwrap();
            if batched {
                dev.delta_window(m, raw, ba, conv, hist, state, norm, 1e-6, r)
                    .unwrap();
            } else {
                per_token(&dev, m).unwrap();
            }
            for (p, len) in [(r, m * 4096), (hist, 3 * 8192), (state, 32 * 128 * 128)] {
                let mut y = vec![0f32; len];
                dev.finish_into(p, &mut y).unwrap();
                assert!(y.iter().all(|v| v.is_finite()));
                bits.extend(y.into_iter().map(f32::to_bits));
            }
        }
        if let Some(want) = reference.as_ref() {
            assert_eq!(
                bits.iter().zip(want).position(|(a, b)| a != b),
                None,
                "delta_window lệch đường từng token"
            );
        } else {
            reference = Some(bits);
        }
    }
    for ptr in bufs {
        dev.free_ptr(ptr);
    }
}

#[test]
fn delta_fused_matches_three_launches_and_preserves_z() {
    let Some(mut d) = open_or_skip() else { return };
    let wave = |n, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 17 + i / 7 + seed) % 271) as f32 / 107. - 1.)
            .collect()
    };
    let w = d.alloc(8192 * 4 * 4).unwrap();
    d.upload(w, f32_bytes(&wave(8192 * 4, 15))).unwrap();
    let x = d.alloc(12288 * 4).unwrap();
    let hist = [0; 2].map(|_| d.alloc(8192 * 3 * 4).unwrap());
    for h in hist {
        d.upload(h, f32_bytes(&wave(8192 * 3, 3))).unwrap();
    }
    for step in 0..6 {
        let input = wave(12288, step * 17);
        let mut reference = Vec::new();
        for (idx, h) in hist.into_iter().enumerate() {
            d.upload(x, f32_bytes(&input)).unwrap();
            let eps = if step == 0 { 1e-5 } else { 1e-6 };
            if idx == 0 {
                d.launch_dwconv(x, h, w, x, 8192, 4).unwrap();
                d.launch_silu(x, 8192).unwrap();
                d.launch_l2(x, 32, eps).unwrap();
            } else {
                d.delta_fused(x, h, w, eps).unwrap();
            }
            let mut out = vec![0.; 12288 + 8192 * 3];
            d.finish_into(x, &mut out[..12288]).unwrap();
            d.finish_into(h, &mut out[12288..]).unwrap();
            assert_eq!(&out[8192..12288], &input[8192..]);
            if idx == 0 {
                reference = out;
            } else {
                assert_eq!(
                    reference
                        .iter()
                        .zip(out)
                        .position(|(a, b)| a.to_bits() != b.to_bits()),
                    None,
                    "step {step}"
                );
            }
        }
    }
    for p in [w, x, hist[0], hist[1]] {
        d.free_ptr(p);
    }
}

#[test]
fn sparse_decode_pipeline_matches_gather_bitwise() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let vals = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 43 + i / 9 + salt) % 233) as f32 / 128. - 0.9)
            .collect()
    };
    let upload = |dev: &mut Device, data: &[f32]| {
        let ptr = dev.alloc(data.len() * 4).unwrap();
        dev.upload(ptr, f32_bytes(data)).unwrap();
        ptr
    };
    let mat = |dev: &mut Device, rows, cols| DevMat {
        ptr: upload(dev, &vals(rows * cols, rows)),
        rows,
        cols,
        kind: DevKind::F32,
    };
    let mats = [8192, 512, 512, 128].map(|r| mat(&mut dev, r, 128));
    let out = mat(&mut dev, 128, 4096);
    let norm = upload(&mut dev, &[1.; 256]);
    let x = upload(&mut dev, &vals(128, 2));
    dev.hcb = upload(&mut dev, &[1., 2., 3., 4.]);
    dev.hc_shape = (0, 0, 4, 0);
    let keys = vals(4096 * 512, 9);
    let values = vals(4096 * 512, 19);
    dev.attn_kv_reserve(0, 4096, 512, false).unwrap();
    dev.attn_kv_sync(0, &keys, &values, 512).unwrap();
    dev.attn_kv_reserve(0, 4097, 512, true).unwrap();
    assert_eq!(dev.attn_kv[0].2, 4096);
    let positions: Vec<u32> = (0..=4096).step_by(2).collect();
    let mut reference = None;
    for mode in [0, 1, 2] {
        dev.attn_kv[0].2 = 4096;
        if mode == 1 {
            // Buộc dựng lại từ host để đối chiếu với prefix đã sao chép DtoD.
            dev.attn_kv[0].2 = 0;
            dev.attn_kv_sync(0, &keys, &values, 512).unwrap();
        }
        let mut kv = vec![0.; 1152];
        let mut inject = [0.; 4];
        let mut pick = |q: &[f32], k: &[f32]| {
            assert_eq!(q.len(), 512);
            assert_eq!(k.len(), 128);
            Ok(positions.clone())
        };
        let y = dev
            .attn_step(&mut AttnLaunch {
                mats,
                out,
                x_dev: x,
                q_norm: norm,
                k_norm: norm,
                full: None,
                table: &[],
                slot: 0,
                n_q: 16,
                n_kv: 2,
                head: 256,
                eps: 1e-6,
                kv_new: &mut kv,
                inject: &mut inject,
                sel: if mode == 2 { &[] } else { &positions },
                direct: mode > 0,
                flow: false,
                index: if mode == 2 {
                    Some((mats[1], &mut pick))
                } else {
                    None
                },
            })
            .unwrap();
        let mut got = vec![0.; 128];
        dev.finish_into(y, &mut got).unwrap();
        assert_eq!(inject, [1., 2., 3., 4.]);
        got.extend(kv);
        assert!(got.iter().all(|v| v.is_finite()));
        let bits: Vec<_> = got.iter().map(|v| v.to_bits()).collect();
        if let Some(want) = &reference {
            assert_eq!(&bits, want, "mode {mode}");
        } else {
            reference = Some(bits);
        }
    }
    for m in mats.into_iter().chain([out]) {
        dev.free_ptr(m.ptr);
    }
    dev.free_ptr(norm);
    dev.free_ptr(x);
}
