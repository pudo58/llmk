//! MoE trên card: trộn expert, nhiều expert một lần, expert lạnh theo lô, MMA expert.

use super::*;

#[test]
fn fused_moe_matches_silu_on_identity() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let hidden = 2usize;
    let ident = [1f32, 0.0, 0.0, 1.0];
    let raw = f32_bytes(&ident);
    let ptr = dev.alloc(raw.len()).unwrap();
    dev.upload(ptr, raw).unwrap();
    let mat = DevMat {
        ptr,
        rows: hidden,
        cols: hidden,
        kind: DevKind::F32,
    };
    let x = [0.5f32, -0.25];
    let mut y = [0f32; 2];
    dev.moe(
        &MoeLaunch {
            gates: &[mat],
            ups: &[mat],
            downs: &[mat],
            weights: &[1.0],
            shared: None,
            shared_gain: 0.0,
            x: &x,
            x_dev: 0,
            hidden,
            intermediate: hidden,
        },
        &mut y,
    )
    .unwrap();
    dev.free_ptr(ptr);
    for i in 0..2 {
        let want = x[i] * crate::exp::sigmoid(x[i]) * x[i];
        assert!((y[i] - want).abs() < 1e-3, "moe {i}: {} khác {want}", y[i]);
    }
}

/// MoE dùng kernel batched cho gate/up (Q4_K) và down (Q6_K); so với từng GEMV riêng.
#[test]
fn batched_moe_matches_single_gemvs() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let (hidden, inter, routed) = (512usize, 256usize, 3usize);
    let mut seed = 0x9e37_79b9u32;
    let mut quant = |rows: usize, cols: usize, kind: DevKind| -> Vec<u8> {
        let (bb, d_at) = if matches!(kind, DevKind::Q4) {
            (144, 0)
        } else {
            (210, 208)
        };
        let mut v = vec![0u8; rows * cols / 256 * bb];
        for b in &mut v {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *b = seed as u8;
        }
        for blk in v.chunks_mut(bb) {
            blk[d_at..d_at + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            if bb == 144 {
                blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
        }
        v
    };
    let mut ptrs = Vec::new();
    let mut upload = |dev: &mut Device, bytes: Vec<u8>, rows, cols, kind| {
        let ptr = dev.alloc(bytes.len()).unwrap();
        dev.upload(ptr, &bytes).unwrap();
        ptrs.push(ptr);
        DevMat {
            ptr,
            rows,
            cols,
            kind,
        }
    };
    let mut gates = Vec::new();
    let mut ups = Vec::new();
    let mut downs = Vec::new();
    for _ in 0..=routed {
        gates.push(upload(
            &mut dev,
            quant(inter, hidden, DevKind::Q4),
            inter,
            hidden,
            DevKind::Q4,
        ));
        ups.push(upload(
            &mut dev,
            quant(inter, hidden, DevKind::Q4),
            inter,
            hidden,
            DevKind::Q4,
        ));
        downs.push(upload(
            &mut dev,
            quant(hidden, inter, DevKind::Q6),
            hidden,
            inter,
            DevKind::Q6,
        ));
    }
    let x: Vec<f32> = (0..hidden)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
        .collect();
    let weights = [0.5f32, 0.3, 0.2];
    let gain = 0.7f32;
    let mut have = vec![0f32; hidden];
    dev.moe(
        &MoeLaunch {
            gates: &gates[..routed],
            ups: &ups[..routed],
            downs: &downs[..routed],
            weights: &weights,
            shared: Some((gates[routed], ups[routed], downs[routed])),
            shared_gain: gain,
            x: &x,
            x_dev: 0,
            hidden,
            intermediate: inter,
        },
        &mut have,
    )
    .unwrap();
    // Tham chiếu: từng GEMV một, SwiGLU và cộng trên host.
    dev.grow_x(hidden * 4).unwrap();
    dev.grow_y(hidden * 4).unwrap();
    let gemv = |dev: &mut Device, mat: DevMat, input: &[f32], rows: usize| -> Vec<f32> {
        dev.htod_bytes(dev.x, f32_bytes(input)).unwrap();
        dev.launch_kind(mat, dev.x, dev.y).unwrap();
        dev.stream_sync().unwrap();
        let mut out = vec![0f32; rows];
        dev.dtoh_bytes(f32_bytes_mut(&mut out), dev.y).unwrap();
        out
    };
    let mut want = vec![0f32; hidden];
    for e in 0..=routed {
        let g = gemv(&mut dev, gates[e], &x, inter);
        let u = gemv(&mut dev, ups[e], &x, inter);
        let h: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(g, u)| g * crate::exp::sigmoid(*g) * u)
            .collect();
        let y = gemv(&mut dev, downs[e], &h, hidden);
        let w = if e < routed { weights[e] } else { gain };
        for (acc, v) in want.iter_mut().zip(&y) {
            *acc += w * v;
        }
    }
    for ptr in ptrs {
        dev.free_ptr(ptr);
    }
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    for (i, (w, h)) in want.iter().zip(&have).enumerate() {
        assert!((w - h).abs() / scale < 1e-4, "moe {i}: {h} khác {w}");
    }
}

#[test]
fn cold_batch_matches_per_token_moe_bits() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let (hidden, inter, experts, toks) = (512usize, 256usize, 6usize, 300usize);
    let mut seed = 0x2545_f491u32;
    let mut quant = |rows: usize, cols: usize, kind: DevKind| -> Vec<u8> {
        let (bb, d_at) = if matches!(kind, DevKind::Q4) {
            (144, 0)
        } else {
            (210, 208)
        };
        let mut v = vec![0u8; rows * cols / 256 * bb];
        for b in &mut v {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *b = seed as u8;
        }
        for blk in v.chunks_mut(bb) {
            blk[d_at..d_at + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            if bb == 144 {
                blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
        }
        v
    };
    let mut ptrs = Vec::new();
    let mut upload = |dev: &mut Device, bytes: Vec<u8>, rows, cols, kind| {
        let ptr = dev.alloc(bytes.len()).unwrap();
        dev.upload(ptr, &bytes).unwrap();
        ptrs.push(ptr);
        DevMat {
            ptr,
            rows,
            cols,
            kind,
        }
    };
    // Expert lẻ có down Q4, chẵn có down Q6: pha down có hai nhóm kiểu.
    let mut mats = Vec::new();
    for e in 0..experts {
        let down_kind = if e % 2 == 1 { DevKind::Q4 } else { DevKind::Q6 };
        let gate = upload(
            &mut dev,
            quant(inter, hidden, DevKind::Q4),
            inter,
            hidden,
            DevKind::Q4,
        );
        let up = upload(
            &mut dev,
            quant(inter, hidden, DevKind::Q4),
            inter,
            hidden,
            DevKind::Q4,
        );
        let down = upload(
            &mut dev,
            quant(hidden, inter, down_kind),
            hidden,
            inter,
            down_kind,
        );
        mats.push((gate, up, down));
    }
    let xs: Vec<f32> = (0..toks * hidden)
        .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.03)
        .collect();
    let xbuf = dev.alloc(xs.len() * 4).unwrap();
    dev.upload(xbuf, f32_bytes(&xs)).unwrap();
    let out = dev.alloc(toks * hidden * 4).unwrap();
    // Token t dùng 1 + t % 4 expert: hơn 512 cặp, nên `moe_cold` chia hai lần xếp.
    let lists: Vec<Vec<(usize, f32)>> = (0..toks)
        .map(|t| {
            (0..1 + t % 4)
                .map(|j| {
                    (
                        (t * 5 + j * 3) % experts,
                        0.1 + 0.05 * j as f32 + 0.001 * t as f32,
                    )
                })
                .collect()
        })
        .collect();
    let mut pairs = Vec::new();
    let mut segs = Vec::new();
    for (t, list) in lists.iter().enumerate() {
        let x = xbuf + (t * hidden * 4) as u64;
        for &(e, scale) in list {
            let (gate, up, down) = mats[e];
            pairs.push(ColdPair {
                gate,
                up,
                down,
                x,
                scale,
            });
        }
        segs.push((list.len(), out + (t * hidden * 4) as u64));
    }
    assert!(pairs.len() > super::super::moe::COLD_CHUNK);
    dev.moe_cold(&pairs, &segs, hidden, inter).unwrap();
    let mut have = vec![0f32; toks * hidden];
    dev.finish_into(out, &mut have).unwrap();
    for (t, list) in lists.iter().enumerate() {
        let pick = |f: fn(&(DevMat, DevMat, DevMat)) -> DevMat| -> Vec<DevMat> {
            list.iter().map(|&(e, _)| f(&mats[e])).collect()
        };
        let weights: Vec<f32> = list.iter().map(|&(_, w)| w).collect();
        let mut want = vec![0f32; hidden];
        dev.moe(
            &MoeLaunch {
                gates: &pick(|m| m.0),
                ups: &pick(|m| m.1),
                downs: &pick(|m| m.2),
                weights: &weights,
                shared: None,
                shared_gain: 0.0,
                x: &[],
                x_dev: xbuf + (t * hidden * 4) as u64,
                hidden,
                intermediate: inter,
            },
            &mut want,
        )
        .unwrap();
        for (i, (w, h)) in want.iter().zip(&have[t * hidden..]).enumerate() {
            assert_eq!(w.to_bits(), h.to_bits(), "token {t}, cột {i}: {h} khác {w}");
        }
    }
    dev.free_ptr(xbuf);
    dev.free_ptr(out);
    for ptr in ptrs {
        dev.free_ptr(ptr);
    }
}

/// Bước B: `mma_layer` (gather f16, `mma_gu`, `mma_dn`) khớp phép nhân FP32 trên CPU trong sai số FP16.
#[test]
fn mma_expert_matches_f32_reference() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let (hidden, inter, n) = (256usize, 128usize, 40usize);
    // Giá trị k/2^j nhỏ: biểu diễn đúng trong f16, chỉ phép nhân/cộng còn sai số.
    let val = |seed: usize, span: usize, div: f32| -> f32 {
        let h = seed.wrapping_mul(2_654_435_761) >> 7;
        ((h % (2 * span + 1)) as f32 - span as f32) / div
    };
    let f16b = |v: f32| -> u16 {
        if v == 0.0 {
            return 0;
        }
        let b = v.to_bits();
        let sign = (b >> 16) & 0x8000;
        let exp = ((b >> 23) & 0xff) - 127 + 15;
        let man = (b >> 13) & 0x3ff;
        (sign | (exp << 10) | man) as u16
    };
    let x: Vec<f32> = (0..n * hidden).map(|i| val(i, 32, 16.0)).collect();
    let wg: Vec<f32> = (0..inter * hidden)
        .map(|i| val(i + 1_000_003, 16, 64.0))
        .collect();
    let wu: Vec<f32> = (0..inter * hidden)
        .map(|i| val(i + 2_000_003, 16, 64.0))
        .collect();
    let wd: Vec<f32> = (0..hidden * inter)
        .map(|i| val(i + 3_000_017, 16, 64.0))
        .collect();
    let out0: Vec<f32> = (0..n * hidden)
        .map(|i| val(i + 5_000_011, 8, 8.0))
        .collect();
    let toks: Vec<u32> = (0..n as u32).filter(|t| t % 7 != 3).collect();
    let wts: Vec<f32> = toks.iter().map(|&t| 0.25 + t as f32 / 64.0).collect();
    let bytes16 =
        |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&f| f16b(f).to_le_bytes()).collect() };
    let xd = dev.alloc(n * hidden * 4).unwrap();
    dev.upload(xd, f32_bytes(&x)).unwrap();
    let od = dev.alloc(n * hidden * 4).unwrap();
    dev.upload(od, f32_bytes(&out0)).unwrap();
    let mut mats = Vec::new();
    for (w, rows, cols) in [
        (&wg, inter, hidden),
        (&wu, inter, hidden),
        (&wd, hidden, inter),
    ] {
        let ptr = dev.alloc(rows * cols * 2).unwrap();
        dev.upload(ptr, &bytes16(w)).unwrap();
        mats.push(DevMat {
            ptr,
            rows,
            cols,
            kind: DevKind::F16,
        });
    }
    let job = MmaJob {
        mats: [mats[0], mats[1], mats[2]],
        toks: &toks,
        wts: &wts,
    };
    dev.mma_layer(&[job], xd, od, hidden, inter).unwrap();
    let mut got = vec![0f32; n * hidden];
    dev.finish_into(od, &mut got).unwrap();
    let mut want = out0.clone();
    for (r, &t) in toks.iter().enumerate() {
        let t = t as usize;
        let xr = &x[t * hidden..(t + 1) * hidden];
        let h: Vec<f32> = (0..inter)
            .map(|j| {
                let g: f32 = (0..hidden).map(|k| xr[k] * wg[j * hidden + k]).sum();
                let u: f32 = (0..hidden).map(|k| xr[k] * wu[j * hidden + k]).sum();
                g / (1.0 + (-g).exp()) * u
            })
            .collect();
        for c in 0..hidden {
            let y: f32 = (0..inter).map(|j| h[j] * wd[c * inter + j]).sum();
            want[t * hidden + c] += wts[r] * y;
        }
    }
    let scale = want
        .iter()
        .zip(&out0)
        .map(|(w, o)| (w - o).abs())
        .fold(0f32, f32::max);
    let max_d = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs())
        .fold(0f32, f32::max);
    assert!(scale > 0.1, "phép thử suy biến: scale {scale}");
    assert!(
        max_d <= 4e-3 * scale + 1e-3,
        "max |Δ| {max_d} vượt sai số FP16 (scale {scale})"
    );
    for (t, row) in got.chunks(hidden).enumerate() {
        if t % 7 == 3 {
            assert_eq!(
                row,
                &out0[t * hidden..(t + 1) * hidden],
                "hàng token ngoài expert bị ghi"
            );
        }
    }
    for m in mats {
        dev.free_ptr(m.ptr);
    }
    dev.free_ptr(xd);
    dev.free_ptr(od);
}
