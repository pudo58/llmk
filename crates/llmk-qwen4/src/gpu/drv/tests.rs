use super::*;

/// Đo kernel và độ trễ: `cargo test --release -p llmk-qwen4 gpu_timing -- --ignored --nocapture`.
#[test]
#[ignore = "đo trên GPU thật"]
fn gpu_timing() {
    let mut dev = Device::open().unwrap();
    let mut seed = 0x1234_5678u32;
    let mut rand_bytes = |n: usize, bb: usize, d_at: usize| {
        let mut v = vec![0u8; n];
        for b in &mut v {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *b = seed as u8;
        }
        for blk in v.chunks_mut(bb) {
            blk[d_at..d_at + 2].copy_from_slice(&0x2c00u16.to_le_bytes());
            if bb == 144 {
                // dmin của Q4_K cũng phải là f16 hữu hạn.
                blk[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
            }
        }
        v
    };
    let cases = [
        ("hc_down q4", DevKind::Q4, 260usize, 8192usize),
        ("hc_up q4", DevKind::Q4, 8192, 256),
        ("qkv q6", DevKind::Q6, 12288, 2048),
        ("ssm_out q4", DevKind::Q4, 2048, 4096),
        ("shexp gate q4", DevKind::Q4, 512, 2048),
        ("lm_head q6", DevKind::Q6, 248320, 2048),
    ];
    dev.grow_x(64 * 1024).unwrap();
    dev.grow_y(248320 * 4).unwrap();
    for (name, kind, rows, cols) in cases {
        let (bb, d_at) = if matches!(kind, DevKind::Q4) {
            (144, 0)
        } else {
            (210, 208)
        };
        let bytes = rand_bytes(rows * cols / 256 * bb, bb, d_at);
        let ptr = dev.alloc(bytes.len()).unwrap();
        dev.upload(ptr, &bytes).unwrap();
        let x = vec![0.5f32; cols];
        dev.htod_bytes(dev.x, f32_bytes(&x)).unwrap();
        let mat = DevMat {
            ptr,
            rows,
            cols,
            kind,
        };
        for _ in 0..5 {
            dev.launch_kind(mat, dev.x, dev.y).unwrap();
        }
        dev.stream_sync().unwrap();
        let n = 200;
        let t = std::time::Instant::now();
        for _ in 0..n {
            dev.launch_kind(mat, dev.x, dev.y).unwrap();
        }
        dev.stream_sync().unwrap();
        let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        eprintln!(
            "{name:<14} {rows:>6}x{cols:<5} {us:>8.1} us  {:>6.1} GB/s",
            bytes.len() as f64 / us / 1e3
        );
        dev.free_ptr(ptr);
    }
    for (name, kind, rows, cols) in cases {
        let (bb, d_at) = if matches!(kind, DevKind::Q4) {
            (144, 0)
        } else {
            (210, 208)
        };
        let bytes = rand_bytes(rows * cols / 256 * bb, bb, d_at);
        let ptr = dev.alloc(bytes.len()).unwrap();
        dev.upload(ptr, &bytes).unwrap();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        dev.htod_bytes(dev.x, f32_bytes(&x)).unwrap();
        let mat = DevMat {
            ptr,
            rows,
            cols,
            kind,
        };
        let mut want = vec![0f32; rows];
        if name == "lm_head q6" {
            // Interleave both paths to share clock and load changes.
            let mut timings = [Vec::new(), Vec::new()];
            for i in 0..101 {
                let mut ids = [0; 2];
                for mode in [i % 2, 1 - i % 2] {
                    let start = std::time::Instant::now();
                    ids[mode] = if mode == 0 {
                        dev.gemv_kind(mat, &x, &mut want).unwrap();
                        crate::decoder::argmax_greedy(&want)
                    } else {
                        dev.greedy(mat, &x, || {}).unwrap().unwrap()
                    };
                    if i > 0 {
                        timings[mode].push(start.elapsed().as_micros());
                    }
                }
                assert_eq!(ids[0], ids[1]);
            }
            for (mode, mut times) in timings.into_iter().enumerate() {
                times.sort_unstable();
                eprintln!("lm_head q6 G4={mode} median={} us", times[times.len() / 2]);
            }
        }
        // x lệch 4 byte để đi đường v1.
        dev.htod_bytes(dev.x + 4, f32_bytes(&x)).unwrap();
        dev.launch_kind(mat, dev.x + 4, dev.y).unwrap();
        dev.stream_sync().unwrap();
        dev.dtoh_bytes(f32_bytes_mut(&mut want), dev.y).unwrap();
        dev.htod_bytes(dev.x, f32_bytes(&x)).unwrap();
        for split in [1u32, 2, 4] {
            let mut got = vec![0f32; rows];
            dev.memset_zero(dev.y, rows * 4).unwrap();
            dev.launch_q2(mat, dev.x, dev.y, split).unwrap();
            dev.stream_sync().unwrap();
            dev.dtoh_bytes(f32_bytes_mut(&mut got), dev.y).unwrap();
            let num: f64 = got
                .iter()
                .zip(&want)
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum();
            let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
            let rel = (num / den.max(1e-30)).sqrt();
            let n = 200;
            let t = std::time::Instant::now();
            for _ in 0..n {
                dev.launch_q2(mat, dev.x, dev.y, split).unwrap();
            }
            dev.stream_sync().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            eprintln!(
                "v2 {name:<14} split={split} {us:>8.1} us {:>6.1} GB/s  lệch v1 {rel:.2e}",
                bytes.len() as f64 / us / 1e3
            );
            assert!(rel < 1e-5, "{name} split {split}: lệch {rel}");
        }
        dev.free_ptr(ptr);
    }
    let n = 2000;
    let t = std::time::Instant::now();
    for _ in 0..n {
        dev.stream_sync().unwrap();
    }
    eprintln!(
        "sync rỗng            {:>8.1} us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let mut back = vec![0f32; 2048];
    let up = vec![1f32; 2048];
    let t = std::time::Instant::now();
    for _ in 0..n {
        dev.htod_bytes(dev.x, f32_bytes(&up)).unwrap();
        dev.launch_silu(dev.x, 2048).unwrap();
        dev.stream_sync().unwrap();
        dev.dtoh_bytes(f32_bytes_mut(&mut back), dev.x).unwrap();
    }
    eprintln!(
        "lên 8KB+kernel+về 8KB {:>8.1} us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
    let t = std::time::Instant::now();
    for _ in 0..n {
        dev.launch_silu(dev.x, 2048).unwrap();
    }
    dev.stream_sync().unwrap();
    eprintln!(
        "launch kernel nhỏ     {:>8.1} us",
        t.elapsed().as_secs_f64() * 1e6 / n as f64
    );
}

#[test]
fn gemv_matches_exact_f32_sums_when_a_device_is_present() {
    let mut dev = match Device::open() {
        Ok(dev) => dev,
        Err(err) if err.is_unavailable() => return,
        Err(err) => panic!("{err}"),
    };
    let mut y = [0f32; 2];
    let w16 = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0].map(llmk_cpu::f32_to_f16);
    // SAFETY: w16 là u16 đã khởi tạo; đọc đúng w16.len() * 2 byte, u8 không cần căn.
    let bytes = unsafe { std::slice::from_raw_parts(w16.as_ptr().cast::<u8>(), w16.len() * 2) };
    let x = [1.0f32, 2.0, 3.0, 4.0];
    run(&mut dev, bytes, 2, 4, 2, &x, &mut y).unwrap();
    assert_eq!(y, [1.0, 8.0], "f16 hàng riêng");

    let ones = vec![llmk_cpu::f32_to_f16(1.0); 130];
    // SAFETY: ones là u16 đã khởi tạo; đọc đúng ones.len() * 2 byte, u8 không cần căn.
    let raw = unsafe { std::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), ones.len() * 2) };
    let mut y1 = [0f32; 1];
    let x1 = vec![1.0f32; 130];
    run(&mut dev, raw, 1, 130, 2, &x1, &mut y1).unwrap();
    assert_eq!(y1[0], 130.0, "f16 đuôi không chia hết 128");

    let wide = vec![llmk_cpu::f32_to_f16(1.0); 2048];
    // SAFETY: wide là u16 đã khởi tạo; đọc đúng wide.len() * 2 byte, u8 không cần căn.
    let raw = unsafe { std::slice::from_raw_parts(wide.as_ptr().cast::<u8>(), wide.len() * 2) };
    let xw = vec![1.0f32; 2048];
    run(&mut dev, raw, 1, 2048, 2, &xw, &mut y1).unwrap();
    assert_eq!(y1[0], 2048.0, "f16 2048 cột");

    let w32 = [3.0f32, 0.0, 0.0, 4.0];
    // SAFETY: w32 là 4 f32 đã khởi tạo = 16 byte, u8 không cần căn.
    let raw = unsafe { std::slice::from_raw_parts(w32.as_ptr().cast::<u8>(), 16) };
    let mut y2 = [0f32; 2];
    run(&mut dev, raw, 2, 2, 4, &[1.0, 1.0], &mut y2).unwrap();
    assert_eq!(y2, [3.0, 4.0], "f32");
}

#[test]
fn dequant_q4_and_q6_match_cpu_f16_bits() {
    let mut dev = match Device::open() {
        Ok(dev) => dev,
        Err(err) if err.is_unavailable() => return,
        Err(err) => panic!("{err}"),
    };
    check_kind(&mut dev, 0, 144, |block, out| {
        llmk_cpu::dequant_block_q4_k(block, out).unwrap();
    });
    check_kind(&mut dev, 1, 210, |block, out| {
        llmk_cpu::dequant_block_q6_k(block, out).unwrap();
    });
}

fn check_kind(dev: &mut Device, kind: u32, block_bytes: usize, cpu: fn(&[u8], &mut [f32])) {
    let mut raw = Vec::new();
    for seed in [3u8, 9] {
        let mut block: Vec<u8> = (0..block_bytes)
            .map(|i| seed.wrapping_mul(17).wrapping_add(i as u8))
            .collect();
        block[0] = 0x00;
        block[1] = 0x3c;
        if kind == 0 {
            block[2] = 0x00;
            block[3] = 0x38;
        } else {
            let d = block_bytes - 2;
            block[d] = 0x00;
            block[d + 1] = 0x3c;
        }
        raw.extend_from_slice(&block);
    }
    let mut expect = Vec::new();
    for block in raw.chunks(block_bytes) {
        let mut row = [0f32; 256];
        cpu(block, &mut row);
        expect.extend(row.map(llmk_cpu::f32_to_f16));
    }
    let src = dev.alloc(raw.len()).unwrap();
    dev.upload(src, &raw).unwrap();
    let dst = dev.quant_f16(src, 2, 256, kind).unwrap();
    let mut got = vec![0u8; expect.len() * 2];
    dev.read_device(dst, &mut got).unwrap();
    let got_u16 = got.as_chunks::<2>().0;
    for (i, (want, bytes)) in expect.iter().zip(got_u16).enumerate() {
        let have = u16::from_le_bytes(*bytes);
        assert_eq!(have, *want, "kind {kind} phần tử {i}");
    }
    dev.free_ptr(src);
}

fn run(
    dev: &mut Device,
    weight: &[u8],
    rows: usize,
    cols: usize,
    esz: u32,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GpuError> {
    let ptr = dev.alloc(weight.len())?;
    let result = (|| {
        dev.upload(ptr, weight)?;
        let kind = if esz == 2 { DevKind::F16 } else { DevKind::F32 };
        dev.gemv_kind(
            DevMat {
                ptr,
                rows,
                cols,
                kind,
            },
            x,
            y,
        )
    })();
    dev.free_ptr(ptr);
    result
}

pub(super) fn open_or_skip() -> Option<Device> {
    match Device::open() {
        Ok(dev) => Some(dev),
        Err(err) if err.is_unavailable() => None,
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn qgemv_matches_dequant_dot() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    check_quant(&mut dev, 0, 144, |block, out| {
        llmk_cpu::dequant_block_q4_k(block, out).unwrap();
    });
    check_quant(&mut dev, 1, 210, |block, out| {
        llmk_cpu::dequant_block_q6_k(block, out).unwrap();
    });
}

fn check_quant(dev: &mut Device, kind: u32, block_bytes: usize, cpu: fn(&[u8], &mut [f32])) {
    let rows = 2usize;
    let blocks = 2usize;
    let cols = blocks * 256;
    let mut raw = Vec::new();
    for row in 0..rows {
        for block_i in 0..blocks {
            let mut block: Vec<u8> = (0..block_bytes)
                .map(|i| {
                    (row as u8)
                        .wrapping_mul(13)
                        .wrapping_add(block_i as u8)
                        .wrapping_mul(17)
                        .wrapping_add(i as u8)
                })
                .collect();
            if kind == 0 {
                block[0] = 0x00;
                block[1] = 0x3c;
                block[2] = 0x00;
                block[3] = 0x38;
            } else {
                let d = block_bytes - 2;
                block[d] = 0x00;
                block[d + 1] = 0x3c;
            }
            raw.extend_from_slice(&block);
        }
    }
    let x: Vec<f32> = (0..cols)
        .map(|i| ((i * 3) % 17) as f32 / 8.0 - 1.0)
        .collect();
    let row_bytes = blocks * block_bytes;
    let mut expect = vec![0f32; rows];
    for row in 0..rows {
        let mut acc = 0f32;
        for block_i in 0..blocks {
            let block = &raw[row * row_bytes + block_i * block_bytes
                ..row * row_bytes + (block_i + 1) * block_bytes];
            let mut w = [0f32; 256];
            cpu(block, &mut w);
            for (i, weight) in w.iter().enumerate() {
                acc += weight * x[block_i * 256 + i];
            }
        }
        expect[row] = acc;
    }
    let ptr = dev.alloc(raw.len()).unwrap();
    dev.upload(ptr, &raw).unwrap();
    let mut got = vec![0f32; rows];
    let dev_kind = if kind == 0 { DevKind::Q4 } else { DevKind::Q6 };
    dev.gemv_kind(
        DevMat {
            ptr,
            rows,
            cols,
            kind: dev_kind,
        },
        &x,
        &mut got,
    )
    .unwrap();
    dev.free_ptr(ptr);
    for (row, (want, have)) in expect.iter().zip(&got).enumerate() {
        let denom = want.abs().max(1.0);
        assert!(
            (want - have).abs() / denom < 1e-3,
            "kind {kind} hàng {row}: {have} khác {want}"
        );
    }
}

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
fn hc_mix_matches_rms_silu_on_one_stream() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let hidden = 4usize;
    let mut ident = vec![0f32; hidden * hidden];
    for i in 0..hidden {
        ident[i * hidden + i] = 1.0;
    }
    let raw = f32_bytes(&ident);
    let ptr = dev.alloc(raw.len()).unwrap();
    dev.upload(ptr, raw).unwrap();
    let mat = DevMat {
        ptr,
        rows: hidden,
        cols: hidden,
        kind: DevKind::F32,
    };
    let residual = [1.0f32, 0.0, 0.0, 0.0];
    let norm = [1.0f32; 4];
    let mut mixed = [0f32; 4];
    dev.hc(&mut HcLaunch {
        residual: &residual,
        norm: &norm,
        norm_dev: 0,
        down: mat,
        up: mat,
        hc: 1,
        hidden,
        rank: hidden,
        with_inject: false,
        eps: 1e-6,
        mixed: &mut mixed,
        inject: &mut [],
    })
    .unwrap();
    dev.free_ptr(ptr);
    let mut xn = [0f32; 4];
    crate::norm::rms_norm(&residual, &norm, 1e-6, &mut xn).unwrap();
    let mut gate = xn;
    for value in &mut gate {
        *value *= crate::exp::sigmoid(*value);
    }
    for i in 0..4 {
        let want = xn[i] * crate::exp::sigmoid(gate[i]);
        assert!(
            (mixed[i] - want).abs() < 1e-2,
            "hc {i}: {} khác {want}",
            mixed[i]
        );
    }
}

#[test]
fn hc_inject_stays_linear_while_rank_is_silu() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let hidden = 2usize;
    let rank = 2usize;
    let hc = 1usize;
    let down_rows = rank + hc;
    let mut down_w = vec![0f32; down_rows * hidden];
    down_w[0] = 1.0;
    down_w[3] = 1.0;
    down_w[4] = 1.0;
    let mut up_w = vec![0f32; hidden * rank];
    up_w[0] = 1.0;
    up_w[3] = 1.0;
    let down_raw = f32_bytes(&down_w);
    let up_raw = f32_bytes(&up_w);
    let down_ptr = dev.alloc(down_raw.len()).unwrap();
    let up_ptr = dev.alloc(up_raw.len()).unwrap();
    dev.upload(down_ptr, down_raw).unwrap();
    dev.upload(up_ptr, up_raw).unwrap();
    let residual = [3.0f32, 4.0];
    let norm = [1.0f32, 1.0];
    let mut mixed = [0f32; 2];
    let mut inject = [0f32; 1];
    dev.hc(&mut HcLaunch {
        residual: &residual,
        norm: &norm,
        norm_dev: 0,
        down: DevMat {
            ptr: down_ptr,
            rows: down_rows,
            cols: hidden,
            kind: DevKind::F32,
        },
        up: DevMat {
            ptr: up_ptr,
            rows: hidden,
            cols: rank,
            kind: DevKind::F32,
        },
        hc,
        hidden,
        rank,
        with_inject: true,
        eps: 1e-6,
        mixed: &mut mixed,
        inject: &mut inject,
    })
    .unwrap();
    dev.free_ptr(down_ptr);
    dev.free_ptr(up_ptr);
    let mut xn = [0f32; 2];
    crate::norm::rms_norm(&residual, &norm, 1e-6, &mut xn).unwrap();
    let y0 = xn[0] * crate::exp::sigmoid(xn[0]);
    let y1 = xn[1] * crate::exp::sigmoid(xn[1]);
    let want0 = xn[0] * crate::exp::sigmoid(y0);
    let want1 = xn[1] * crate::exp::sigmoid(y1);
    assert!((inject[0] - xn[0]).abs() < 1e-3, "inject {}", inject[0]);
    assert!((mixed[0] - want0).abs() < 1e-2, "mix0 {}", mixed[0]);
    assert!((mixed[1] - want1).abs() < 1e-2, "mix1 {}", mixed[1]);
}

#[test]
fn multi_vector_q4_q6_match_single_gemv_bits() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let mut seed = 0x9e37_79b9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for (kind, bb) in [(DevKind::Q4, 144usize), (DevKind::Q6, 210)] {
        let rows = 37;
        let cols = 1024;
        let mut w = vec![0u8; rows * (cols / 256) * bb];
        for b in &mut w {
            *b = next() as u8;
        }
        for blk in w.chunks_mut(bb) {
            if bb == 144 {
                blk[..4].copy_from_slice(&[0x00, 0x2c, 0x00, 0x28]);
            } else {
                blk[208] = 0x00;
                blk[209] = 0x2c;
            }
        }
        let pw = dev.alloc(w.len()).unwrap();
        dev.upload(pw, &w).unwrap();
        let mat = DevMat {
            ptr: pw,
            rows,
            cols,
            kind,
        };
        for m in [1usize, 3, 8, 11, 17] {
            let x: Vec<f32> = (0..m * cols)
                .map(|_| (next() % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let px = dev.alloc(x.len() * 4).unwrap();
            dev.upload(px, f32_bytes(&x)).unwrap();
            let py = dev.alloc(m * rows * 4).unwrap();
            let py1 = dev.alloc(rows * 4).unwrap();
            dev.launch_q2_multi(mat, px, py, m).unwrap();
            dev.stream_sync().unwrap();
            let mut got = vec![0u8; m * rows * 4];
            dev.read_device(py, &mut got).unwrap();
            for v in 0..m {
                dev.launch_q2(mat, px + (v * cols * 4) as u64, py1, split_for(cols))
                    .unwrap();
                dev.stream_sync().unwrap();
                let mut one = vec![0u8; rows * 4];
                dev.read_device(py1, &mut one).unwrap();
                assert_eq!(
                    &got[v * rows * 4..(v + 1) * rows * 4],
                    &one[..],
                    "block {bb} m={m} v={v}"
                );
            }
            dev.free_ptr(px);
            dev.free_ptr(py);
            dev.free_ptr(py1);
        }
        dev.free_ptr(pw);
    }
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
                0,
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
    for wide in [true, false] {
        dev.zero_dev(c, got.len() * 4).unwrap();
        dev.dense(a, s, b, c, h, m, n, k, wide).unwrap();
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
            assert_eq!(v, want, "wide {wide} i={i}");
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
    let mut reference: Option<Vec<u32>> = None;
    for stage in [2, 3, 4] {
        for (p, size) in bufs.into_iter().zip(sizes) {
            dev.upload(p, f32_bytes(&data[..size])).unwrap();
        }
        let mut bits = Vec::new();
        for m in [17, 1, 2, 5] {
            dev.upload(raw, f32_bytes(&data[..m * 12288])).unwrap();
            dev.delta_window(stage, m, raw, ba, conv, hist, state, norm, 1e-6, r)
                .unwrap();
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
                "stage {stage}"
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
fn dense_hc_combine_matches_individual_rows_bitwise() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let (n, hidden, hc) = (17usize, 2048usize, 4usize);
    let row = hidden * hc;
    let data = |len: usize, shift: usize| -> Vec<f32> {
        (0..len)
            .map(|i| ((31 * i + shift + i / 19) % 349) as f32 / 101. - 1.8)
            .collect()
    };
    let init = data(n * row, 1);
    let src = data(n * hidden, 3);
    let gains = data(n * hc, 7);
    let x = dev.alloc(src.len() * 4).unwrap();
    let r = dev.alloc(init.len() * 4).unwrap();
    dev.upload(x, f32_bytes(&src)).unwrap();
    dev.upload(r, f32_bytes(&init)).unwrap();
    let mut want = vec![0.; init.len()];
    let slots: Vec<_> = (0..n).map(|t| r + (t * row * 4) as u64).collect();
    for (t, out) in want.chunks_exact_mut(row).enumerate() {
        dev.res_write(&init[t * row..(t + 1) * row]).unwrap();
        dev.hc_combine(
            x + (t * hidden * 4) as u64,
            None,
            None,
            &gains[t * hc..(t + 1) * hc],
            hidden,
        )
        .unwrap();
        dev.res_read(out).unwrap();
        dev.stream_sync().unwrap();
    }
    dev.hcb_combine(&slots, x, 0, &vec![0; n], &[], &gains, hidden)
        .unwrap();
    let mut got = vec![0.; init.len()];
    dev.finish_into(r, &mut got).unwrap();
    assert_eq!(
        got.iter()
            .zip(want)
            .position(|(a, b)| a.to_bits() != b.to_bits()),
        None
    );
    dev.free_ptr(r);
    dev.free_ptr(x);
}

#[test]
fn reset_clears_recurrent_buffers_and_invalidates_kv() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let src = [3.25f32; 64];
    let buffers = [0; 2].map(|_| {
        let ptr = dev.alloc(256).unwrap();
        dev.upload(ptr, f32_bytes(&src)).unwrap();
        (ptr, 256)
    });
    dev.res_write(&src).unwrap();
    dev.attn_kv_reserve(0, 2049, 8, true).unwrap();
    dev.attn_kv_sync(0, &src, &src, 8).unwrap();
    let (ptr, cap, have) = dev.attn_kv[0];
    assert_eq!(have, 8);
    dev.reset_sequence(buffers).unwrap();
    assert_eq!(dev.attn_kv[0], (ptr, cap, 0));
    let mut got = src;
    dev.res_read(&mut got).unwrap();
    assert_eq!(got, [0.; 64]);
    for (p, _) in buffers {
        got.fill(-1.);
        dev.read_f32(p, &mut got).unwrap();
        assert_eq!(got, [0.; 64]);
        dev.free_ptr(p);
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
fn graph_replays_with_new_inputs_and_separate_destination() {
    let Some(mut d) = open_or_skip() else { return };
    let a = d.alloc(512).unwrap();
    let b = d.alloc(512).unwrap();
    for (i, ptr) in [a, a, b, b].into_iter().enumerate() {
        let data = vec![i as f32 + 0.25; 128];
        d.upload(ptr, f32_bytes(&data)).unwrap();
        let mut key = [0; 15];
        key[0] = ptr;
        d.hc_graph(key, |dev| dev.launch_silu(ptr, 128)).unwrap();
        let mut output = [0.; 128];
        d.finish_into(ptr, &mut output).unwrap();
        let expected = data[0] / (1. + (-data[0]).exp());
        assert!(output.iter().all(|v| (v - expected).abs() < 1e-6));
    }
    if d.graph_stats().1 != 0 {
        assert_eq!(d.graph_stats(), (2, 4));
    }
    d.free_ptr(a);
    d.free_ptr(b);
}

#[test]
fn greedy_tiles_match_host() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let rows = 2051;
    let mut scores = vec![-10.0f32; rows];
    let ptr = dev.alloc(rows * 4).unwrap();
    let mat = DevMat {
        ptr,
        rows,
        cols: 1,
        kind: DevKind::F32,
    };
    for (idx, score) in [
        (1, -3.),
        (1023, -3.),
        (1024, 0.),
        (2048, -0.),
        (2049, 7.),
        (19, 8.),
        (2050, 8.),
        (0, f32::INFINITY),
        (2013, f32::NAN),
    ] {
        scores[idx] = score;
        dev.upload(ptr, f32_bytes(&scores)).unwrap();
        let expected = (!score.is_nan()).then(|| crate::decoder::argmax_greedy(&scores));
        let mut ran = false;
        assert_eq!(dev.greedy(mat, &[1.], || ran = true).unwrap(), expected);
        assert!(ran);
    }
    dev.free_ptr(ptr);
}

#[test]
fn ledger_tracks_live_peak_and_limit() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let base = dev.mem_snapshot();
    let a = dev.alloc(1 << 20).unwrap();
    let b = dev.alloc(3 << 20).unwrap();
    assert_eq!(dev.mem.size_of(b), 3 << 20);
    dev.free_ptr(a);
    let mid = dev.mem_snapshot();
    assert_eq!(mid.live, base.live + (3 << 20));
    assert_eq!(mid.peak, base.live + (4 << 20));
    assert_eq!((mid.allocs, mid.frees), (base.allocs + 2, base.frees + 1));
    // Đọc xong thì đỉnh tính lại từ mức đang giữ.
    assert_eq!(dev.mem_snapshot().peak, mid.live);

    // Hạn mức thử nghiệm trả đúng mã thiếu VRAM và không đổi sổ.
    dev.mem.limit = mid.live + (1 << 20);
    let err = dev.alloc(2 << 20).unwrap_err();
    assert_eq!(err.code, CUDA_OOM);
    assert!(dev.mem_info().unwrap().0 <= 1 << 20);
    let c = dev.alloc(1 << 20).unwrap();
    dev.mem.limit = 0;
    dev.free_ptr(c);
    dev.free_ptr(b);
    // Giải phóng hai lần hoặc con trỏ lạ không làm lệch sổ.
    dev.free_ptr(0);
    let end = dev.mem_snapshot();
    assert_eq!(end.live, base.live);
    assert_eq!(end.allocs - end.frees, base.allocs - base.frees);
}

#[test]
fn graph_cache_recovers_at_cap_and_skips_borrowed_residual() {
    let Some(mut d) = open_or_skip() else { return };
    let data = [0.5f32; 128];
    d.res_write(&data).unwrap();
    assert!(d.res_owned());
    let lent = d.alloc(512).unwrap();
    let own = d.res_swap(lent, 512).unwrap();
    assert!(!d.res_owned());
    d.res_swap(own.0, own.1).unwrap();
    assert!(d.res_owned());

    let ptr = d.alloc(512).unwrap();
    d.upload(ptr, f32_bytes(&data)).unwrap();
    for i in 0..300u64 {
        let mut key = [0; 15];
        key[0] = ptr;
        key[1] = i;
        d.hc_graph(key, |dev| dev.launch_silu(ptr, 128)).unwrap();
    }
    d.stream_sync().unwrap();
    if d.graph_stats().1 != 0 {
        // 256 khoá đầu chạm trần, khoá 257 xả cache rồi ghi tiếp 44 khoá còn lại.
        assert_eq!(d.graph_resets(), 1);
        assert_eq!(d.graph_stats(), (44, 300));
    }
    d.free_ptr(ptr);
    d.free_ptr(lent);
}
