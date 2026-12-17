//! Kiểm tra trùng bit và đo TFLOPS cho họ kernel MMA projection chia khối (`proj_tile.ptx`).

use super::super::dense::ProjTileOps;
use super::*;

fn f16_bytes(len: usize, mut seed: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let val = ((seed % 4097) as f32 - 2048.0) / 1024.0;
        out.extend_from_slice(&llmk_cpu::f32_to_f16(val).to_le_bytes());
    }
    out
}

fn f32_vec(len: usize, mut seed: u32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            ((seed % 4097) as f32 - 2048.0) / 1024.0
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn launch_old_plain(
    dev: &Device,
    wide: bool,
    mut x16: u64,
    mut w: u64,
    mut y: u64,
    rows: usize,
    cols: usize,
    width: usize,
) {
    let (tm, tn, k) = if wide {
        (16usize, 256usize, K_DENSE_WIDE)
    } else {
        (64, 64, K_DENSE)
    };
    let mut m = rows as u32;
    let mut n = cols as u32;
    let mut pk = width as u32;
    let mut args = [
        std::ptr::addr_of_mut!(x16).cast::<c_void>(),
        std::ptr::addr_of_mut!(w).cast::<c_void>(),
        std::ptr::addr_of_mut!(y).cast::<c_void>(),
        std::ptr::addr_of_mut!(m).cast::<c_void>(),
        std::ptr::addr_of_mut!(n).cast::<c_void>(),
        std::ptr::addr_of_mut!(pk).cast::<c_void>(),
    ];
    dev.enqueue_2d(
        dev.kernels[k],
        rows.div_ceil(tm) as u32,
        (cols / tn) as u32,
        128,
        &mut args,
    )
    .unwrap();
}

#[allow(clippy::too_many_arguments)]
fn launch_old_acc(
    dev: &Device,
    mut x16: u64,
    mut w: u64,
    mut y: u64,
    rows: usize,
    cols: usize,
    width: usize,
    mut alpha: f32,
) {
    let mut m = rows as u32;
    let mut n = cols as u32;
    let mut pk = width as u32;
    let mut args = [
        std::ptr::addr_of_mut!(x16).cast::<c_void>(),
        std::ptr::addr_of_mut!(w).cast::<c_void>(),
        std::ptr::addr_of_mut!(y).cast::<c_void>(),
        std::ptr::addr_of_mut!(m).cast::<c_void>(),
        std::ptr::addr_of_mut!(n).cast::<c_void>(),
        std::ptr::addr_of_mut!(pk).cast::<c_void>(),
        std::ptr::addr_of_mut!(alpha).cast::<c_void>(),
    ];
    dev.enqueue_2d(
        dev.kernels[K_MMA_PROJ_ACC],
        rows.div_ceil(64) as u32,
        (cols / 64) as u32,
        128,
        &mut args,
    )
    .unwrap();
}

#[allow(clippy::too_many_arguments)]
fn launch_old_splitk(
    dev: &Device,
    mut x16: u64,
    mut w: u64,
    mut part: u64,
    rows: usize,
    cols: usize,
    width: usize,
    k_seg: usize,
    splits: usize,
) {
    let mut m = rows as u32;
    let mut n = cols as u32;
    let mut pk = width as u32;
    let mut pk_seg = k_seg as u32;
    let mut args = [
        std::ptr::addr_of_mut!(x16).cast::<c_void>(),
        std::ptr::addr_of_mut!(w).cast::<c_void>(),
        std::ptr::addr_of_mut!(part).cast::<c_void>(),
        std::ptr::addr_of_mut!(m).cast::<c_void>(),
        std::ptr::addr_of_mut!(n).cast::<c_void>(),
        std::ptr::addr_of_mut!(pk).cast::<c_void>(),
        std::ptr::addr_of_mut!(pk_seg).cast::<c_void>(),
    ];
    dev.enqueue_3d(
        dev.kernels[K_MMA_PROJ_SPLITK],
        rows.div_ceil(64) as u32,
        (cols / 64) as u32,
        splits as u32,
        128,
        &mut args,
    )
    .unwrap();
}

fn assert_bits_eq(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: khác độ dài");
    if let Some(i) = got
        .iter()
        .zip(want)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        panic!(
            "{label}: lệch bit tại {i}: got={} ({:#010x}) want={} ({:#010x})",
            got[i],
            got[i].to_bits(),
            want[i],
            want[i].to_bits()
        );
    }
}

/// Mọi kernel `mma_proj*` chia khối phải trùng từng bit với kernel cũ trên nhiều (M, N, K),
/// gồm M lẻ, M < 64, M = 4096 và các hình dạng thực tế của model.
#[test]
fn proj_tile_matches_old_bitwise() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let plain_shapes = [
        (1usize, 64usize, 256usize),
        (5, 256, 256),
        (17, 128, 512),
        (63, 256, 256),
        (64, 64, 256),
        (65, 256, 512),
        (127, 256, 256),
        (128, 128, 256),
        (159, 512, 256),
        (256, 256, 512),
        (415, 256, 256),
        (512, 256, 256),
        (4096, 128, 256),
    ];
    for &(m, n, k) in &plain_shapes {
        let m_pad = m.next_multiple_of(64);
        let x_bytes = f16_bytes(m_pad * k, (m * 131 + n * 17 + k) as u32 | 1);
        let w_bytes = f16_bytes(n * k, (m * 37 + n * 53 + k) as u32 | 1);
        let px = dev.alloc(x_bytes.len()).unwrap();
        let pw = dev.alloc(w_bytes.len()).unwrap();
        let py = dev.alloc(m * n * 4).unwrap();
        dev.upload(px, &x_bytes).unwrap();
        dev.upload(pw, &w_bytes).unwrap();

        dev.zero_dev(py, m * n * 4).unwrap();
        launch_old_plain(&dev, false, px, pw, py, m, n, k);
        let mut want = vec![0f32; m * n];
        dev.finish_into(py, &mut want).unwrap();
        assert!(want.iter().any(|&v| v != 0.0), "m={m} n={n} k={k}: toàn 0");

        if n.is_multiple_of(256) {
            dev.zero_dev(py, m * n * 4).unwrap();
            launch_old_plain(&dev, true, px, pw, py, m, n, k);
            let mut want_w = vec![0f32; m * n];
            dev.finish_into(py, &mut want_w).unwrap();
            assert_bits_eq(&want_w, &want, &format!("old_wide {m}x{n}x{k}"));
        }

        for use_128 in [false, true] {
            if use_128 && !n.is_multiple_of(128) {
                continue;
            }
            dev.zero_dev(py, m * n * 4).unwrap();
            dev.launch_proj_variant(use_128, px, pw, py, m, n, k)
                .unwrap();
            let mut got = vec![0f32; m * n];
            dev.finish_into(py, &mut got).unwrap();
            assert_bits_eq(&got, &want, &format!("plain 128={use_128} {m}x{n}x{k}"));
        }

        dev.zero_dev(py, m * n * 4).unwrap();
        dev.launch_proj_tiled(px, pw, py, m, n, k).unwrap();
        let mut got = vec![0f32; m * n];
        dev.finish_into(py, &mut got).unwrap();
        assert_bits_eq(&got, &want, &format!("auto_plain {m}x{n}x{k}"));

        // Kiểm tra `mma_proj_acc_t64`.
        let init_y = f32_vec(m * n, (m * 7 + n * 29 + 11) as u32);
        let alpha = llmk_consts::decoder::gpu::drv::dense::SPLIT_LO_ALPHA;
        dev.upload(py, f32_bytes(&init_y)).unwrap();
        launch_old_acc(&dev, px, pw, py, m, n, k, alpha);
        let mut want_acc = vec![0f32; m * n];
        dev.finish_into(py, &mut want_acc).unwrap();

        dev.upload(py, f32_bytes(&init_y)).unwrap();
        dev.launch_proj_acc_tiled(px, pw, py, m, n, k, alpha)
            .unwrap();
        let mut got_acc = vec![0f32; m * n];
        dev.finish_into(py, &mut got_acc).unwrap();
        assert_bits_eq(&got_acc, &want_acc, &format!("acc {m}x{n}x{k}"));

        for ptr in [px, pw, py] {
            dev.free_ptr(ptr);
        }
    }

    // Kiểm tra `mma_proj_splitk_t64` (k_seg nhỏ 32, 64 và thực tế 1024).
    let splitk_shapes = [
        (1usize, 64usize, 256usize, 8usize),
        (17, 128, 256, 4),
        (159, 256, 1024, 8),
        (256, 256, 8192, 8),
        (4096, 128, 256, 2),
    ];
    for &(m, n, k, splits) in &splitk_shapes {
        let k_seg = k / splits;
        let m_pad = m.next_multiple_of(64);
        let x_bytes = f16_bytes(m_pad * k, (m * 19 + n * 7 + k) as u32 | 1);
        let w_bytes = f16_bytes(n * k, (m * 41 + n * 13 + k) as u32 | 1);
        let px = dev.alloc(x_bytes.len()).unwrap();
        let pw = dev.alloc(w_bytes.len()).unwrap();
        let ppart = dev.alloc(splits * m * n * 4).unwrap();
        dev.upload(px, &x_bytes).unwrap();
        dev.upload(pw, &w_bytes).unwrap();

        dev.zero_dev(ppart, splits * m * n * 4).unwrap();
        launch_old_splitk(&dev, px, pw, ppart, m, n, k, k_seg, splits);
        let mut want = vec![0f32; splits * m * n];
        dev.finish_into(ppart, &mut want).unwrap();

        dev.zero_dev(ppart, splits * m * n * 4).unwrap();
        dev.launch_proj_splitk_tiled(px, pw, ppart, m, n, k, k_seg, splits)
            .unwrap();
        let mut got = vec![0f32; splits * m * n];
        dev.finish_into(ppart, &mut got).unwrap();
        assert_bits_eq(&got, &want, &format!("splitk {m}x{n}x{k} s={splits}"));

        for ptr in [px, pw, ppart] {
            dev.free_ptr(ptr);
        }
    }
}

/// Đo thời gian và TFLOPS `proj_tile` trên các hình dạng thật của Qwen4-35B-A3B.
/// `cargo test --release -p llmk-decoder --lib proj_tile_bench -- --ignored --nocapture`
#[test]
#[ignore = "đo TFLOPS trên GPU thật"]
fn proj_tile_bench() {
    let mut dev = Device::open().unwrap();
    let plain_cases = [
        ("delta_qkvz", 512usize, 12288usize, 2048usize, 40usize),
        ("delta_qkvz_tail", 415, 12288, 2048, 40),
        ("delta_out", 512, 2048, 4096, 60),
        ("attn_qkv", 256, 9216, 2048, 60),
        ("attn_out", 256, 2048, 4096, 80),
        ("hc_up", 256, 8192, 256, 150),
        ("hc_up_tail", 159, 8192, 256, 150),
        ("shared_dn", 256, 2048, 512, 150),
    ];
    eprintln!(
        "{:<16} {:>16} {:>11} {:>11} {:>11} {:>11}",
        "case", "M x N x K", "old", "t64", "t128", "auto"
    );
    for (name, m, n, k, iters) in plain_cases {
        let m_pad = m.next_multiple_of(64);
        let px = dev.alloc_zero(m_pad * k * 2).unwrap();
        let pw = dev.alloc_zero(n * k * 2).unwrap();
        let py = dev.alloc_zero(m * n * 4).unwrap();
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        let measure = |f: &dyn Fn()| -> (f64, f64) {
            for _ in 0..5 {
                f();
            }
            dev.stream_sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..iters {
                f();
            }
            dev.stream_sync().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            (us, flops / (us * 1e6))
        };
        let r_old = measure(&|| launch_old_plain(&dev, name == "shared_dn", px, pw, py, m, n, k));
        let r_64 = measure(&|| dev.launch_proj_variant(false, px, pw, py, m, n, k).unwrap());
        let r_128 = measure(&|| dev.launch_proj_variant(true, px, pw, py, m, n, k).unwrap());
        let r_auto = measure(&|| dev.launch_proj_tiled(px, pw, py, m, n, k).unwrap());
        eprintln!(
            "{name:<16} {m:>4}x{n:<5}x{k:<4} {:>6.1}/{:>4.1} {:>6.1}/{:>4.1} {:>6.1}/{:>4.1} {:>6.1}/{:>4.1}",
            r_old.0, r_old.1, r_64.0, r_64.1, r_128.0, r_128.1, r_auto.0, r_auto.1
        );
        for ptr in [px, pw, py] {
            dev.free_ptr(ptr);
        }
    }
}
