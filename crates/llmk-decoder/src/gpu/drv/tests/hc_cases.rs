//! HC trên card: mix, inject, combine theo lô, OOM của HC MMA.

use super::*;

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

/// R8: mọi combine theo lô dùng chung `batch_tmp`. Nhiều lần gọi liền nhau, số token khác nhau,
/// có và không có `extra`, không đọc về giữa chừng, vẫn trùng từng bit với combine từng token.
/// Ghi đè `gains` và hàng `host` phía CPU ngay sau lời gọi không đổi kết quả đã xếp.
#[test]
fn batch_combine_reuses_workspace_bitwise() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let (hidden, hc) = (2048usize, 4usize);
    let row = hidden * hc;
    let data = |len: usize, shift: usize| -> Vec<f32> {
        (0..len)
            .map(|i| ((31 * i + shift + i / 19) % 349) as f32 / 101. - 1.8)
            .collect()
    };
    let cases = [
        (17usize, false),
        (2, true),
        (255, false),
        (40, true),
        (3, false),
        (64, true),
    ];
    // (r, x, extra, n, gains, flags, hàng extra, mong đợi)
    let mut runs = Vec::new();
    for (i, &(n, with_extra)) in cases.iter().enumerate() {
        let init = data(n * row, 1 + i);
        let src = data(n * hidden, 3 + i);
        let gains = data(n * hc, 7 + i);
        let rows = data(n * hidden, 11 + i);
        let flags: Vec<u32> = (0..n)
            .map(|t| u32::from(with_extra && t % 2 == 0))
            .collect();
        let x = dev.alloc(src.len() * 4).unwrap();
        let r = dev.alloc(init.len() * 4).unwrap();
        dev.upload(x, f32_bytes(&src)).unwrap();
        dev.upload(r, f32_bytes(&init)).unwrap();
        let mut want = vec![0.; init.len()];
        for (t, out) in want.chunks_exact_mut(row).enumerate() {
            dev.res_write(&init[t * row..(t + 1) * row]).unwrap();
            let extra = (flags[t] != 0).then(|| &rows[t * hidden..(t + 1) * hidden]);
            dev.hc_combine(
                x + (t * hidden * 4) as u64,
                None,
                extra,
                &gains[t * hc..(t + 1) * hc],
                hidden,
            )
            .unwrap();
            dev.res_read(out).unwrap();
            dev.stream_sync().unwrap();
        }
        let extra = if with_extra {
            dev.alloc(n * hidden * 4).unwrap()
        } else {
            0
        };
        runs.push((r, x, extra, n, gains, flags, rows, want));
    }
    for (r, x, extra, n, gains, flags, rows, _) in &mut runs {
        let slots: Vec<_> = (0..*n).map(|t| *r + (t * row * 4) as u64).collect();
        let host: Vec<(usize, &[f32])> = (0..*n)
            .filter(|&t| flags[t] != 0)
            .map(|t| (t, &rows[t * hidden..(t + 1) * hidden]))
            .collect();
        dev.hcb_combine(&slots, *x, *extra, flags, &host, gains, hidden)
            .unwrap();
        gains.fill(f32::NAN);
        rows.fill(f32::NAN);
    }
    for (r, x, extra, _, _, _, _, want) in runs {
        let mut got = vec![0.; want.len()];
        dev.finish_into(r, &mut got).unwrap();
        assert_eq!(
            got.iter()
                .zip(want)
                .position(|(a, b)| a.to_bits() != b.to_bits()),
            None
        );
        dev.free_ptr(r);
        dev.free_ptr(x);
        dev.free_ptr(extra);
    }
    assert!(dev.release_batch_tmp().unwrap() > 0);
    assert_eq!(dev.release_batch_tmp().unwrap(), 0);
}

#[test]
fn hc_mma_oom_is_retryable_only_before_launch_and_fallback_expires() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let weight = dev.alloc_zero(260 * 144).unwrap();
    let down = DevMat {
        ptr: weight,
        rows: 260,
        cols: 256,
        kind: DevKind::Q4,
    };
    let up = DevMat { rows: 256, ..down };
    let row = dev.alloc_zero(256 * 4).unwrap();
    let out = dev.alloc_zero(2 * (64 + 4) * 4).unwrap();
    let run = |dev: &mut Device| {
        dev.hc_batch(
            &[row, row],
            row,
            down,
            up,
            4,
            64,
            256,
            1e-6,
            (out, 64, out + 512, 4),
            true,
        )
    };
    // Đủ chỗ cho HC FP32, thiếu vùng giải lượng tử MMA.
    dev.mem.limit = dev.mem.bytes + (64 << 10);
    let err = run(&mut dev).unwrap_err();
    assert_eq!(err.code, CUDA_OOM);
    assert_eq!(err.kind, crate::gpu::GpuErrorKind::HcMmaOom);
    assert!(!dev.hc_fp32_only);
    // Runtime chỉ chọn FP32 khi không đẩy được expert nào nữa.
    dev.hc_fp32_only = true;
    run(&mut dev).unwrap();
    let allocs = dev.mem.allocs;
    for _ in 1..80 {
        run(&mut dev).unwrap();
    }
    assert_eq!(dev.mem.allocs, allocs);
    dev.release_batch_tmp().unwrap();
    assert!(!dev.hc_fp32_only);
    assert_eq!(run(&mut dev).unwrap_err().code, CUDA_OOM);
    dev.mem.limit = 0;
    run(&mut dev).unwrap();
    dev.release_batch_tmp().unwrap();
    for ptr in [weight, row, out] {
        dev.free_ptr(ptr);
    }
}
