//! Trạng thái device: reset, Graph, sổ cấp phát.

use super::*;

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
    dev.mma_reserve(1, 256, 256).unwrap();
    let mma = dev.mma;
    dev.free_seen.set(Some((1, 2)));
    dev.hc_fp32_only = true;
    dev.reset_sequence(buffers, true).unwrap();
    assert!(!dev.hc_fp32_only);
    assert_eq!(dev.free_seen.get(), None);
    assert_ne!(mma, 0);
    assert_eq!(dev.mma, mma);
    assert_eq!(dev.attn_kv[0], (ptr, cap, 0));
    dev.reset_sequence(buffers, false).unwrap();
    assert!(dev.attn_kv.is_empty());
    assert_eq!((dev.mma, dev.mma_cap), (0, 0));
    assert_eq!(dev.mem.size_of(ptr), 0);
    assert_eq!(dev.mem.size_of(mma), 0);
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

#[test]
#[ignore = "cần GPU CUDA và LLMK_PROFILE=1"]
fn copy_wait_profile_counts_once_and_resets() {
    let mut dev = Device::open().unwrap();
    let src = vec![37; 1 << 20];
    let dst = dev.alloc(src.len()).unwrap();
    let mut got = vec![0; src.len()];
    for ready in [true, false, false] {
        dev.upload_queued(dst, &src).unwrap();
        if ready {
            dev.copy_sync().unwrap();
        }
        dev.wait_copies().unwrap();
        dev.wait_copies().unwrap();
        dev.read_device(dst, &mut got).unwrap();
        assert_eq!(src, got);
        let note = dev.copy_wait_note();
        assert!(note.starts_with(" copy_wait_n=1 copy_wait_pending_n="));
        let (pending, stall) = note.split_once(" copy_stall_ms=").unwrap();
        assert!(pending.ends_with("=0") || (!ready && pending.ends_with("=1")));
        assert!(stall.parse::<f64>().unwrap() >= 0.0);
        assert_eq!(
            dev.copy_wait_note(),
            " copy_wait_n=0 copy_wait_pending_n=0 copy_stall_ms=0.000"
        );
    }
    dev.free_ptr(dst);
}

/// GDN gộp của Qwen4, slot 1 để bắt sai offset giữa các lớp.
#[test]
fn delta_prefix_matches_short_batch_bits() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    const N: usize = 4;
    const Q: usize = 12288;
    const S: usize = 32 * 128 * 128 * 4;
    const C: usize = 3 * 8192 * 4;
    let mut buffers = Vec::new();
    let mut alloc = |size| {
        let p = dev.alloc_zero(size).unwrap();
        buffers.push(p);
        p
    };
    let rows = [(); N - 1].map(|_| [alloc(2 * S), alloc(2 * C)]);
    let [s, c, q, w, out] = [
        alloc(S),
        alloc(C),
        alloc(4 * N * Q),
        alloc(8192 * 4 * 4),
        alloc(N * 4096 * 4),
    ];
    let wave = |n: usize| {
        (0..n)
            .map(|i| ((i * 7 % 31) as f32 - 15.) * 0.015625)
            .collect::<Vec<_>>()
    };
    let data = wave(N * Q);
    dev.upload(w, f32_bytes(&wave(8192 * 4))).unwrap();
    let gates = wave(N * 64);
    let run = |dev: &mut Device, n: usize, save: &[[u64; 2]]| {
        dev.upload(q, f32_bytes(&data[..n * Q])).unwrap();
        dev.upload(s, f32_bytes(&wave(S / 4))).unwrap();
        dev.upload(c, f32_bytes(&wave(C / 4))).unwrap();
        dev.delta_tails(
            (q, Q * 4),
            Q,
            w,
            c,
            (8192, 4, 16, 32, 128),
            1e-6,
            s,
            &[1.; 128],
            &gates[..n * 64],
            (out, 4096 * 4),
            n,
            (save, 1),
        )
        .unwrap();
    };
    run(&mut dev, N, &rows);
    let read = |dev: &mut Device, p, len| {
        let mut bytes = vec![0u8; len];
        dev.download_staged(p, &mut bytes).unwrap();
        bytes
    };
    for (i, [sp, cp]) in rows.into_iter().enumerate() {
        dev.dtod(s, sp + S as u64, S).unwrap();
        dev.dtod(c, cp + C as u64, C).unwrap();
        let got = (read(&mut dev, s, S), read(&mut dev, c, C));
        run(&mut dev, i + 1, &[]);
        assert!(got.0 == read(&mut dev, s, S), "S hàng {i}");
        assert!(got.1 == read(&mut dev, c, C), "conv hàng {i}");
    }
    for p in buffers {
        dev.free_ptr(p);
    }
}
