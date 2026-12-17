//! Phép đo trên GPU thật (bỏ qua mặc định): thời gian kernel, băng thông chép và đăng ký RAM.

use super::*;

/// Đo kernel và độ trễ: `cargo test --release -p llmk-decoder gpu_timing -- --ignored --nocapture`.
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

/// PREFILL_1000 mục 5: băng thông chép expert lên card, tách ba phần.
/// `cargo test --release -p llmk-decoder --lib upload_bandwidth -- --ignored --nocapture`.
#[test]
#[ignore = "đo trên GPU thật"]
fn upload_bandwidth() {
    let mut dev = Device::open().unwrap();
    // Như một lớp prefill 4K văn bản thường: khoảng 230 expert 2,04 MB từ RAM thường.
    let (blob, count) = (2_039_808usize, 230usize);
    let host: Vec<u8> = (0..blob * count).map(|i| (i * 31 % 251) as u8).collect();
    let dst = dev.alloc(blob * count).unwrap();
    let gbs = |bytes: usize, secs: f64| bytes as f64 / secs / 1e9;
    for round in 0..3 {
        // 1. Đường prefill: memcpy song song vào slot ghim rồi DMA trên stream chép.
        dev.copy_fence(true).unwrap();
        let t = std::time::Instant::now();
        for e in 0..count {
            let src = &host[e * blob..(e + 1) * blob];
            dev.upload_queued(dst + (e * blob) as u64, src).unwrap();
        }
        let queued = t.elapsed().as_secs_f64();
        dev.copy_sync().unwrap();
        let all = t.elapsed().as_secs_f64();
        dev.copy_fence(false).unwrap();
        // 2. Chỉ DMA: nguồn là slot ghim đã có dữ liệu, không memcpy.
        let t = std::time::Instant::now();
        for e in 0..count {
            let index = e % COPY_SLOTS;
            // SAFETY: slot ghim đủ `blob` byte (vừa dùng ở trên); dst đủ chỗ.
            dev.check(unsafe {
                (dev.api.htod_async)(
                    dst + (e * blob) as u64,
                    dev.copy_buf[index] as *const c_void,
                    blob,
                    dev.cstream as *mut c_void,
                )
            })
            .unwrap();
        }
        dev.copy_sync().unwrap();
        let dma = t.elapsed().as_secs_f64();
        // 3. Chỉ memcpy song song vào slot ghim, như trong `upload_queued`.
        let t = std::time::Instant::now();
        for e in 0..count {
            let src = &host[e * blob..(e + 1) * blob];
            // Địa chỉ dạng số để closure `Sync`.
            let stage = dev.copy_buf[e % COPY_SLOTS];
            const CHUNK: usize = 128 * 1024;
            llmk_cpu::parallel_for(blob.div_ceil(CHUNK), &|start, end| {
                let from = start * CHUNK;
                let to = (end * CHUNK).min(blob);
                // SAFETY: slot ghim đủ `blob` byte, không DMA nào đang đọc nó.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr().add(from),
                        (stage as *mut u8).add(from),
                        to - from,
                    )
                };
            });
        }
        let copy = t.elapsed().as_secs_f64();
        let total = blob * count;
        eprintln!(
            "vòng {round}: upload_queued {:.2} GB/s (xếp xong {:.1} ms, hết {:.1} ms), \
             chỉ DMA {:.2} GB/s, chỉ memcpy {:.2} GB/s",
            gbs(total, all),
            queued * 1e3,
            all * 1e3,
            gbs(total, dma),
            gbs(total, copy)
        );
    }
    dev.free_ptr(dst);
}

/// Phép đo tiên quyết cho việc ghim RAM chứa expert: chi phí `cuMemHostRegister` trên từng
/// `Vec<u8>` cỡ expert (như slot của cache RAM), băng thông DMA đọc thẳng từ vùng đã đăng ký,
/// và chi phí huỷ đăng ký.
#[test]
#[ignore = "đo cuMemHostRegister, cần GPU rảnh"]
fn register_bandwidth() {
    let mut dev = Device::open().unwrap();
    dev.ensure_copy_stream().unwrap();
    let blob = 2_039_808usize;
    // Đã đo 1 và 8 GiB (14/12): chi phí đăng ký tuyến tính, 72-91 µs mỗi Vec.
    let gib = 2usize;
    let count = (gib << 30) / blob;
    let layer = 230usize.min(count);
    let slots: Vec<Vec<u8>> = (0..count)
        .map(|e| (0..blob).map(|i| ((i + e) * 31 % 251) as u8).collect())
        .collect();
    let aligned = slots
        .iter()
        .filter(|s| (s.as_ptr() as usize).is_multiple_of(4096))
        .count();
    let dst = dev.alloc(blob * layer).unwrap();
    let gbs = |bytes: usize, secs: f64| bytes as f64 / secs / 1e9;
    let t = std::time::Instant::now();
    let mut ok = 0usize;
    let mut first_err = 0;
    for slot in &slots {
        // SAFETY: vùng nhớ của Vec sống tới khi huỷ đăng ký ở dưới.
        let code = unsafe { (dev.api.host_register)(slot.as_ptr() as *mut c_void, blob, 0) };
        if code == 0 {
            ok += 1;
        } else if first_err == 0 {
            first_err = code;
        }
    }
    let reg = t.elapsed().as_secs_f64();
    eprintln!(
        "đăng ký {ok}/{count} Vec {blob} byte ({gib} GiB, {aligned} căn trang) trong {:.1} ms \
         ({:.1} µs mỗi Vec), lỗi đầu {first_err}",
        reg * 1e3,
        reg * 1e6 / count as f64
    );
    if ok == count {
        for round in 0..8 {
            // Vòng 0-3 lấy bốn cụm `layer` expert khác nhau; vòng 4-7 dùng lại đúng các cụm đó,
            // để tách chi phí lần đầu dùng slot khỏi việc đường PCIe tăng tốc.
            let base = (round % 4 * layer) % (count - layer + 1);
            let t = std::time::Instant::now();
            for e in 0..layer {
                // SAFETY: nguồn đã đăng ký và còn sống; dst đủ chỗ.
                dev.check(unsafe {
                    (dev.api.htod_async)(
                        dst + (e * blob) as u64,
                        slots[base + e].as_ptr().cast(),
                        blob,
                        dev.cstream as *mut c_void,
                    )
                })
                .unwrap();
            }
            let queued = t.elapsed().as_secs_f64();
            dev.copy_sync().unwrap();
            let all = t.elapsed().as_secs_f64();
            let mut back = vec![0u8; blob];
            let last = layer - 1;
            dev.read_device(dst + (last * blob) as u64, &mut back)
                .unwrap();
            assert!(back == slots[base + last], "DMA từ vùng đăng ký sai byte");
            eprintln!(
                "vòng {round}: DMA thẳng {:.2} GB/s (xếp xong {:.1} ms, hết {:.1} ms)",
                gbs(blob * layer, all),
                queued * 1e3,
                all * 1e3
            );
        }
    }
    let t = std::time::Instant::now();
    for slot in slots.iter().take(ok) {
        // SAFETY: con trỏ vừa đăng ký ở trên, không DMA nào còn đọc (copy_sync đã xong).
        unsafe { (dev.api.host_unregister)(slot.as_ptr() as *mut c_void) };
    }
    eprintln!(
        "huỷ đăng ký {ok} Vec trong {:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    dev.free_ptr(dst);
}
