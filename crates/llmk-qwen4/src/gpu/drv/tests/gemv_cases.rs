//! GEMV, giải lượng tử, greedy và `gemv_rows` so với CPU.

use super::*;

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

/// Mục 4 PLAN_V3: `htod_bytes` phải cho caller sửa hoặc thả nguồn ngay khi trả về, giữ thứ tự
/// các lần ghi cùng đích, và chịu được nguồn rỗng, sát biên, đúng biên, lớn hơn cả vùng đệm.
#[test]
fn htod_bytes_owns_its_source() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    const ARENA: usize = 4096;
    let sizes = [
        0usize, 1, 255, 256, 257, 1000, 4095, 4096, 4097, 10_000, 3, 2048, 2049,
    ];
    let total: usize = sizes.iter().sum();
    dev.bind().unwrap();
    let buf = dev.alloc(2 * total + 16).unwrap();
    let pattern = |seed: usize, n: usize| -> Vec<u8> {
        (0..n).map(|i| (i * 131 + seed * 17 + 7) as u8).collect()
    };
    for round in 0..3usize {
        dev.set_upload_arena(ARENA).unwrap();
        let mut want = vec![0u8; 2 * total];
        let mut at = 0usize;
        for (i, &n) in sizes.iter().enumerate() {
            // Ghi một bản sai trước rồi bản đúng sau, cùng đích: bản sau phải thắng.
            let mut stale = pattern(i + 100 * round + 50, n);
            dev.htod_bytes(buf + at as u64, &stale).unwrap();
            stale.fill(0xEE);
            drop(stale);
            let mut src = pattern(i + 100 * round, n);
            dev.htod_bytes(buf + at as u64, &src).unwrap();
            want[at..at + n].copy_from_slice(&src);
            // Nguồn bị sửa rồi thả ngay khi hàm trả về.
            src.fill(0xAB);
            drop(src);
            at += n;
        }
        // Thêm một nguồn lớn hơn cả vùng đệm, ở nửa sau.
        let big = pattern(round + 7, total);
        dev.htod_bytes(buf + total as u64, &big).unwrap();
        want[total..].copy_from_slice(&big);
        drop(big);
        let mut got = vec![0u8; 2 * total];
        dev.download_staged(buf, &mut got).unwrap();
        assert!(got == want, "vòng {round}: dữ liệu trên card lệch");
        assert_eq!(dev.up_used.get(), 0, "stream_sync phải trả vùng đệm");
        assert_eq!(dev.up_cap.get(), ARENA);
    }
    dev.set_upload_arena(UPLOAD_ARENA).unwrap();
    dev.free_ptr(buf);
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
    // Mục 3: cols 256, 1024, 4096, 8192 cho split 1, 1, 2, 4 (HC up là 256, HC down là 8192).
    let cases = [(DevKind::Q4, 144usize), (DevKind::Q6, 210)]
        .into_iter()
        .flat_map(|(kind, bb)| [256usize, 1024, 4096, 8192].map(|cols| (kind, bb, cols)));
    for (kind, bb, cols) in cases {
        let rows = 37;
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
                    "block {bb} cols={cols} m={m} v={v}"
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
#[ignore = "cần GPU CUDA"]
fn tile_rows_match_scalar() {
    let mut dev = Device::open().unwrap();
    let rows = 12;
    let cols = 2048;
    let stride = 2064;
    let x: Vec<_> = (0..stride * 17)
        .map(|i| ((i * 379 % 1031) as f32 - 515.0) / 317.0)
        .collect();
    let xptr = dev.alloc(x.len() * 4).unwrap();
    dev.upload(xptr, f32_bytes(&x)).unwrap();
    let dst = dev.alloc(rows * 20 * 4).unwrap();
    for kind in [DevKind::F32, DevKind::F16] {
        let w: Vec<u8> = match kind {
            DevKind::F32 => (0..rows * cols)
                .flat_map(|i| (((i * 37 % 1009) as f32 - 504.0) / 137.0).to_le_bytes())
                .collect(),
            _ => (0..rows * cols)
                .flat_map(|i| {
                    ((0x3000 + (i * 13 % 4096) as u16) | if i % 3 == 0 { 0x8000 } else { 0 })
                        .to_le_bytes()
                })
                .collect(),
        };
        let ptr = dev.alloc(w.len()).unwrap();
        dev.upload(ptr, &w).unwrap();
        let mat = DevMat {
            ptr,
            rows,
            cols,
            kind,
        };
        for m in [4, 5, 6, 7, 8, 17] {
            let mut run = |tile| {
                let mut out = vec![-123.0; rows * 20];
                dev.upload(dst, f32_bytes(&out)).unwrap();
                dev.rows_impl(mat, xptr, dst, stride, m, tile).unwrap();
                dev.read_f32(dst, &mut out).unwrap();
                out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            assert_eq!(run(false), run(true), "m={m}");
        }
        dev.free_ptr(ptr);
    }
    dev.free_ptr(xptr);
    dev.free_ptr(dst);
}
