//! Kernel Q8_0 (`q8.ptx`) trùng bit với đường F16 giải khi ghim (`pack_f16`).

use super::*;
use llmk_core::GgmlType;

/// Ma trận Q8_0 giả: scale f16 trải từ dưới chuẩn tới lớn, có âm, quant đủ dải -128..127.
fn q8_matrix(rows: usize, cols: usize, mut seed: u32) -> Vec<u8> {
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let mut raw = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        let pick = next();
        let d: u16 = match pick % 5 {
            // Dưới chuẩn f16, tích d * q rơi vào vùng dưới chuẩn.
            0 => (pick >> 8 & 0x3ff) as u16,
            1 => 0x0400 + (pick >> 8 & 0x7ff) as u16,
            _ => 0x1800 + (pick >> 8 & 0x1fff) as u16,
        } | if pick & 0x10 != 0 { 0x8000 } else { 0 };
        raw.extend_from_slice(&d.to_le_bytes());
        for _ in 0..32 {
            raw.push(next() as u8);
        }
    }
    raw
}

fn upload(dev: &mut Device, bytes: &[u8]) -> u64 {
    let ptr = dev.alloc(bytes.len()).unwrap();
    dev.upload(ptr, bytes).unwrap();
    ptr
}

fn f16_mat(dev: &mut Device, raw: &[u8], rows: usize, cols: usize) -> DevMat {
    let packed = crate::gpu::pack::pack_f16(GgmlType::Q8_0, raw, rows, cols).unwrap();
    let bytes: Vec<u8> = packed.iter().flat_map(|h| h.to_le_bytes()).collect();
    DevMat {
        ptr: upload(dev, &bytes),
        rows,
        cols,
        kind: DevKind::F16,
    }
}

#[test]
#[ignore = "cần GPU CUDA"]
fn q8_deq_matches_pack_f16_bits() {
    let mut dev = Device::open().unwrap();
    let (rows, cols) = (7, 2048);
    let raw = q8_matrix(rows, cols, 0x9e37_79b9);
    let src = upload(&mut dev, &raw);
    let dst = dev.alloc(rows * cols * 2).unwrap();
    dev.launch_q8deq(src, dst, rows * cols).unwrap();
    let mut got = vec![0u8; rows * cols * 2];
    dev.read_device(dst, &mut got).unwrap();
    let want = crate::gpu::pack::pack_f16(GgmlType::Q8_0, &raw, rows, cols).unwrap();
    let want: Vec<u8> = want.iter().flat_map(|h| h.to_le_bytes()).collect();
    assert_eq!(got, want);
    dev.free_ptr(src);
    dev.free_ptr(dst);
}

#[test]
#[ignore = "cần GPU CUDA"]
fn q8_gemv_matches_f16_gemv_bits() {
    let mut dev = Device::open().unwrap();
    for (rows, cols, seed) in [(5, 2048, 7u32), (3, 4096, 11), (9, 96, 13), (4, 512, 17)] {
        let raw = q8_matrix(rows, cols, seed);
        let half = f16_mat(&mut dev, &raw, rows, cols);
        let q8 = DevMat {
            ptr: upload(&mut dev, &raw),
            kind: DevKind::Q8,
            ..half
        };
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 379 % 1031) as f32 - 515.0) / 317.0)
            .collect();
        let mut a = vec![0f32; rows];
        let mut b = vec![0f32; rows];
        dev.gemv_kind(half, &x, &mut a).unwrap();
        dev.gemv_kind(q8, &x, &mut b).unwrap();
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b), "{rows}x{cols}");
        dev.free_ptr(half.ptr);
        dev.free_ptr(q8.ptr);
    }
}

#[test]
#[ignore = "cần GPU CUDA"]
fn q8_rows_match_f16_rows_bits() {
    let mut dev = Device::open().unwrap();
    let stride = 2064;
    let x: Vec<_> = (0..stride * 17)
        .map(|i| ((i * 379 % 1031) as f32 - 515.0) / 317.0)
        .collect();
    let xptr = upload(&mut dev, f32_bytes(&x));
    // 12 × 2048 đi cả tile lẫn gemv_rows; 6 × 512 chỉ gemv_rows.
    for (rows, cols) in [(12, 2048), (6, 512)] {
        let raw = q8_matrix(rows, cols, 0x1234_5678 ^ rows as u32);
        let half = f16_mat(&mut dev, &raw, rows, cols);
        let q8 = DevMat {
            ptr: upload(&mut dev, &raw),
            kind: DevKind::Q8,
            ..half
        };
        let dst = dev.alloc(rows * 20 * 4).unwrap();
        for m in [1, 3, 4, 5, 8, 17] {
            for tile in [false, true] {
                let mut run = |mat: DevMat| {
                    let mut out = vec![-123.0; rows * 20];
                    dev.upload(dst, f32_bytes(&out)).unwrap();
                    dev.rows_impl(mat, xptr, dst, stride, m, tile).unwrap();
                    dev.read_f32(dst, &mut out).unwrap();
                    out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                };
                assert_eq!(run(half), run(q8), "{rows}x{cols} m={m} tile={tile}");
            }
        }
        dev.free_ptr(dst);
        dev.free_ptr(half.ptr);
        dev.free_ptr(q8.ptr);
    }
    dev.free_ptr(xptr);
}
