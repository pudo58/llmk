use super::*;

mod attn_full_cases;
mod bench_cases;
mod delta_cases;
mod flow_cases;
mod fp4_cases;
mod gemv_cases;
mod group_cases;
mod guest_cases;
mod hc_cases;
mod host_cases;
mod kv_back_cases;
mod long_cases;
mod moe_cases;
mod moe_fast_cases;
mod pick_cases;
mod proj_tile_cases;
mod q8_cases;
mod route_plain_cases;
mod state_cases;
mod tape_cases;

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

/// Card cho test. Máy không có CUDA thì test tự bỏ qua; `LLMK_TEST_GPU=1` biến việc bỏ qua
/// thành lỗi, để lượt chạy cần card không báo đạt khi chưa kiểm gì.
pub(crate) fn open_or_skip() -> Option<Device> {
    match Device::open() {
        Ok(dev) => Some(dev),
        Err(err) if err.is_unavailable() && !llmk_env::TEST_GPU.on() => {
            eprintln!("BỎ QUA: {err}");
            None
        }
        Err(err) => panic!("{err}"),
    }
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
