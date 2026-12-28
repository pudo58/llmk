//! Chọn token qua bản phác phải cho đúng token của `greedy` trên ma trận Q6_K bất kỳ.

use super::sketch::sketch_rows;
use super::*;
use crate::gpu::drv::{Sketch, open_or_skip};
use llmk_consts::decoder::gpu::sketch::{BLOCK, COLS};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Gần chuẩn tắc: tổng 12 số đều.
    fn normal(&mut self) -> f32 {
        (0..12)
            .map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32)
            .sum::<f32>()
            - 6.0
    }
}

/// Hàng Q6_K ngẫu nhiên, thang khác nhau giữa các hàng.
fn matrix(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(rows * cols / 256 * 210);
    for _ in 0..rows {
        let scale = 0x1000 + (rng.next() % 0x200) as u16;
        for _ in 0..cols / 256 {
            let q: Vec<u8> = (0..256)
                .map(|_| (rng.normal() * 11.0).round().clamp(-32.0, 31.0) as i8 + 32)
                .map(|v| v as u8)
                .collect();
            let mut block = [0u8; 210];
            for half in 0..2 {
                for i in 0..32 {
                    let at = |lane: usize| q[half * 128 + lane * 32 + i];
                    block[half * 64 + i] = at(0) & 15 | (at(2) & 15) << 4;
                    block[half * 64 + 32 + i] = at(1) & 15 | (at(3) & 15) << 4;
                    block[128 + half * 32 + i] =
                        at(0) >> 4 | at(1) >> 4 << 2 | at(2) >> 4 << 4 | at(3) >> 4 << 6;
                }
            }
            for scale in &mut block[192..208] {
                *scale = 40 + (rng.next() % 80) as u8;
            }
            block[208..].copy_from_slice(&scale.to_le_bytes());
            raw.extend(block);
        }
    }
    raw
}

fn upload(dev: &mut crate::gpu::drv::Device, raw: &[u8], rows: usize) -> (DevMat, Sketch) {
    let cols = raw.len() / rows / 210 * 256;
    let ptr = dev.alloc(raw.len()).unwrap();
    dev.upload(ptr, raw).unwrap();
    let mat = DevMat {
        ptr,
        rows,
        cols,
        kind: DevKind::Q6,
    };
    let (bits, meta) = sketch_rows(raw, rows, cols).unwrap();
    let bits: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let meta: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
    let at = dev
        .alloc(bits.len() + meta.len() + 256 + Sketch::work_bytes(rows, cols))
        .unwrap();
    dev.upload(at, &bits).unwrap();
    dev.upload(at + bits.len() as u64, &meta).unwrap();
    let sketch = Sketch {
        of: ptr,
        bits: at,
        meta: at + bits.len() as u64,
        work: (at + (bits.len() + meta.len()) as u64).next_multiple_of(256),
    };
    (mat, sketch)
}

#[test]
fn sketch_picks_the_same_token_as_a_full_scan() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    // Kernel đóng sẵn 2.048 cột, rồi `sketch_any_*`: dưới một đoạn, một đoạn lẻ, và nhiều đoạn.
    for (cols, turns) in [(COLS, 200), (1536, 60), (2560, 60), (4096, 60)] {
        same_token(&mut dev, cols, turns);
    }
}

fn same_token(dev: &mut crate::gpu::drv::Device, cols: usize, turns: usize) {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    // Số hàng lệch cả nhóm 32 lẫn khối 256.
    let rows = BLOCK * 37 + 45;
    let mut raw = matrix(&mut rng, rows, cols);
    // Hai hàng giống hệt: điểm bằng nhau, hàng lớn hơn phải thắng.
    let row = raw.len() / rows;
    let copy = raw[300 * row..301 * row].to_vec();
    raw[9000 * row..9001 * row].copy_from_slice(&copy);
    let (mat, sketch) = upload(dev, &raw, rows);
    let mut twin = vec![0f32; cols];
    for (block, out) in copy.as_chunks::<210>().0.iter().zip(twin.chunks_mut(256)) {
        llmk_cpu::dequant_block_q6_k(block, out).unwrap();
    }
    assert_eq!(dev.greedy(mat, &twin).unwrap(), Some(9000));
    assert_eq!(dev.greedy_sketch(mat, sketch, &twin).unwrap(), Some(9000));
    for turn in 0..turns {
        let mut x: Vec<f32> = (0..cols).map(|_| rng.normal()).collect();
        if turn % 4 == 1 {
            // Vài chiều rất lớn, như đầu ra thật của model.
            for _ in 0..3 {
                x[(rng.next() % cols as u64) as usize] *= 60.0;
            }
        }
        if turn % 4 == 2 {
            // Mọi điểm gần nhau và âm.
            x.iter_mut().for_each(|v| *v = -v.abs() * 1e-3);
        }
        let want = dev.greedy(mat, &x).unwrap();
        assert!(want.is_some());
        assert_eq!(
            dev.greedy_sketch(mat, sketch, &x).unwrap(),
            want,
            "{cols} {turn}"
        );
    }
    assert_eq!(
        dev.greedy_sketch(mat, sketch, &vec![0.0; cols]).unwrap(),
        dev.greedy(mat, &vec![0.0; cols]).unwrap()
    );
    let mut bad = vec![1.0; cols];
    bad[7] = f32::NAN;
    assert_eq!(dev.greedy_sketch(mat, sketch, &bad).unwrap(), None);
    let other = Sketch { of: 1, ..sketch };
    assert_eq!(dev.greedy_sketch(mat, other, &twin).unwrap(), None);
    dev.free_ptr(sketch.bits);
    dev.free_ptr(mat.ptr);
}

/// Danh sách của card chứa đúng `k` token đứng đầu của logits đầy đủ, điểm trùng từng bit.
#[test]
fn sketch_lists_the_same_leaders_as_the_full_logits() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    for (cols, turns) in [(COLS, 120), (1536, 36), (3584, 36)] {
        same_leaders(&mut dev, cols, turns);
    }
}

fn same_leaders(dev: &mut crate::gpu::drv::Device, cols: usize, turns: usize) {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let rows = BLOCK * 37 + 45;
    let mut raw = matrix(&mut rng, rows, cols);
    let row = raw.len() / rows;
    let copy = raw[300 * row..301 * row].to_vec();
    raw[9000 * row..9001 * row].copy_from_slice(&copy);
    let (mat, sketch) = upload(dev, &raw, rows);
    let mut logits = vec![0f32; rows];
    for turn in 0..turns {
        let mut x: Vec<f32> = (0..cols).map(|_| rng.normal()).collect();
        if turn % 3 == 1 {
            for _ in 0..3 {
                x[(rng.next() % cols as u64) as usize] *= 60.0;
            }
        }
        dev.gemv_kind(mat, &x, &mut logits).unwrap();
        let mut want: Vec<(f32, u32)> = logits.iter().copied().zip(0..).collect();
        want.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let k = [1, 20, 37][turn / 3 % 3];
        let mut got = dev.top_sketch(mat, sketch, &x, k).unwrap().unwrap();
        assert!(got.len() >= k, "{turn}: {} < {k}", got.len());
        got.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        // Mọi hàng trong danh sách là phần đầu của bảng xếp hạng thật, không thiếu hàng nào ở giữa.
        let bits = |t: &[(f32, u32)]| t.iter().map(|t| (t.0.to_bits(), t.1)).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want[..got.len()]), "{turn}");
    }
    // Mọi điểm bằng nhau thì danh sách tràn; NaN, hoặc `k` lớn hơn số khối: để host lo.
    let zero = vec![0.0; cols];
    assert_eq!(dev.top_sketch(mat, sketch, &zero, 20).unwrap(), None);
    let mut bad = vec![1.0; cols];
    bad[7] = f32::NAN;
    assert_eq!(dev.top_sketch(mat, sketch, &bad, 20).unwrap(), None);
    assert_eq!(
        dev.top_sketch(mat, sketch, &vec![1.0; cols], 39).unwrap(),
        None
    );
    dev.free_ptr(sketch.bits);
    dev.free_ptr(mat.ptr);
}

#[test]
#[ignore = "đo thời gian, cần GPU CUDA"]
fn sketch_timing() {
    let mut dev = open_or_skip().unwrap();
    let mut rng = Rng(77);
    let unit = matrix(&mut rng, 4096, COLS);
    let rows = 248_320;
    let raw: Vec<u8> = unit.iter().copied().cycle().take(rows * 1680).collect();
    let tick = std::time::Instant::now();
    drop(sketch_rows(&raw, rows, COLS));
    eprintln!("dựng {:?}", tick.elapsed());
    let (mat, sketch) = upload(&mut dev, &raw, rows);
    let x: Vec<f32> = (0..COLS).map(|_| rng.normal()).collect();
    for _ in 0..20 {
        dev.greedy(mat, &x).unwrap();
        dev.greedy_sketch(mat, sketch, &x).unwrap();
        dev.top_sketch(mat, sketch, &x, 20).unwrap();
    }
    eprintln!("{}", dev.kprof_flush().unwrap_or_default());
    let mut times = [Vec::new(), Vec::new(), Vec::new()];
    let mut logits = vec![0f32; rows];
    for turn in 0..201 {
        for mode in [turn % 3, (turn + 1) % 3, (turn + 2) % 3] {
            let tick = std::time::Instant::now();
            let got = match mode {
                0 => dev.gemv_kind(mat, &x, &mut logits).is_ok(),
                1 => dev.greedy_sketch(mat, sketch, &x).unwrap().is_some(),
                _ => dev.top_sketch(mat, sketch, &x, 20).unwrap().is_some(),
            };
            assert!(got);
            times[mode].push(tick.elapsed().as_micros());
        }
    }
    for (name, mut times) in ["cả logits", "một token", "20 token"].iter().zip(times) {
        times.sort_unstable();
        eprintln!("{name}: {} us", times[times.len() / 2]);
    }
}
