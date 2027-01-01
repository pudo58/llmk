//! Kernel MXFP4 (`mxfp4.ptx`) so với công thức viết thẳng trên CPU.

use super::*;
use crate::gpu::Fp4Use;

const HIDDEN: usize = 192;
const INTER: usize = 64;

fn random(seed: &mut u32) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed
}

fn weights(rows: usize, cols: usize, seed: &mut u32) -> Vec<u8> {
    let mut raw = Vec::new();
    for _ in 0..rows * cols / 32 {
        raw.push(118 + (random(seed) % 7) as u8);
        raw.extend((0..16).map(|_| random(seed) as u8));
    }
    raw
}

fn floats(n: usize, span: f32, seed: &mut u32) -> Vec<f32> {
    let mut one = || (random(seed) % 2001) as f32 / 1000.0 - 1.0;
    (0..n).map(|_| one() * span).collect()
}

/// `W x` bằng f32, từng khối một.
fn product(raw: &[u8], cols: usize, x: &[f32]) -> Vec<f32> {
    use llmk_consts::cpu::mxfp4::{BLOCK, VALUES};
    let row = |blocks: &[u8]| -> f32 {
        let mut sum = 0.0;
        for (block, x) in blocks
            .as_chunks::<BLOCK>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0)
        {
            let gain = 2f32.powi(i32::from(block[0]) - 128);
            for (i, x) in x.iter().enumerate() {
                let byte = block[1 + i % 16];
                let code = if i < 16 { byte & 15 } else { byte >> 4 };
                sum += f32::from(VALUES[usize::from(code)]) * gain * x;
            }
        }
        sum
    };
    raw.chunks_exact(cols / 32 * BLOCK).map(row).collect()
}

struct Case {
    mats: [Vec<u8>; 3],
    bias: [Vec<f32>; 3],
}

impl Case {
    fn new(seed: &mut u32) -> Self {
        Self {
            mats: [
                weights(INTER, HIDDEN, seed),
                weights(INTER, HIDDEN, seed),
                weights(HIDDEN, INTER, seed),
            ],
            bias: [
                floats(INTER, 9.0, seed),
                floats(INTER, 9.0, seed),
                floats(HIDDEN, 1.0, seed),
            ],
        }
    }

    fn expert(&self, x: &[f32]) -> Vec<f32> {
        let mut h = product(&self.mats[0], HIDDEN, x);
        let u = product(&self.mats[1], HIDDEN, x);
        for (i, g) in h.iter_mut().enumerate() {
            let a = (*g + self.bias[0][i]).min(7.0);
            *g = a / (1.0 + (-1.702 * a).exp()) * ((u[i] + self.bias[1][i]).clamp(-7.0, 7.0) + 1.0);
        }
        let mut d = product(&self.mats[2], INTER, &h);
        d.iter_mut().zip(&self.bias[2]).for_each(|(d, b)| *d += b);
        d
    }

    fn put(&self, dev: &mut Device) -> super::super::Fp4Expert {
        let mut up = |bytes: &[u8]| {
            let ptr = dev.alloc(bytes.len()).unwrap();
            dev.upload(ptr, bytes).unwrap();
            ptr
        };
        super::super::Fp4Expert {
            mats: std::array::from_fn(|i| up(&self.mats[i])),
            bias: std::array::from_fn(|i| up(f32_bytes(&self.bias[i]))),
        }
    }
}

fn close(got: &[f32], want: &[f32], slack: f32, what: &str) {
    let size = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (i, (got, want)) in got.iter().zip(want).enumerate() {
        assert!(
            (got - want).abs() <= slack * size,
            "{what} {i}: {got} {want}"
        );
    }
}

fn read(dev: &mut Device, ptr: u64, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    dev.read_device(ptr, f32_bytes_mut(&mut out)).unwrap();
    out
}

#[test]
#[ignore = "cần GPU CUDA"]
fn fp4_token_matches_the_formula() {
    let mut dev = Device::open().unwrap();
    let mut seed = 0x1234_5678;
    let cases = [Case::new(&mut seed), Case::new(&mut seed)];
    let x = floats(HIDDEN, 2.0, &mut seed);
    let px = dev.alloc(HIDDEN * 4).unwrap();
    dev.upload(px, f32_bytes(&x)).unwrap();
    let experts = [(cases[0].put(&mut dev), 0.7), (cases[1].put(&mut dev), 0.3)];
    let y = dev.fp4_token(&experts, px, (HIDDEN, INTER)).unwrap();
    let got = read(&mut dev, y, HIDDEN);
    let (a, b) = (cases[0].expert(&x), cases[1].expert(&x));
    let want: Vec<f32> = a.iter().zip(&b).map(|(a, b)| 0.7 * a + 0.3 * b).collect();
    close(&got, &want, 1e-5, "token");
}

/// Cả hai đường của lô: ít token thì nhân thẳng, nhiều token thì qua FP16. Hàng không có trong danh sách
/// phải giữ nguyên.
#[test]
#[ignore = "cần GPU CUDA"]
fn fp4_lot_matches_the_formula() {
    let mut dev = Device::open().unwrap();
    let mut seed = 0x0bad_cafe;
    let case = Case::new(&mut seed);
    let expert = case.put(&mut dev);
    let n = 700;
    let x = floats(n * HIDDEN, 2.0, &mut seed);
    let px = dev.alloc(x.len() * 4).unwrap();
    dev.upload(px, f32_bytes(&x)).unwrap();
    let py = dev.alloc(x.len() * 4).unwrap();
    for (count, slack) in [(3, 1e-5), (600, 4e-3)] {
        let rows: Vec<u32> = (0..count).map(|i| (i * 11 % n) as u32).collect();
        let gains = floats(count, 1.0, &mut seed);
        let start = floats(n * HIDDEN, 1.0, &mut seed);
        dev.upload(py, f32_bytes(&start)).unwrap();
        let list = dev.alloc(count * 8).unwrap();
        let mut bytes: Vec<u8> = rows.iter().flat_map(|r| r.to_le_bytes()).collect();
        bytes.extend_from_slice(f32_bytes(&gains));
        dev.upload(list, &bytes).unwrap();
        let job = Fp4Use {
            rows: list,
            weights: list + (count * 4) as u64,
            count,
        };
        dev.fp4_lot(expert, job, px, py, (HIDDEN, INTER)).unwrap();
        let mut want = start;
        for (&row, gain) in rows.iter().zip(&gains) {
            let at = row as usize * HIDDEN;
            let y = case.expert(&x[at..at + HIDDEN]);
            want[at..at + HIDDEN]
                .iter_mut()
                .zip(y)
                .for_each(|(w, y)| *w += gain * y);
        }
        let got = read(&mut dev, py, n * HIDDEN);
        close(&got, &want, slack, &format!("lô {count}"));
    }
}

/// Cộng hàng từ host: chỉ các hàng trong danh sách đổi, và đổi đúng từng bit.
#[test]
#[ignore = "cần GPU CUDA"]
fn rows_add_touches_only_the_listed_rows() {
    let mut dev = Device::open().unwrap();
    let mut seed = 0x5eed_1234;
    let rows = [5u32, 0, 17];
    let start = floats(20 * HIDDEN, 1.0, &mut seed);
    let more = floats(rows.len() * HIDDEN, 1.0, &mut seed);
    let y = dev.alloc(start.len() * 4).unwrap();
    dev.upload(y, f32_bytes(&start)).unwrap();
    // Các hàng, một hàng bias 0, số hàng rồi hệ số 1.
    let mut side = more.clone();
    side.resize(more.len() + HIDDEN, 0.0);
    side.extend(rows.map(f32::from_bits));
    side.extend([1.0; 3]);
    let d = dev.alloc(side.len() * 4).unwrap();
    dev.upload(d, f32_bytes(&side)).unwrap();
    let bias = d + (more.len() * 4) as u64;
    let list = bias + (HIDDEN * 4) as u64;
    dev.rows_add((d, bias), (list, list + 12), y, (rows.len(), HIDDEN))
        .unwrap();
    let mut want = start;
    for (&row, add) in rows.iter().zip(more.as_chunks::<HIDDEN>().0) {
        let at = row as usize * HIDDEN;
        want[at..at + HIDDEN]
            .iter_mut()
            .zip(add)
            .for_each(|(w, a)| *w += a);
    }
    let got = read(&mut dev, y, want.len());
    assert!(
        got.iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}
