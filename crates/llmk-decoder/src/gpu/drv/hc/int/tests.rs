use super::super::super::tests::open_or_skip;
use super::*;

fn noise(len: usize, mut seed: u32) -> Vec<u32> {
    (0..len)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        })
        .collect()
}

/// Q4_K ngẫu nhiên, `d` và `dmin` cỡ trọng số HC thật.
fn q4(rows: usize, cols: usize) -> Vec<u8> {
    let mut raw: Vec<u8> = noise(rows * cols / 256 * 36, 7)
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    for block in raw.as_chunks_mut::<144>().0 {
        let (d, dmin) = (
            2e-4 * (1.0 + f32::from(block[0]) / 256.),
            1.5e-3 * (1.0 + f32::from(block[2]) / 256.),
        );
        block[..2].copy_from_slice(&llmk_cpu::f32_to_f16(d).to_le_bytes());
        block[2..4].copy_from_slice(&llmk_cpu::f32_to_f16(dmin).to_le_bytes());
    }
    raw
}

/// So với FP64 ở hai hình dạng của HC, đầu vào có cột lớn hơn hẳn; in kèm số của ba lượt FP16.
#[test]
#[ignore = "cần GPU CUDA"]
fn integer_hc_stays_near_the_exact_product() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    for (m, n, k, splits) in [
        (256usize, 256usize, 8192usize, 8usize),
        (256, 8192, 256, 1),
        (37, 256, 8192, 8),
        (5, 8192, 256, 1),
    ] {
        let raw = q4(n, k);
        let mut w = vec![0f32; n * k];
        for (block, out) in raw
            .as_chunks::<144>()
            .0
            .iter()
            .zip(w.as_chunks_mut::<256>().0)
        {
            llmk_cpu::dequant_block_q4_k(block, out).unwrap();
        }
        let mut x: Vec<f32> = noise(m * k, 99)
            .into_iter()
            .map(|v| (v as f32 / 2f32.powi(31) - 1.) * 0.7)
            .collect();
        x.iter_mut().skip(11).step_by(1000).for_each(|v| *v *= 60.);
        let mut put = |bytes: &[u8]| {
            let ptr = dev.alloc(bytes.len()).unwrap();
            dev.upload(ptr, bytes).unwrap();
            ptr
        };
        let mat = DevMat {
            ptr: put(&raw),
            rows: n,
            cols: k,
            kind: DevKind::Q4,
        };
        let px = put(f32_bytes(&x));
        let mut room = |bytes: usize| dev.alloc(bytes).unwrap();
        let to = IntMat {
            q: room(n * k),
            w: room(n * k / 4),
        };
        let pad = m.next_multiple_of(64);
        let (tmp, y, part) = (
            room(hc_int_tmp(m, k, splits)),
            room(m * n * 4),
            room(splits * m * n * 4),
        );
        let (hi, lo) = (
            (room(n * k * 2), room(n * k * 2)),
            (room(pad * k * 2), room(pad * k * 2)),
        );
        let part = (splits > 1).then_some((part, splits));
        let gap = |dev: &mut Device| {
            let mut got = vec![0f32; m * n];
            dev.read_f32(y, &mut got).unwrap();
            let (mut gap, mut size) = (0f64, 0f64);
            for t in [0, m / 2, m - 1] {
                for r in (0..n).step_by(n / 64) {
                    let want: f64 = w[r * k..][..k]
                        .iter()
                        .zip(&x[t * k..][..k])
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    gap += (f64::from(got[t * n + r]) - want).powi(2);
                    size += want * want;
                }
            }
            (gap / size).sqrt()
        };
        let time = |dev: &mut Device, run: &dyn Fn(&Device)| {
            dev.stream_sync().unwrap();
            let start = std::time::Instant::now();
            (0..200).for_each(|_| run(dev));
            dev.stream_sync().unwrap();
            start.elapsed().as_secs_f64() * 5000.
        };
        dev.hc_int_mat(mat, to).unwrap();
        let int = |dev: &Device| dev.hc_int_dense(px, to, y, tmp, (m, n, k), part).unwrap();
        let ms = time(&mut dev, &int);
        let exact = gap(&mut dev);
        dev.expand_dense_split(mat, hi.0, hi.1).unwrap();
        let half = |dev: &Device| {
            dev.dense_split_shaped(px, k, hi, y, lo, (m, n, k), part)
                .unwrap()
        };
        let old_ms = time(&mut dev, &half);
        let old = gap(&mut dev);
        eprintln!(
            "m={m} n={n} k={k}: số nguyên lệch {exact:.2e}, {ms:.0} us; FP16 lệch {old:.2e}, {old_ms:.0} us"
        );
        assert!(exact < 5e-6, "{m} {n} {k}: {exact}");
    }
}
