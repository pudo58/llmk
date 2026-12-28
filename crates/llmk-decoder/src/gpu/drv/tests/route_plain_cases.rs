//! `route_plain.ptx` so với softmax và chọn 8 bằng f64 trên CPU, kể cả khi logits bằng nhau.

use super::super::dense::Gemm;
use super::*;

#[test]
#[ignore = "cần GPU CUDA"]
fn plain_router_matches_the_cpu() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    const HID: usize = 256;
    // Quá một khối `ROUTE_BATCH_TILE` token.
    let n = 300;
    let mut seed = 0x1234_5677u32;
    let mut noise = |count: usize| -> Vec<f32> {
        (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as f32 / u32::MAX as f32 - 0.5) * 0.5
            })
            .collect()
    };
    // Hàng 3 và 100 của router trùng nhau: hai expert luôn bằng điểm.
    let mut w = noise(128 * HID);
    w.copy_within(3 * HID..4 * HID, 100 * HID);
    let mut x = noise(n * HID);
    // Token 7: mọi expert bằng điểm.
    x[7 * HID..8 * HID].fill(0.);
    let mut put = |data: &[f32]| {
        let ptr = dev.alloc(data.len() * 4).unwrap();
        dev.upload(ptr, f32_bytes(data)).unwrap();
        ptr
    };
    let (pw, px) = (put(&w), put(&x));
    let ys = put(&vec![f32::NAN; n * HID]);
    let gain: Vec<f32> = (0..n).map(|t| t as f32).collect();
    let inj = put(&gain);
    let router = DevMat {
        ptr: pw,
        rows: 128,
        cols: HID,
        kind: DevKind::F32,
    };
    let mut rbs = vec![[u32::MAX; 25]; n];
    let mut got_gain = vec![0f32; n];
    dev.moe_route_plain(router, px, ys, &mut rbs, (inj, &mut got_gain))
        .unwrap();
    assert_eq!(got_gain, gain);
    let mut y = vec![1f32; n * HID];
    dev.read_f32(ys, &mut y).unwrap();
    assert!(y.iter().all(|v| *v == 0.));
    for (t, rb) in rbs.iter().enumerate() {
        let x = &x[t * HID..][..HID];
        let logits: Vec<f64> = w
            .as_chunks::<HID>()
            .0
            .iter()
            .map(|row| {
                row.iter()
                    .zip(x)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum()
            })
            .collect();
        let mut order: Vec<usize> = (0..128).collect();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        let ids: Vec<usize> = rb[..8].iter().map(|&id| id as usize).collect();
        assert_eq!(ids, order[..8], "token {t}");
        let mass: f64 = ids.iter().map(|&i| logits[i].exp()).sum();
        for (slot, &i) in ids.iter().enumerate() {
            let gap = f64::from(f32::from_bits(rb[8 + slot])) - logits[i].exp() / mass;
            assert!(gap.abs() < 1e-5, "token {t} ô {slot}: {gap}");
        }
        assert_eq!(rb[16..], [0; 9], "token {t}: mọi expert phải báo trượt");
    }
    for ptr in [pw, px, ys, inj] {
        dev.free_ptr(ptr);
    }
}

/// Quá một khối `FFN_TILE` token, số token không chẵn 64, một cột đầu vào lớn hơn hẳn (`w` ở cột đó vẫn nhỏ).
/// Int8 lệch khoảng 1% mỗi phép nhân, qua ba phép không được quá 3%; FP16 gần như không lệch.
#[test]
#[ignore = "cần GPU CUDA"]
fn dense_ffn_matches_the_cpu() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    const HID: usize = 256;
    const INTER: usize = 768;
    let n = 600;
    let mut seed = 0x0bad_cafeu32;
    let mut noise = |count: usize, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                // Bội 1/1024 trong khoảng nhỏ: đúng cả khi ép về FP16.
                ((seed >> 22) as f32 - 512.0) / 1024.0 * scale
            })
            .collect()
    };
    let w: Vec<Vec<f32>> = (0..3).map(|_| noise(HID * INTER, 0.25)).collect();
    let mut x = noise(n * HID, 1.0);
    x.iter_mut().skip(5).step_by(HID).for_each(|v| *v *= 16.0);
    let mut put = |bytes: &[u8]| {
        let ptr = dev.alloc(bytes.len()).unwrap();
        dev.upload(ptr, bytes).unwrap();
        ptr
    };
    let half = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|v| llmk_cpu::f32_to_f16(*v).to_le_bytes())
            .collect()
    };
    let shapes = [(INTER, HID), (INTER, HID), (HID, INTER)];
    let mats: [DevMat; 3] = std::array::from_fn(|i| DevMat {
        ptr: put(&half(&w[i])),
        rows: shapes[i].0,
        cols: shapes[i].1,
        kind: DevKind::F16,
    });
    let px = put(f32_bytes(&x));
    let py = put(f32_bytes(&vec![f32::NAN; n * HID]));
    let dot = |a: &[f32], b: &[f64]| a.iter().zip(b).map(|(a, b)| f64::from(*a) * b).sum::<f64>();
    for (kind, most) in [(Gemm::Half, 1e-3), (Gemm::Int8, 3e-2)] {
        dev.ffn_lot(kind, mats, px, py, n).unwrap();
        let mut got = vec![0f32; n * HID];
        dev.read_f32(py, &mut got).unwrap();
        let (mut gap, mut size) = (0f64, 0f64);
        for t in [0, 1, 63, 511, 512, 599] {
            let row: Vec<f64> = x[t * HID..][..HID].iter().map(|v| f64::from(*v)).collect();
            let h: Vec<f64> = (0..INTER)
                .map(|i| {
                    let g = dot(&w[0][i * HID..][..HID], &row);
                    g / (1.0 + (-g).exp()) * dot(&w[1][i * HID..][..HID], &row)
                })
                .collect();
            for (i, y) in got[t * HID..][..HID].iter().enumerate() {
                let want = dot(&w[2][i * INTER..][..INTER], &h);
                gap += (f64::from(*y) - want).powi(2);
                size += want.powi(2);
            }
        }
        let error = (gap / size).sqrt();
        assert!(error < most, "{kind:?}: lệch {error}");
    }
    for ptr in mats.map(|m| m.ptr).into_iter().chain([px, py]) {
        dev.free_ptr(ptr);
    }
}
