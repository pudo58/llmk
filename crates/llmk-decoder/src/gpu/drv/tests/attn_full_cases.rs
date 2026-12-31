//! `attn_full.ptx` so với phép tính f64 trên CPU: norm, RoPE, mặt nạ nhân quả, chia khối và số head.

use super::super::attn_full::{FullCore, FullPrep, full_part_len, full_splits};
use super::*;
use crate::gpu::FullShape;

fn noise(n: usize, seed: &mut u32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            (*seed as f32 / u32::MAX as f32 - 0.5) * 3.0
        })
        .collect()
}

/// RMSNorm với trọng số 1 (khi `norm`) rồi RoPE của một head. `pairs`: cặp là `(2i, 2i + 1)`, kết quả vẫn
/// xếp `(i, i + head / 2)`.
fn prepared(x: &[f32], pos: usize, norm: bool, pairs: bool) -> Vec<f64> {
    let mean = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / x.len() as f64;
    let y: Vec<f64> = x
        .iter()
        .map(|v| f64::from(*v) / if norm { (mean + 1e-6).sqrt() } else { 1.0 })
        .collect();
    let half = x.len() / 2;
    (0..x.len())
        .map(|i| {
            let pair = i % half;
            let (sin, cos) = angle(pos, pair, half).sin_cos();
            let (a, b) = match pairs {
                true => (y[2 * pair], y[2 * pair + 1]),
                _ => (y[pair], y[pair + half]),
            };
            if i < half {
                a * cos - b * sin
            } else {
                a * sin + b * cos
            }
        })
        .collect()
}

fn angle(pos: usize, pair: usize, half: usize) -> f64 {
    pos as f64 * 1e6f64.powf(-(pair as f64) / half as f64)
}

/// Đầu ra của head `h` ở vị trí `pos`, `k` và `v` là hàng K/V của head đó ở mọi vị trí.
/// `sink`: thêm một điểm có giá trị 0.
fn attend(q: &[f64], k: &[Vec<f64>], v: &[Vec<f64>], sink: Option<f64>) -> Vec<f64> {
    let score: Vec<f64> = k
        .iter()
        .map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (q.len() as f64).sqrt())
        .collect();
    let max = score
        .iter()
        .copied()
        .fold(sink.unwrap_or(f64::MIN), f64::max);
    let p: Vec<f64> = score.iter().map(|s| (s - max).exp()).collect();
    let sum = p.iter().sum::<f64>() + sink.map_or(0.0, |s| (s - max).exp());
    (0..q.len())
        .map(|d| p.iter().zip(v).map(|(p, v)| p * v[d]).sum::<f64>() / sum)
        .collect()
}

/// `base` vị trí cũ rồi `n` token mới. Chỗ chưa ghi của cache là NaN: kernel không được để nó lọt vào.
fn check(dev: &mut Device, shape: FullShape, (base, n, splits): (usize, usize, usize)) {
    let (nq, group, head) = (shape.n_q, shape.n_q / shape.n_kv, shape.head);
    let norm = !shape.pairs && !shape.bias;
    let kv = shape.n_kv * head;
    let raw_row = nq * head + 2 * kv;
    let mut seed = 0x9e37_79b9 ^ (base * 31 + n) as u32;
    let raw = noise(n * raw_row, &mut seed);
    let bias = noise(raw_row, &mut seed);
    let (old_k, old_v) = (noise(base * kv, &mut seed), noise(base * kv, &mut seed));
    let cap = (base + n).next_multiple_of(256);
    let padded = |old: &[f32]| {
        let mut all = old.to_vec();
        all.resize(cap * kv, f32::NAN);
        all
    };
    let table: Vec<f32> = (base..base + n)
        .flat_map(|pos| (0..head / 2).map(move |pair| angle(pos, pair, head / 2).sin_cos()))
        .flat_map(|(s, c)| [s as f32, c as f32])
        .collect();
    let (ks, vs) = (padded(&old_k), padded(&old_v));
    // Cache trên card là FP16.
    let mut half = |data: &[f32]| {
        let bytes: Vec<u8> = data
            .iter()
            .flat_map(|v| llmk_cpu::f32_to_f16(*v).to_le_bytes())
            .collect();
        let ptr = dev.alloc(bytes.len()).unwrap();
        dev.upload(ptr, &bytes).unwrap();
        ptr
    };
    let (k, v) = (half(&ks), half(&vs));
    let mut put = |data: &[f32]| {
        let ptr = dev.alloc(data.len() * 4).unwrap();
        dev.upload(ptr, f32_bytes(data)).unwrap();
        ptr
    };
    let praw = put(&raw);
    let ones = put(&vec![1.0; head]);
    let shift = put(&bias);
    let sinks = noise(nq, &mut seed);
    let psinks = put(&sinks);
    let tab = put(&table);
    let qo = put(&vec![0.0; n * nq * head]);
    let out = put(&vec![0.0; n * nq * head]);
    let part = put(&vec![f32::NAN; full_part_len(shape, n, splits)]);
    let row = (kv * 4) as u64;
    let pk = praw + (nq * head * 4) as u64;
    // Một token: kernel ghi thêm bản sao hàng K, V mới (vùng ghim khi chạy thật).
    let copy = put(&vec![0.0; kv]);
    dev.full_prep(&FullPrep {
        shape,
        raw: [praw, pk, pk + row],
        norms: match (shape.bias, norm) {
            (true, _) => [shift, 0],
            (_, true) => [ones; 2],
            _ => [0; 2],
        },
        table: tab,
        q: qo,
        new: [k, v].map(|p| p + base as u64 * row / 2),
        tokens: n,
        eps: 1e-6,
        host: if n == 1 { copy } else { 0 },
    })
    .unwrap();
    if n == 1 {
        let row = (kv * 2) as u64;
        let (mut have, mut want) = (vec![0u8; 2 * kv * 2], vec![0u8; kv * 2]);
        dev.dtoh_bytes(&mut have, copy).unwrap();
        for (cache, got) in [k, v].iter().zip(have.chunks(kv * 2)) {
            dev.dtoh_bytes(&mut want, cache + base as u64 * row)
                .unwrap();
            assert!(got == want, "{shape:?}: bản sao K/V lệch cache");
        }
    }
    dev.full_core(&FullCore {
        shape,
        q: qo,
        k,
        v,
        part,
        out,
        base,
        tokens: n,
        splits,
        sinks: if shape.sinks { psinks } else { 0 },
    })
    .unwrap();
    let mut got = vec![0f32; n * nq * head];
    dev.read_f32(out, &mut got).unwrap();
    let raw: Vec<f32> = match shape.bias {
        true => raw
            .iter()
            .zip(bias.iter().cycle())
            .map(|(x, b)| x + b)
            .collect(),
        false => raw,
    };
    let wide = |row: &[f32]| row.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
    for g in 0..shape.n_kv {
        let at = |row: usize| row * kv + g * head..row * kv + (g + 1) * head;
        let mut ks: Vec<_> = (0..base).map(|p| wide(&old_k[at(p)])).collect();
        let mut vs: Vec<_> = (0..base).map(|p| wide(&old_v[at(p)])).collect();
        for t in 0..n {
            let row = &raw[t * raw_row..(t + 1) * raw_row];
            ks.push(prepared(
                &row[(nq + g) * head..][..head],
                base + t,
                norm,
                shape.pairs,
            ));
            vs.push(wide(&row[(nq + shape.n_kv + g) * head..][..head]));
            for h in g * group..(g + 1) * group {
                let q = prepared(&row[h * head..][..head], base + t, norm, shape.pairs);
                let from = match shape.window {
                    0 => 0,
                    window => ks.len().saturating_sub(window),
                };
                let sink = shape.sinks.then(|| f64::from(sinks[h]));
                let want = attend(&q, &ks[from..], &vs[from..], sink);
                let have = &got[(t * nq + h) * head..][..head];
                for (a, b) in have.iter().zip(&want) {
                    let gap = (f64::from(*a) - b).abs();
                    assert!(
                        gap < 3e-3,
                        "{shape:?} base {base} token {t} head {h}: {a} {b}"
                    );
                }
            }
        }
    }
    for ptr in [praw, ones, shift, psinks, copy, tab, k, v, qo, out, part] {
        dev.free_ptr(ptr);
    }
}

#[test]
#[ignore = "cần GPU CUDA"]
fn full_attention_matches_the_cpu() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    // Mép đoạn 16 vị trí, tile lẻ, ít vị trí hơn số warp, và một token chia nhiều khối.
    for (base, n, splits) in [
        (0, 1, 1),
        (0, 19, 1),
        (13, 6, 1),
        (255, 1, 8),
        (700, 1, full_splits(1, 701)),
        (300, 3, 2),
        // Từ `WIDE_MIN` token: khối 128 hàng, mép đoạn 32 vị trí, khối cuối thiếu token.
        (0, 32, 1),
        (31, 33, 1),
        (450, 150, 1),
    ] {
        // Qwen3-30B (kernel đóng sẵn), rồi nhóm 2, 4, 3 và 8 head qua tham số, bias với nhóm 7 và 6 head
        // (Qwen2.5), và head 64.
        for (heads, pairs, bias) in [
            ((32, 4, 128), false, false),
            ((16, 8, 128), false, false),
            ((32, 8, 128), false, false),
            ((24, 8, 128), true, false),
            ((32, 4, 128), true, false),
            ((28, 4, 128), false, true),
            ((12, 2, 128), false, true),
            ((32, 8, 64), true, false),
            ((16, 2, 64), false, false),
            ((12, 4, 64), false, true),
        ] {
            let shape = FullShape::of(heads, 2048, pairs, bias).unwrap();
            check(&mut dev, shape, (base, n, splits));
        }
        // gpt-oss: sink, có và không có cửa sổ.
        for window in [None, Some(128), Some(20)] {
            let shape = FullShape::with_sinks((64, 8, 64), 2880, window).unwrap();
            check(&mut dev, shape, (base, n, splits));
        }
    }
}
