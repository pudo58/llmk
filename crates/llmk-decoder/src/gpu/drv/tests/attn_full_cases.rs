//! `attn_full.ptx` so với phép tính f64 trên CPU: norm, RoPE, mặt nạ nhân quả, chia khối và số head.

use super::super::attn_full::{FullCore, FullPrep, full_part_len, full_splits};
use super::*;
use crate::gpu::FullShape;

const HEAD: usize = 128;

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
/// xếp `(i, i + 64)`.
fn prepared(x: &[f32], pos: usize, norm: bool, pairs: bool) -> Vec<f64> {
    let mean = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / HEAD as f64;
    let y: Vec<f64> = x
        .iter()
        .map(|v| f64::from(*v) / if norm { (mean + 1e-6).sqrt() } else { 1.0 })
        .collect();
    let half = HEAD / 2;
    (0..HEAD)
        .map(|i| {
            let pair = i % half;
            let (sin, cos) = angle(pos, pair).sin_cos();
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

fn angle(pos: usize, pair: usize) -> f64 {
    pos as f64 * 1e6f64.powf(-(pair as f64) / 64.0)
}

/// Đầu ra của head `h` ở vị trí `pos`, `k` và `v` là hàng K/V của head đó ở mọi vị trí.
fn attend(q: &[f64], k: &[Vec<f64>], v: &[Vec<f64>]) -> Vec<f64> {
    let score: Vec<f64> = k
        .iter()
        .map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (HEAD as f64).sqrt())
        .collect();
    let max = score.iter().copied().fold(f64::MIN, f64::max);
    let p: Vec<f64> = score.iter().map(|s| (s - max).exp()).collect();
    let sum: f64 = p.iter().sum();
    (0..HEAD)
        .map(|d| p.iter().zip(v).map(|(p, v)| p * v[d]).sum::<f64>() / sum)
        .collect()
}

/// `base` vị trí cũ rồi `n` token mới. Chỗ chưa ghi của cache là NaN: kernel không được để nó lọt vào.
fn check(dev: &mut Device, shape: FullShape, (base, n, splits): (usize, usize, usize)) {
    let (nq, group, norm) = (shape.n_q, shape.n_q / shape.n_kv, !shape.pairs);
    let kv = shape.n_kv * HEAD;
    let raw_row = nq * HEAD + 2 * kv;
    let mut seed = 0x9e37_79b9 ^ (base * 31 + n) as u32;
    let raw = noise(n * raw_row, &mut seed);
    let (old_k, old_v) = (noise(base * kv, &mut seed), noise(base * kv, &mut seed));
    let cap = (base + n).next_multiple_of(256);
    let padded = |old: &[f32]| {
        let mut all = old.to_vec();
        all.resize(cap * kv, f32::NAN);
        all
    };
    let table: Vec<f32> = (base..base + n)
        .flat_map(|pos| (0..64).map(move |pair| angle(pos, pair).sin_cos()))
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
    let ones = put(&[1.0; HEAD]);
    let tab = put(&table);
    let qo = put(&vec![0.0; n * nq * HEAD]);
    let out = put(&vec![0.0; n * nq * HEAD]);
    let part = put(&vec![f32::NAN; full_part_len(nq, n, splits)]);
    let row = (kv * 4) as u64;
    let pk = praw + (nq * HEAD * 4) as u64;
    dev.full_prep(&FullPrep {
        shape,
        raw: [praw, pk, pk + row],
        norms: [if norm { ones } else { 0 }; 2],
        table: tab,
        q: qo,
        new: [k, v].map(|p| p + base as u64 * row / 2),
        tokens: n,
        eps: 1e-6,
    })
    .unwrap();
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
    })
    .unwrap();
    let mut got = vec![0f32; n * nq * HEAD];
    dev.read_f32(out, &mut got).unwrap();
    let wide = |row: &[f32]| row.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
    for g in 0..shape.n_kv {
        let at = |row: usize| row * kv + g * HEAD..row * kv + (g + 1) * HEAD;
        let mut ks: Vec<_> = (0..base).map(|p| wide(&old_k[at(p)])).collect();
        let mut vs: Vec<_> = (0..base).map(|p| wide(&old_v[at(p)])).collect();
        for t in 0..n {
            let row = &raw[t * raw_row..(t + 1) * raw_row];
            ks.push(prepared(
                &row[(nq + g) * HEAD..][..HEAD],
                base + t,
                norm,
                shape.pairs,
            ));
            vs.push(wide(&row[(nq + shape.n_kv + g) * HEAD..][..HEAD]));
            for h in g * group..(g + 1) * group {
                let q = prepared(&row[h * HEAD..][..HEAD], base + t, norm, shape.pairs);
                let want = attend(&q, &ks, &vs);
                let have = &got[(t * nq + h) * HEAD..][..HEAD];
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
    for ptr in [praw, ones, tab, k, v, qo, out, part] {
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
        // Qwen3-30B (kernel đóng sẵn), rồi nhóm 2, 4, 3 và 8 head qua tham số.
        for (n_q, n_kv, pairs) in [
            (32, 4, false),
            (16, 8, false),
            (32, 8, false),
            (24, 8, true),
            (32, 4, true),
        ] {
            let shape = FullShape::of((n_q, n_kv, HEAD), 2048, pairs).unwrap();
            check(&mut dev, shape, (base, n, splits));
        }
    }
}
