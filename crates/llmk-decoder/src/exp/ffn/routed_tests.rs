use super::*;
use GemvDType::{BF16, Q4K, Q6K};
use llmk_consts::cpu::q6k::Q6_K_BLOCK;
use llmk_consts::cpu::quant::{Q4_K_BLOCK, QK_K};

fn weights(ty: GemvDType, n: usize, seed: usize) -> Vec<u8> {
    if ty == BF16 {
        return (0..n)
            .flat_map(|i| (0x3b00 + ((i + seed) % 128) as u16).to_le_bytes())
            .collect();
    }
    let block = if ty == Q4K { Q4_K_BLOCK } else { Q6_K_BLOCK };
    let mut w: Vec<_> = (0..n / QK_K * block)
        .map(|i| (i * 31 + i / 13 + seed) as u8)
        .collect();
    for b in w.chunks_exact_mut(block) {
        if ty == Q4K {
            b[..4].copy_from_slice(&[0, 0x10, 0, 0x0c]);
        } else {
            b[block - 2..].copy_from_slice(&[0, 0x08]);
        }
    }
    w
}

#[test]
fn routed_batched_matches_separate_gemv_bitwise() {
    let (hidden, inter) = (3 * QK_K, QK_K);
    let picked = [2, 0, 1];
    let scales = [0.17, 0.52, 0.31];
    let x: Vec<_> = (0..hidden).map(|i| (i % 23) as f32 * 0.1 - 1.1).collect();
    let pool = WorkerPool::new(3);
    for types in [[Q4K, Q4K, Q6K], [Q4K, Q6K, Q4K], [Q4K, BF16, BF16]] {
        let mut expected = vec![0.125; hidden];
        let mut got = expected.clone();
        let mut packed = Vec::new();
        let mut lens = [0; 3];
        for &eid in &picked {
            let parts = std::array::from_fn(|i| {
                weights(types[i], hidden * inter, 37 * eid as usize + 11 * i)
            });
            lens = parts.each_ref().map(Vec::len);
            assert!(lens.iter().all(|&len| len > TASK_BYTES));
            let [gate, up, down] = &parts;
            let mut a = vec![0.; inter];
            let mut u = vec![0.; inter];
            let mut y = vec![0.; hidden];
            gemv(types[0], gate, inter, hidden, &x, &mut a).unwrap();
            gemv(types[1], up, inter, hidden, &x, &mut u).unwrap();
            llmk_cpu::silu_inplace(&mut a);
            for (v, b) in a.iter_mut().zip(u) {
                *v *= b;
            }
            gemv(types[2], down, hidden, inter, &a, &mut y).unwrap();
            for (slot, v) in expected.iter_mut().zip(y) {
                *slot += scales[eid as usize] * v;
            }
            packed.push(parts.concat());
        }
        let blobs: Vec<_> = packed.iter().map(Vec::as_slice).collect();
        pool.install(|| {
            routed_batched(
                &blobs, &picked, &scales, &lens, types, hidden, inter, &x, &mut got,
            )
            .unwrap();
        });
        assert!(expected.iter().any(|&v| v != 0.125));
        for (i, (&a, &b)) in got.iter().zip(&expected).enumerate() {
            assert!(b.is_finite());
            assert_eq!(a.to_bits(), b.to_bits(), "{types:?} row={i}");
        }
    }
}
