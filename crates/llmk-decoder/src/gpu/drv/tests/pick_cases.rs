//! Điểm khối của `pick_scan` phải trùng từng bit với phép nhân số nguyên trên CPU, và không sót khối nào.

use super::*;
use crate::gpu::drv::{KeyLanes, ScanRow};
use llmk_consts::decoder::exp::long::{LANE, LANE_BYTES};
use llmk_consts::decoder::gpu::drv::long::{SCAN_LANES, SCAN_TILE};

fn byte(seed: &mut u64) -> u8 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed >> 33) as u8
}

struct Keys {
    bytes: Vec<u8>,
    scale: Vec<f32>,
}

impl Keys {
    fn new(lanes: usize, seed: &mut u64) -> Self {
        Self {
            bytes: (0..lanes * LANE_BYTES).map(|_| byte(seed)).collect(),
            scale: (0..lanes * LANE)
                .map(|_| 1.0 / (f32::from(byte(seed)) + 9.0))
                .collect(),
        }
    }

    fn score(&self, q: &ScanRow, block: usize) -> f32 {
        let (lane, at) = (block / LANE, block % LANE);
        let keys = &self.bytes[lane * LANE_BYTES..];
        let mut total = 0;
        for (packed, bias) in q.packed.iter().zip(q.bias) {
            let mut sum = -bias;
            for (g, q) in packed.iter().enumerate() {
                for (d, q) in q.to_le_bytes().into_iter().enumerate() {
                    sum += i32::from(keys[g * 32 + at * 4 + d]) * i32::from(q as i8);
                }
            }
            total += sum.max(0);
        }
        total as f32 * self.scale[block]
    }
}

#[test]
fn card_scores_every_block_like_the_cpu() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let mut seed = 0x9E37_79B9_7F4A_7C15;
    // Hơn một khối luồng theo cả hai chiều, và không chia hết.
    let (lanes, rows) = (SCAN_LANES + 37, SCAN_TILE + 45);
    let keys = Keys::new(lanes, &mut seed);
    let queries: Vec<ScanRow> = (0..rows)
        .map(|i| {
            let mut packed = [[0; 32]; 4];
            let mut bias = [0; 4];
            for (head, bias) in packed.iter_mut().zip(&mut bias) {
                for word in head {
                    let bytes = [(); 4].map(|()| byte(&mut seed).max(1));
                    *bias += 128 * bytes.iter().map(|&b| i32::from(b as i8)).sum::<i32>();
                    *word = i32::from_le_bytes(bytes);
                }
            }
            ScanRow {
                packed,
                bias,
                least: 0.0,
                blocks: (lanes * LANE - 3 * i) as u32,
            }
        })
        .collect();
    let queries: Vec<ScanRow> = queries
        .into_iter()
        .map(|mut q| {
            // Ngưỡng là đúng điểm của một khối, nên phép so bằng cũng được thử.
            let mut scores: Vec<f32> = (0..q.blocks as usize).map(|b| keys.score(&q, b)).collect();
            scores.sort_by(|a, b| b.total_cmp(a));
            q.least = scores[700];
            q
        })
        .collect();
    let all = KeyLanes {
        count: lanes,
        lane: &|at| {
            (
                &keys.bytes[at * LANE_BYTES..][..LANE_BYTES],
                &keys.scale[at * LANE..][..LANE],
            )
        },
    };
    dev.scan_open(lanes).unwrap();
    dev.scan_keys(all).unwrap();
    // Hai phần gối nhau, phần sau ít query hơn.
    dev.scan_part(0, &queries).unwrap();
    dev.scan_part(1, &queries[..5]).unwrap();
    for (part, rows) in [(0, rows), (1, 5)] {
        let got = dev.scan_wait(part).unwrap();
        for (tile, queries) in queries[..rows].chunks(SCAN_TILE).enumerate() {
            let mut hits = vec![Vec::new(); queries.len()];
            for hit in got.tile(tile).unwrap() {
                hits[(hit.tag >> 24) as usize].push((hit.tag & 0xFF_FFFF, hit.score.to_bits()));
            }
            for (i, (q, mut got)) in queries.iter().zip(hits).enumerate() {
                got.sort_unstable();
                let want: Vec<(u32, u32)> = (0..q.blocks)
                    .map(|b| (b, keys.score(q, b as usize)))
                    .filter(|(_, score)| *score >= q.least)
                    .map(|(b, score)| (b, score.to_bits()))
                    .collect();
                assert!(want.len() > 700);
                assert_eq!(got, want, "phần {part}, nhóm {tile}, query {i}");
            }
        }
    }
    dev.scan_free();
}
