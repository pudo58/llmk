use super::*;

#[test]
fn attention_prefix_rejects_future_indices() {
    let mut meta = Vec::new();
    assert!(attention_metadata(&mut meta, 2048, &[vec![2049]]).is_err());
    attention_metadata(&mut meta, 2048, &[vec![0, 2048], vec![0, 2049]]).unwrap();
    assert_eq!(meta[3].to_bits(), 8);
    assert_eq!(meta[7].to_bits(), 10);
}

/// Mục 4: `part_rows8` (8 head một block) ra cùng byte với `part_rows`, cả bảng partial lẫn
/// đầu ra sau `merge_rows`, với hàng causal, hàng sparse và đoạn có số vị trí lẻ.
#[test]
fn grouped_attention_matches_part_rows_bits() {
    let Some(mut dev) = super::super::tests::open_or_skip() else {
        return;
    };
    let mut seed = 0x2545_f491u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 2001) as f32 / 1000.0 - 1.0
    };
    let cases: [(usize, Vec<Vec<u32>>); 2] = [
        (3, vec![vec![], vec![0, 2], vec![], vec![1, 3, 4]]),
        (
            2046,
            vec![
                vec![],
                vec![],
                vec![1, 1024, 2048],
                (0..1950).step_by(3).collect(),
                vec![2050],
                (5..2046).collect(),
            ],
        ),
    ];
    for (base, sel_rows) in cases {
        let n = sel_rows.len();
        let rows = base + n + 1;
        let mut meta = Vec::new();
        let longest = attention_metadata(&mut meta, base, &sel_rows).unwrap();
        assert!(longest <= GROUP_CAP);
        let data = [n * 4096, rows * 512, rows * 512, n * 9216].map(|len| {
            let vals: Vec<f32> = (0..len).map(|_| next()).collect();
            let ptr = dev.alloc(len * 4).unwrap();
            dev.upload(ptr, f32_bytes(&vals)).unwrap();
            ptr
        });
        let [q, k, v, raw] = data;
        let part_len = n * 16 * 8 * 260;
        let parts = dev.alloc(part_len * 4).unwrap();
        let att = dev.alloc(n * 4096 * 4).unwrap();
        let sel = dev.alloc(meta.len() * 4).unwrap();
        dev.upload(sel, f32_bytes(&meta)).unwrap();
        let mut outs = Vec::new();
        for mode in [AttnRowMode::Base, AttnRowMode::Grouped] {
            dev.zero_dev(parts, part_len * 4).unwrap();
            dev.attention_core_rows(n as u32, q, k, v, parts, sel, raw, att, mode)
                .unwrap();
            let mut out = vec![0f32; n * 4096];
            dev.finish_into(att, &mut out).unwrap();
            let mut part = vec![0f32; part_len];
            dev.finish_into(parts, &mut part).unwrap();
            outs.push((out, part));
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&outs[0].1), bits(&outs[1].1), "partial base={base}");
        assert_eq!(bits(&outs[0].0), bits(&outs[1].0), "đầu ra base={base}");
        assert!(outs[0].0.iter().any(|&x| x != 0.), "đầu ra toàn 0");
        for p in [q, k, v, raw, parts, att, sel] {
            dev.free_ptr(p);
        }
    }
}

#[test]
fn split_attention_matches_prefix_and_sparse_means() {
    let Some(mut dev) = super::super::tests::open_or_skip() else {
        return;
    };
    // Q,K,gate=0 nên softmax đều, gain 1/2. Kiểm tra cả hai nhóm head
    // và các vị trí tương lai đã ghi vào KV nhưng chưa được phép đọc.
    let n = 5;
    let base = 2046;
    let sel_rows = [
        vec![],
        vec![],
        vec![1, 1024, 2048],
        (0..1950).step_by(3).collect(),
        vec![2050],
    ];
    let mut meta = Vec::new();
    attention_metadata(&mut meta, base, &sel_rows).unwrap();
    let sizes = [
        n * 4096,
        2052 * 512,
        2052 * 512,
        n * 16 * 8 * 260,
        meta.len(),
        n * 9216,
        n * 4096,
    ];
    let ptrs = sizes.map(|s| dev.alloc(s * 4).unwrap());
    for (p, s) in ptrs.into_iter().zip(sizes) {
        dev.zero_dev(p, s * 4).unwrap();
    }
    let [q, k, v, parts, sel, raw, att] = ptrs;
    let vals: Vec<f32> = (0..2052 * 512)
        .map(|i| (i / 512 + (i % 512) / 256 * 1024) as f32)
        .collect();
    dev.upload(v, f32_bytes(&vals)).unwrap();
    dev.upload(sel, f32_bytes(&meta)).unwrap();
    dev.attention_core_rows(n as u32, q, k, v, parts, sel, raw, att, AttnRowMode::Base)
        .unwrap();
    let mut got = vec![0.; n * 4096];
    dev.finish_into(att, &mut got).unwrap();
    for (t, row) in got.as_chunks::<4096>().0.iter().enumerate() {
        let s = &sel_rows[t];
        let (sum, len) = if s.is_empty() {
            let len = base + t + 1;
            ((len - 1) * len / 2, len)
        } else {
            (s.iter().sum::<u32>() as usize, s.len())
        };
        // Cộng offset của cả head trước khi chia như PV, chỉ làm tròn một lần.
        for (i, &f) in row.iter().enumerate() {
            let total = sum + len * 1024 * (i / 2048);
            assert_eq!(f, total as f32 / len as f32 * 0.5, "row {t} channel {i}");
        }
    }
    for p in ptrs {
        dev.free_ptr(p);
    }
}

/// `part_rows8_fast` ra cùng từng byte với `part_rows` và `part_rows8` trên causal, sparse và
/// các độ dài đoạn biên (0..=320, gồm `len > 2048` có đuôi khối sparse).
#[test]
fn grouped_attention_fast_matches_part_rows_bits() {
    let Some(mut dev) = super::super::tests::open_or_skip() else {
        return;
    };
    let mut seed = 0x9e37_79b9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 2001) as f32 / 1000.0 - 1.0
    };
    let cases: [(usize, Vec<Vec<u32>>); 4] = [
        (0, vec![vec![], vec![], vec![], vec![], vec![], vec![]]),
        (
            12,
            vec![
                vec![],
                vec![0],
                vec![0, 3, 7],
                vec![1, 2, 4, 8],
                vec![0, 1, 2, 3, 4, 5, 6, 7, 8],
                vec![0, 2, 4, 6, 8, 10, 12, 14, 15, 16, 17],
            ],
        ),
        (
            2046,
            vec![
                vec![],
                vec![],
                vec![1, 1024, 2048],
                (0..1950).step_by(3).collect(),
                (0..2048).collect(),
                (0..2047).collect(),
                (5..2046).collect(),
            ],
        ),
        (
            2558,
            vec![
                (0..2079).collect(),
                (0..2111).collect(),
                (0..2560).collect(),
            ],
        ),
    ];
    for (base, sel_rows) in cases {
        let n = sel_rows.len();
        let rows = base + n + 1;
        let mut meta = Vec::new();
        let longest = attention_metadata(&mut meta, base, &sel_rows).unwrap();
        assert!(longest <= GROUP_FAST_CAP);
        let data = [n * 4096, rows * 512, rows * 512, n * 9216].map(|len| {
            let vals: Vec<f32> = (0..len).map(|_| next()).collect();
            let ptr = dev.alloc(len * 4).unwrap();
            dev.upload(ptr, f32_bytes(&vals)).unwrap();
            ptr
        });
        let [q, k, v, raw] = data;
        let part_len = n * 16 * 8 * 260;
        let parts = dev.alloc(part_len * 4).unwrap();
        let att = dev.alloc(n * 4096 * 4).unwrap();
        let sel = dev.alloc(meta.len() * 4).unwrap();
        dev.upload(sel, f32_bytes(&meta)).unwrap();
        let mut outs = Vec::new();
        for mode in [AttnRowMode::Base, AttnRowMode::GroupedFast] {
            dev.zero_dev(parts, part_len * 4).unwrap();
            dev.attention_core_rows(n as u32, q, k, v, parts, sel, raw, att, mode)
                .unwrap();
            let mut out = vec![0f32; n * 4096];
            dev.finish_into(att, &mut out).unwrap();
            let mut part = vec![0f32; part_len];
            dev.finish_into(parts, &mut part).unwrap();
            outs.push((out, part));
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&outs[0].1),
            bits(&outs[1].1),
            "fast partial base={base}"
        );
        assert_eq!(bits(&outs[0].0), bits(&outs[1].0), "fast out base={base}");
        for p in [q, k, v, raw, parts, att, sel] {
            dev.free_ptr(p);
        }
    }
}

/// Đo tốc độ `part_rows8` vs `part_rows8_fast` trên cấu hình thật (tile=256, causal & sparse top-2048).
/// `cargo test --release -p llmk-decoder --lib attn_fast_bench -- --ignored --nocapture`
#[test]
#[ignore = "đo tốc độ attention prefill trên GPU thật"]
fn attn_fast_bench() {
    let mut dev = Device::open().unwrap();
    let n = 256usize;
    let total_kv = 4096usize;
    let q = dev.alloc_zero(n * 4096 * 4).unwrap();
    let k = dev.alloc_zero(total_kv * 512 * 4).unwrap();
    let v = dev.alloc_zero(total_kv * 512 * 4).unwrap();
    let raw = dev.alloc_zero(n * 9216 * 4).unwrap();
    let parts = dev.alloc_zero(n * 16 * 8 * 260 * 4).unwrap();
    let att = dev.alloc_zero(n * 4096 * 4).unwrap();

    let scenarios: [(&str, usize, Vec<Vec<u32>>); 2] = [
        ("causal_1024", 1024, vec![vec![]; n]),
        (
            "sparse_2048",
            3072,
            (0..n)
                .map(|t| (0..2048u32).map(|i| (i * 3 + t as u32) % 3072).collect())
                .collect(),
        ),
    ];
    for (label, base, sel_rows) in scenarios {
        let mut meta = Vec::new();
        attention_metadata(&mut meta, base, &sel_rows).unwrap();
        let sel = dev.alloc(meta.len() * 4).unwrap();
        dev.upload(sel, f32_bytes(&meta)).unwrap();
        for (name, mode) in [
            ("part_rows8", AttnRowMode::Grouped),
            ("part_rows8_fast", AttnRowMode::GroupedFast),
        ] {
            for _ in 0..5 {
                dev.attention_core_rows(n as u32, q, k, v, parts, sel, raw, att, mode)
                    .unwrap();
            }
            dev.stream_sync().unwrap();
            let iters = 40;
            let t = std::time::Instant::now();
            for _ in 0..iters {
                dev.attention_core_rows(n as u32, q, k, v, parts, sel, raw, att, mode)
                    .unwrap();
            }
            dev.stream_sync().unwrap();
            let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            eprintln!("{label:<14} {name:<16} {ms:.3} ms");
        }
        dev.free_ptr(sel);
    }
    for p in [q, k, v, raw, parts, att] {
        dev.free_ptr(p);
    }
}

/// `recur_rows_fast` phải ra cùng từng bit với `recur_rows` ở cả đầu ra `r` lẫn trạng thái
/// cuối `state`, trên các độ dài cửa sổ lẻ, nhỏ và đầy đủ (1..=512).
#[test]
fn recur_fast_matches_old_bits() {
    let Some(mut dev) = super::super::tests::open_or_skip() else {
        return;
    };
    let mut seed = 0x517c_c1b7u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 2001) as f32 / 1000.0 - 1.0
    };
    let state_len = 32 * 128 * 128;
    let init_state: Vec<f32> = (0..state_len).map(|_| next() * 0.25).collect();
    let max_m = 512usize;
    let qk_host: Vec<f32> = (0..max_m * 4096).map(|_| next() * 0.1).collect();
    let v_host: Vec<f32> = (0..max_m * 4096).map(|_| next() * 0.25).collect();
    let g_host: Vec<f32> = (0..max_m * 64)
        .map(|i| {
            if (i % 64) < 32 {
                -0.05 - next().abs() * 0.5
            } else {
                0.05 + next().abs() * 0.5
            }
        })
        .collect();
    let d_state = dev.alloc(state_len * 4).unwrap();
    let d_qk = dev.alloc(qk_host.len() * 4).unwrap();
    let d_v = dev.alloc(v_host.len() * 4).unwrap();
    let d_g = dev.alloc(g_host.len() * 4).unwrap();
    let d_r = dev.alloc(max_m * 4096 * 4).unwrap();
    dev.upload(d_qk, f32_bytes(&qk_host)).unwrap();
    dev.upload(d_v, f32_bytes(&v_host)).unwrap();
    dev.upload(d_g, f32_bytes(&g_host)).unwrap();

    let variants: [(&str, usize, u32, u32); 1] = [("recur_rows_fast", K_RECUR_FAST, 128, 64)];
    let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for m in [1usize, 2, 3, 4, 5, 7, 8, 9, 17, 63, 415, 512] {
        let mut count = m as u32;
        let (mut ps, mut pq, mut pv, mut pg, mut po) = (d_state, d_qk, d_v, d_g, d_r);
        dev.upload(d_state, f32_bytes(&init_state)).unwrap();
        dev.zero_dev(d_r, m * 4096 * 4).unwrap();
        dev.enqueue(
            dev.kernels[K_RECUR],
            1024,
            128,
            &mut [
                std::ptr::addr_of_mut!(ps).cast(),
                std::ptr::addr_of_mut!(pq).cast(),
                std::ptr::addr_of_mut!(pv).cast(),
                std::ptr::addr_of_mut!(pg).cast(),
                std::ptr::addr_of_mut!(po).cast(),
                std::ptr::addr_of_mut!(count).cast(),
            ],
        )
        .unwrap();
        let mut ref_r = vec![0f32; m * 4096];
        let mut ref_s = vec![0f32; state_len];
        dev.finish_into(d_r, &mut ref_r).unwrap();
        dev.finish_into(d_state, &mut ref_s).unwrap();
        assert!(ref_r.iter().any(|&x| x != 0.0), "ref_r rỗng m={m}");

        for &(label, kidx, grid, block) in &variants {
            dev.upload(d_state, f32_bytes(&init_state)).unwrap();
            dev.zero_dev(d_r, m * 4096 * 4).unwrap();
            dev.enqueue(
                dev.kernels[kidx],
                grid,
                block,
                &mut [
                    std::ptr::addr_of_mut!(ps).cast(),
                    std::ptr::addr_of_mut!(pq).cast(),
                    std::ptr::addr_of_mut!(pv).cast(),
                    std::ptr::addr_of_mut!(pg).cast(),
                    std::ptr::addr_of_mut!(po).cast(),
                    std::ptr::addr_of_mut!(count).cast(),
                ],
            )
            .unwrap();
            let mut got_r = vec![0f32; m * 4096];
            let mut got_s = vec![0f32; state_len];
            dev.finish_into(d_r, &mut got_r).unwrap();
            dev.finish_into(d_state, &mut got_s).unwrap();
            assert_eq!(bits(&ref_r), bits(&got_r), "{label} out m={m}");
            assert_eq!(bits(&ref_s), bits(&got_s), "{label} state m={m}");
        }
    }
    for p in [d_state, d_qk, d_v, d_g, d_r] {
        dev.free_ptr(p);
    }
}

/// Đo tốc độ `recur_rows` so với `recur_rows_fast` trên cửa sổ thật (`M=512` và `M=415`).
/// `cargo test --release -p llmk-decoder --lib recur_fast_bench -- --ignored --nocapture`
#[test]
#[ignore = "đo tốc độ DeltaNet recurrence trên GPU thật"]
fn recur_fast_bench() {
    let mut dev = Device::open().unwrap();
    let max_m = 512usize;
    let d_state = dev.alloc_zero(32 * 128 * 128 * 4).unwrap();
    let d_qk = dev.alloc_zero(max_m * 4096 * 4).unwrap();
    let d_v = dev.alloc_zero(max_m * 4096 * 4).unwrap();
    let d_g = dev.alloc_zero(max_m * 64 * 4).unwrap();
    let d_r = dev.alloc_zero(max_m * 4096 * 4).unwrap();

    let variants: [(&str, usize, u32, u32); 2] = [
        ("recur_rows", K_RECUR, 1024, 128),
        ("recur_fast", K_RECUR_FAST, 128, 64),
    ];
    for m in [512usize, 415] {
        let mut count = m as u32;
        let (mut ps, mut pq, mut pv, mut pg, mut po) = (d_state, d_qk, d_v, d_g, d_r);
        for &(label, kidx, grid, block) in &variants {
            let mut launch = |d: &Device| {
                d.enqueue(
                    d.kernels[kidx],
                    grid,
                    block,
                    &mut [
                        std::ptr::addr_of_mut!(ps).cast(),
                        std::ptr::addr_of_mut!(pq).cast(),
                        std::ptr::addr_of_mut!(pv).cast(),
                        std::ptr::addr_of_mut!(pg).cast(),
                        std::ptr::addr_of_mut!(po).cast(),
                        std::ptr::addr_of_mut!(count).cast(),
                    ],
                )
            };
            for _ in 0..10 {
                launch(&dev).unwrap();
            }
            dev.stream_sync().unwrap();
            let iters = 100;
            let t = std::time::Instant::now();
            for _ in 0..iters {
                launch(&dev).unwrap();
            }
            dev.stream_sync().unwrap();
            let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            eprintln!(
                "m={m:<3} {label:<12} {ms:.3} ms (240x = {:.1} ms)",
                ms * 240.0
            );
        }
    }
    for p in [d_state, d_qk, d_v, d_g, d_r] {
        dev.free_ptr(p);
    }
}
