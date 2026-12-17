use super::*;

fn xorshift(seed: &mut u32) -> u32 {
    let mut s = *seed;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *seed = s;
    s
}

fn fill_quant_blocks(kind: u32, blocks: usize, seed: &mut u32) -> Vec<u8> {
    let bsz = if kind == 0 { 144 } else { 210 };
    let mut out = vec![0u8; blocks * bsz];
    for b in 0..blocks {
        let blk = &mut out[b * bsz..(b + 1) * bsz];
        for byte in blk.iter_mut() {
            *byte = (xorshift(seed) & 0xff) as u8;
        }
        // Đặt d, dmin về f16 hữu hạn dương để tránh NaN payload khác nhau giữa hai đường.
        let d_bits = llmk_cpu::f32_to_f16(((xorshift(seed) % 40) as f32 + 1.0) * 0.01);
        let dm_bits = llmk_cpu::f32_to_f16(((xorshift(seed) % 40) as f32 + 1.0) * 0.005);
        if kind == 0 {
            blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
            blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
        } else {
            blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
        }
    }
    out
}

fn fill_f16(len: usize, seed: &mut u32, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        let v = ((xorshift(seed) % 2001) as f32 / 1000.0 - 1.0) * scale;
        out.extend_from_slice(&llmk_cpu::f32_to_f16(v).to_le_bytes());
    }
    out
}

/// `dequant_fast` và `mma_deq_grp_fast` phải ra cùng từng byte với `dequant` và `mma_deq_grp`
/// cho cả Q4_K lẫn Q6_K và các số khối lẻ / đầy đủ.
#[test]
fn moe_fast_dequant_matches_old_bits() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let mut seed = 0x1357_9bdfu32;
    for kind in [0u32, 1u32] {
        for blocks in [1usize, 3, 4, 5, 17, 1024] {
            let raw = fill_quant_blocks(kind, blocks, &mut seed);
            let dst_bytes = blocks * 512;
            let d_src = dev.alloc(raw.len()).unwrap();
            let d_ref = dev.alloc(dst_bytes).unwrap();
            let d_got = dev.alloc(dst_bytes).unwrap();
            dev.upload(d_src, &raw).unwrap();
            dev.zero_dev(d_ref, dst_bytes).unwrap();
            dev.zero_dev(d_got, dst_bytes).unwrap();

            let (mut psrc, mut pdst, mut pkind) = (d_src, d_ref, kind);
            dev.enqueue(
                dev.kernels[K_DEQUANT],
                blocks as u32,
                DEQUANT_BLOCK,
                &mut [
                    std::ptr::addr_of_mut!(psrc).cast(),
                    std::ptr::addr_of_mut!(pdst).cast(),
                    std::ptr::addr_of_mut!(pkind).cast(),
                ],
            )
            .unwrap();
            dev.launch_dequant_fast(d_src, d_got, blocks as u32, kind)
                .unwrap();

            dev.stream_sync().unwrap();
            let mut ref_b = vec![0u8; dst_bytes];
            let mut got_b = vec![0u8; dst_bytes];
            dev.read_device(d_ref, &mut ref_b).unwrap();
            dev.read_device(d_got, &mut got_b).unwrap();
            assert_eq!(ref_b, got_b, "dequant kind={kind} blocks={blocks}");
            assert!(ref_b.iter().any(|&x| x != 0), "dequant rỗng");
            for p in [d_src, d_ref, d_got] {
                dev.free_ptr(p);
            }
        }
    }

    // Kiểm tra nhóm 6 ma trận trộn Q4_K / Q6_K.
    for blocks in [5usize, 256] {
        let stride = blocks * 512;
        let kinds = 0b101_010u32;
        let mut srcs = [0u64; 6];
        for (i, slot) in srcs.iter_mut().enumerate() {
            let raw = fill_quant_blocks((kinds >> i) & 1, blocks, &mut seed);
            let p = dev.alloc(raw.len()).unwrap();
            dev.upload(p, &raw).unwrap();
            *slot = p;
        }
        let d_ref = dev.alloc(6 * stride).unwrap();
        let d_got = dev.alloc(6 * stride).unwrap();
        dev.zero_dev(d_ref, 6 * stride).unwrap();
        dev.zero_dev(d_got, 6 * stride).unwrap();

        let (mut pdst, mut pstride, mut pkinds) = (d_ref, stride as u64, kinds);
        let [mut s0, mut s1, mut s2, mut s3, mut s4, mut s5] = srcs;
        dev.enqueue_2d(
            dev.kernels[K_DEQUANT_GRP],
            blocks as u32,
            6,
            DEQUANT_BLOCK,
            &mut [
                std::ptr::addr_of_mut!(pdst).cast(),
                std::ptr::addr_of_mut!(pstride).cast(),
                std::ptr::addr_of_mut!(s0).cast(),
                std::ptr::addr_of_mut!(s1).cast(),
                std::ptr::addr_of_mut!(s2).cast(),
                std::ptr::addr_of_mut!(s3).cast(),
                std::ptr::addr_of_mut!(s4).cast(),
                std::ptr::addr_of_mut!(s5).cast(),
                std::ptr::addr_of_mut!(pkinds).cast(),
            ],
        )
        .unwrap();
        dev.launch_deq_grp_fast(d_got, stride, srcs, kinds, blocks as u32, 6)
            .unwrap();

        dev.stream_sync().unwrap();
        let mut ref_b = vec![0u8; 6 * stride];
        let mut got_b = vec![0u8; 6 * stride];
        dev.read_device(d_ref, &mut ref_b).unwrap();
        dev.read_device(d_got, &mut got_b).unwrap();
        assert_eq!(ref_b, got_b, "deq_grp blocks={blocks}");
        for p in srcs.into_iter().chain([d_ref, d_got]) {
            dev.free_ptr(p);
        }
    }
}

/// `mma_gu_t32/t64`, `mma_gu_grp_t32/t64` và `mma_dn_t32/t64` phải trùng từng byte với đường cũ.
#[test]
fn moe_fast_mma_matches_old_bits() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let mut seed = 0x2468_ace1u32;
    let (hid, inter) = (2048usize, 512usize);

    // 1. mma_gu đơn lẻ.
    let max_mp = 256usize;
    let a_bytes = fill_f16(max_mp * hid, &mut seed, 0.25);
    let wg_bytes = fill_f16(inter * hid, &mut seed, 0.25);
    let wu_bytes = fill_f16(inter * hid, &mut seed, 0.25);
    let d_a = dev.alloc(a_bytes.len()).unwrap();
    let d_wg = dev.alloc(wg_bytes.len()).unwrap();
    let d_wu = dev.alloc(wu_bytes.len()).unwrap();
    let d_href = dev.alloc(max_mp * inter * 2).unwrap();
    let d_hgot = dev.alloc(max_mp * inter * 2).unwrap();
    dev.upload(d_a, &a_bytes).unwrap();
    dev.upload(d_wg, &wg_bytes).unwrap();
    dev.upload(d_wu, &wu_bytes).unwrap();

    for mp in [16usize, 32, 48, 64, 160, 256] {
        let bytes = mp * inter * 2;
        dev.zero_dev(d_href, bytes).unwrap();
        let (mut pa, mut pg, mut pu, mut ph) = (d_a, d_wg, d_wu, d_href);
        let (mut pk, mut pn) = (hid as u32, inter as u32);
        dev.enqueue_2d(
            dev.kernels[K_MMA_GU],
            (inter / 128) as u32,
            (mp / 16) as u32,
            128,
            &mut [
                std::ptr::addr_of_mut!(pa).cast(),
                std::ptr::addr_of_mut!(pg).cast(),
                std::ptr::addr_of_mut!(pu).cast(),
                std::ptr::addr_of_mut!(ph).cast(),
                std::ptr::addr_of_mut!(pk).cast(),
                std::ptr::addr_of_mut!(pn).cast(),
            ],
        )
        .unwrap();
        dev.stream_sync().unwrap();
        let mut ref_b = vec![0u8; bytes];
        dev.read_device(d_href, &mut ref_b).unwrap();
        assert!(ref_b.iter().any(|&x| x != 0), "mma_gu ref rỗng");

        for use_t64 in [false, true] {
            dev.zero_dev(d_hgot, bytes).unwrap();
            dev.launch_mma_gu_fast(d_a, d_wg, d_wu, d_hgot, mp as u32, pk, pn, use_t64)
                .unwrap();
            dev.stream_sync().unwrap();
            let mut got_b = vec![0u8; bytes];
            dev.read_device(d_hgot, &mut got_b).unwrap();
            assert_eq!(ref_b, got_b, "mma_gu mp={mp} t64={use_t64}");
        }
    }

    // 2. mma_gu_grp nhóm 1..=3 expert.
    let mut gu = [0u64; 6];
    for slot in &mut gu {
        let w = fill_f16(inter * hid, &mut seed, 0.25);
        let p = dev.alloc(w.len()).unwrap();
        dev.upload(p, &w).unwrap();
        *slot = p;
    }
    let grp_cases: [(usize, [usize; 3]); 4] = [
        (1, [48, 0, 0]),
        (2, [16, 48, 0]),
        (3, [16, 48, 80]),
        (3, [64, 96, 80]),
    ];
    for (g, m_pads) in grp_cases {
        let mut row_at = [0usize; 3];
        let mut total = 0usize;
        for j in 0..g {
            row_at[j] = total;
            total += m_pads[j];
        }
        let bytes = total * inter * 2;
        dev.zero_dev(d_href, bytes).unwrap();
        let (mut pa, mut ph) = (d_a, d_href);
        let [mut g0, mut u0, mut g1, mut u1, mut g2, mut u2] = [
            gu[0],
            gu[1],
            gu[2 * 1.min(g - 1)],
            gu[2 * 1.min(g - 1) + 1],
            gu[2 * 2.min(g - 1)],
            gu[2 * 2.min(g - 1) + 1],
        ];
        let (mut pk, mut pn) = (hid as u32, inter as u32);
        let mut t1 = if g > 1 {
            (row_at[1] / 16) as u32
        } else {
            u32::MAX
        };
        let mut t2 = if g > 2 {
            (row_at[2] / 16) as u32
        } else {
            u32::MAX
        };
        dev.enqueue_2d(
            dev.kernels[K_MMA_GU_GRP],
            (inter / 128) as u32,
            (total / 16) as u32,
            128,
            &mut [
                std::ptr::addr_of_mut!(pa).cast(),
                std::ptr::addr_of_mut!(g0).cast(),
                std::ptr::addr_of_mut!(u0).cast(),
                std::ptr::addr_of_mut!(g1).cast(),
                std::ptr::addr_of_mut!(u1).cast(),
                std::ptr::addr_of_mut!(g2).cast(),
                std::ptr::addr_of_mut!(u2).cast(),
                std::ptr::addr_of_mut!(ph).cast(),
                std::ptr::addr_of_mut!(pk).cast(),
                std::ptr::addr_of_mut!(pn).cast(),
                std::ptr::addr_of_mut!(t1).cast(),
                std::ptr::addr_of_mut!(t2).cast(),
            ],
        )
        .unwrap();
        dev.stream_sync().unwrap();
        let mut ref_b = vec![0u8; bytes];
        dev.read_device(d_href, &mut ref_b).unwrap();

        let gu_call = [g0, u0, g1, u1, g2, u2];
        for use_t64 in [false, true] {
            dev.zero_dev(d_hgot, bytes).unwrap();
            dev.launch_mma_gu_grp_fast(d_a, gu_call, d_hgot, pk, pn, row_at, m_pads, g, use_t64)
                .unwrap();
            dev.stream_sync().unwrap();
            let mut got_b = vec![0u8; bytes];
            dev.read_device(d_hgot, &mut got_b).unwrap();
            assert_eq!(ref_b, got_b, "mma_gu_grp g={g} m={m_pads:?} t64={use_t64}");
        }
    }

    // 3. mma_dn với đầu ra khởi tạo khác 0 và mảng chỉ số hoán vị.
    let n_tok = 300usize;
    let wd_bytes = fill_f16(hid * inter, &mut seed, 0.25);
    let d_wd = dev.alloc(wd_bytes.len()).unwrap();
    dev.upload(d_wd, &wd_bytes).unwrap();
    let mut init_out = vec![0f32; n_tok * hid];
    for v in &mut init_out {
        *v = ((xorshift(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * 0.5;
    }
    let idx_host: Vec<u32> = (0..max_mp as u32)
        .map(|i| (i * 7 + 3) % n_tok as u32)
        .collect();
    let wt_host: Vec<f32> = (0..max_mp)
        .map(|_| ((xorshift(&mut seed) % 1000) as f32 + 1.0) * 0.001)
        .collect();
    let d_idx = dev.alloc(idx_host.len() * 4).unwrap();
    let d_wt = dev.alloc(wt_host.len() * 4).unwrap();
    let d_oref = dev.alloc(init_out.len() * 4).unwrap();
    let d_ogot = dev.alloc(init_out.len() * 4).unwrap();
    let idx_bytes: Vec<u8> = idx_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    dev.upload(d_idx, &idx_bytes).unwrap();
    dev.upload(d_wt, f32_bytes(&wt_host)).unwrap();

    for m in [1usize, 15, 16, 17, 32, 33, 47, 64, 65, 179, 256] {
        let mp = m.next_multiple_of(16);
        dev.upload(d_oref, f32_bytes(&init_out)).unwrap();
        let (mut ph, mut pd, mut pidx, mut pwt, mut pout) = (d_href, d_wd, d_idx, d_wt, d_oref);
        let (mut pk, mut pn, mut pm) = (inter as u32, hid as u32, m as u32);
        dev.enqueue_2d(
            dev.kernels[K_MMA_DN],
            (hid / 256) as u32,
            (mp / 16) as u32,
            128,
            &mut [
                std::ptr::addr_of_mut!(ph).cast(),
                std::ptr::addr_of_mut!(pd).cast(),
                std::ptr::addr_of_mut!(pidx).cast(),
                std::ptr::addr_of_mut!(pwt).cast(),
                std::ptr::addr_of_mut!(pout).cast(),
                std::ptr::addr_of_mut!(pk).cast(),
                std::ptr::addr_of_mut!(pn).cast(),
                std::ptr::addr_of_mut!(pm).cast(),
            ],
        )
        .unwrap();
        let mut ref_o = vec![0f32; init_out.len()];
        dev.finish_into(d_oref, &mut ref_o).unwrap();
        let ref_bits: Vec<u32> = ref_o.iter().map(|x| x.to_bits()).collect();

        for use_t64 in [false, true] {
            dev.upload(d_ogot, f32_bytes(&init_out)).unwrap();
            dev.launch_mma_dn_fast(d_href, d_wd, d_idx, d_wt, d_ogot, pk, pn, pm, use_t64)
                .unwrap();
            let mut got_o = vec![0f32; init_out.len()];
            dev.finish_into(d_ogot, &mut got_o).unwrap();
            let got_bits: Vec<u32> = got_o.iter().map(|x| x.to_bits()).collect();
            assert_eq!(ref_bits, got_bits, "mma_dn m={m} t64={use_t64}");
        }
    }

    for p in [
        d_a, d_wg, d_wu, d_href, d_hgot, d_wd, d_idx, d_wt, d_oref, d_ogot,
    ]
    .into_iter()
    .chain(gu)
    {
        dev.free_ptr(p);
    }
}

/// Đo tốc độ họ kernel MoE K12d (`dequant`, `mma_deq_grp`, `mma_gu`, `mma_gu_grp`, `mma_dn`).
/// `cargo test --release -p llmk-decoder --lib moe_fast_bench -- --ignored --nocapture`
#[test]
#[ignore = "đo tốc độ họ kernel MoE K12d trên GPU thật"]
fn moe_fast_bench() {
    let mut dev = Device::open().unwrap();
    let (hid, inter) = (2048usize, 512usize);
    let blocks = (hid * inter / 256) as u32;
    let stride = hid * inter * 2;
    let d_q4 = dev.alloc_zero(blocks as usize * 144).unwrap();
    let d_q6 = dev.alloc_zero(blocks as usize * 210).unwrap();
    let d_w = dev.alloc_zero(6 * stride).unwrap();
    let d_a = dev.alloc_zero(640 * hid * 2).unwrap();
    let d_h = dev.alloc_zero(640 * inter * 2).unwrap();
    let d_out = dev.alloc_zero(512 * hid * 4).unwrap();
    let idx_host: Vec<u32> = (0..256u32).collect();
    let idx_bytes: Vec<u8> = idx_host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d_idx = dev.alloc(idx_bytes.len()).unwrap();
    let d_wt = dev.alloc_zero(256 * 4).unwrap();
    dev.upload(d_idx, &idx_bytes).unwrap();

    let time_us = |dev: &Device, iters: usize, mut f: Box<dyn FnMut(&Device)>| -> f64 {
        for _ in 0..10 {
            f(dev);
        }
        dev.stream_sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            f(dev);
        }
        dev.stream_sync().unwrap();
        t.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    // 1. deq_grp (6x Q4_K, 3x Q6_K)
    for (label, src, kinds, cnt) in [
        ("deq_grp 6xQ4", d_q4, 0u32, 6usize),
        ("deq_grp 3xQ6", d_q6, 7u32, 3),
    ] {
        let srcs = [src; 6];
        let old = time_us(
            &dev,
            60,
            Box::new(move |d| {
                let (mut pd, mut ps, mut pk) = (d_w, stride as u64, kinds);
                let [mut s0, mut s1, mut s2, mut s3, mut s4, mut s5] = srcs;
                d.enqueue_2d(
                    d.kernels[K_DEQUANT_GRP],
                    blocks,
                    cnt as u32,
                    DEQUANT_BLOCK,
                    &mut [
                        std::ptr::addr_of_mut!(pd).cast(),
                        std::ptr::addr_of_mut!(ps).cast(),
                        std::ptr::addr_of_mut!(s0).cast(),
                        std::ptr::addr_of_mut!(s1).cast(),
                        std::ptr::addr_of_mut!(s2).cast(),
                        std::ptr::addr_of_mut!(s3).cast(),
                        std::ptr::addr_of_mut!(s4).cast(),
                        std::ptr::addr_of_mut!(s5).cast(),
                        std::ptr::addr_of_mut!(pk).cast(),
                    ],
                )
                .unwrap();
            }),
        );
        let fast = time_us(
            &dev,
            60,
            Box::new(move |d| {
                d.launch_deq_grp_fast(d_w, stride, srcs, kinds, blocks, cnt)
                    .unwrap();
            }),
        );
        eprintln!(
            "{label:<16} old={old:6.1} us  fast={fast:6.1} us  ({:.2}x)",
            old / fast
        );
    }

    // 2. mma_gu (shared M=256 + routed M=192, 64, 32, 16)
    let (wg, wu) = (d_w, d_w + stride as u64);
    for mp in [256u32, 192, 64, 32, 16] {
        let old = time_us(
            &dev,
            80,
            Box::new(move |d| {
                let (mut pa, mut pg, mut pu, mut ph, mut pk, mut pn) =
                    (d_a, wg, wu, d_h, hid as u32, inter as u32);
                d.enqueue_2d(
                    d.kernels[K_MMA_GU],
                    4,
                    mp / 16,
                    128,
                    &mut [
                        std::ptr::addr_of_mut!(pa).cast(),
                        std::ptr::addr_of_mut!(pg).cast(),
                        std::ptr::addr_of_mut!(pu).cast(),
                        std::ptr::addr_of_mut!(ph).cast(),
                        std::ptr::addr_of_mut!(pk).cast(),
                        std::ptr::addr_of_mut!(pn).cast(),
                    ],
                )
                .unwrap();
            }),
        );
        let t32 = time_us(
            &dev,
            80,
            Box::new(move |d| {
                d.launch_mma_gu_fast(d_a, wg, wu, d_h, mp, hid as u32, inter as u32, false)
                    .unwrap();
            }),
        );
        let t64 = time_us(
            &dev,
            80,
            Box::new(move |d| {
                d.launch_mma_gu_fast(d_a, wg, wu, d_h, mp, hid as u32, inter as u32, true)
                    .unwrap();
            }),
        );
        eprintln!(
            "mma_gu m={mp:<3}     old={old:6.1} us  t32={t32:6.1} ({:.2}x)  t64={t64:6.1} ({:.2}x)",
            old / t32,
            old / t64
        );
    }

    // 3. mma_gu_grp (3 experts)
    let gu = [
        d_w,
        d_w + stride as u64,
        d_w + 2 * stride as u64,
        d_w + 3 * stride as u64,
        d_w + 4 * stride as u64,
        d_w + 5 * stride as u64,
    ];
    for mp in [192usize, 128, 64, 32, 16] {
        let row_at = [0, mp, 2 * mp];
        let m_pads = [mp, mp, mp];
        let old = time_us(
            &dev,
            60,
            Box::new(move |d| {
                let (mut pa, mut ph, mut pk, mut pn) = (d_a, d_h, hid as u32, inter as u32);
                let [mut g0, mut u0, mut g1, mut u1, mut g2, mut u2] = gu;
                let (mut t1, mut t2) = ((mp / 16) as u32, (2 * mp / 16) as u32);
                d.enqueue_2d(
                    d.kernels[K_MMA_GU_GRP],
                    4,
                    (3 * mp / 16) as u32,
                    128,
                    &mut [
                        std::ptr::addr_of_mut!(pa).cast(),
                        std::ptr::addr_of_mut!(g0).cast(),
                        std::ptr::addr_of_mut!(u0).cast(),
                        std::ptr::addr_of_mut!(g1).cast(),
                        std::ptr::addr_of_mut!(u1).cast(),
                        std::ptr::addr_of_mut!(g2).cast(),
                        std::ptr::addr_of_mut!(u2).cast(),
                        std::ptr::addr_of_mut!(ph).cast(),
                        std::ptr::addr_of_mut!(pk).cast(),
                        std::ptr::addr_of_mut!(pn).cast(),
                        std::ptr::addr_of_mut!(t1).cast(),
                        std::ptr::addr_of_mut!(t2).cast(),
                    ],
                )
                .unwrap();
            }),
        );
        let t32 = time_us(
            &dev,
            60,
            Box::new(move |d| {
                d.launch_mma_gu_grp_fast(
                    d_a,
                    gu,
                    d_h,
                    hid as u32,
                    inter as u32,
                    row_at,
                    m_pads,
                    3,
                    false,
                )
                .unwrap();
            }),
        );
        let t64 = time_us(
            &dev,
            60,
            Box::new(move |d| {
                d.launch_mma_gu_grp_fast(
                    d_a,
                    gu,
                    d_h,
                    hid as u32,
                    inter as u32,
                    row_at,
                    m_pads,
                    3,
                    true,
                )
                .unwrap();
            }),
        );
        eprintln!(
            "gu_grp 3x{mp:<3}     old={old:6.1} us  t32={t32:6.1} ({:.2}x)  t64={t64:6.1} ({:.2}x)",
            old / t32,
            old / t64
        );
    }

    // 4. mma_dn
    for m in [256u32, 192, 128, 64, 32, 16] {
        let mp = m.next_multiple_of(16);
        let old = time_us(
            &dev,
            80,
            Box::new(move |d| {
                let (mut ph, mut pd, mut pi, mut pw, mut po) = (d_h, d_w, d_idx, d_wt, d_out);
                let (mut pk, mut pn, mut pm) = (inter as u32, hid as u32, m);
                d.enqueue_2d(
                    d.kernels[K_MMA_DN],
                    8,
                    mp / 16,
                    128,
                    &mut [
                        std::ptr::addr_of_mut!(ph).cast(),
                        std::ptr::addr_of_mut!(pd).cast(),
                        std::ptr::addr_of_mut!(pi).cast(),
                        std::ptr::addr_of_mut!(pw).cast(),
                        std::ptr::addr_of_mut!(po).cast(),
                        std::ptr::addr_of_mut!(pk).cast(),
                        std::ptr::addr_of_mut!(pn).cast(),
                        std::ptr::addr_of_mut!(pm).cast(),
                    ],
                )
                .unwrap();
            }),
        );
        let t32 = time_us(
            &dev,
            80,
            Box::new(move |d| {
                d.launch_mma_dn_fast(
                    d_h,
                    d_w,
                    d_idx,
                    d_wt,
                    d_out,
                    inter as u32,
                    hid as u32,
                    m,
                    false,
                )
                .unwrap();
            }),
        );
        let t64 = time_us(
            &dev,
            80,
            Box::new(move |d| {
                d.launch_mma_dn_fast(
                    d_h,
                    d_w,
                    d_idx,
                    d_wt,
                    d_out,
                    inter as u32,
                    hid as u32,
                    m,
                    true,
                )
                .unwrap();
            }),
        );
        eprintln!(
            "mma_dn m={m:<3}     old={old:6.1} us  t32={t32:6.1} ({:.2}x)  t64={t64:6.1} ({:.2}x)",
            old / t32,
            old / t64
        );
    }

    for p in [d_q4, d_q6, d_w, d_a, d_h, d_out, d_idx, d_wt] {
        dev.free_ptr(p);
    }
}
