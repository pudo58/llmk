use super::packed_base;

#[test]
fn packed_base_needs_back_to_back_slots() {
    let bytes = 4 * 8;
    let slots: Vec<u64> = (0..5).map(|t| 4096 + t * bytes as u64).collect();
    assert_eq!(packed_base(&slots, bytes, 8), Some(4096));
    // Slot dư chỗ (stride lớn hơn residual) hoặc residual không khớp `width`.
    assert_eq!(packed_base(&slots, bytes, 7), None);
    let wide: Vec<u64> = (0..5).map(|t| 4096 + t * 256).collect();
    assert_eq!(packed_base(&wide, bytes, 8), None);
    // Một slot lệch chỗ.
    let mut moved = slots.clone();
    moved[3] += 256;
    assert_eq!(packed_base(&moved, bytes, 8), None);
    assert_eq!(packed_base(&[], bytes, 8), None);
    assert_eq!(packed_base(&slots[..1], bytes, 8), Some(4096));
}

/// So cả trạng thái thật của model, với nơi tính expert cố định giữa hai lần chạy.
#[cfg(any(windows, target_os = "linux"))]
#[test]
#[ignore = "CUDA, LLMK_GGUF Qwen4, LLMK_GPU_INSERT=0, LLMK_PREFILL_GPU=0"]
fn verified_prefix_state_bits() {
    use super::*;
    assert_eq!(llmk_env::GPU_INSERT.parse::<usize>(), Some(0));
    assert!(!llmk_env::PREFILL_GPU.on());
    let model = std::path::PathBuf::from(llmk_env::GGUF.os().unwrap());
    let mut session = Session::open(&model, 8 << 30, 1 << 30).unwrap();
    let exp = ExpModel::load(&session, true).unwrap();
    let mut gpu = crate::gpu::Owner::reserve().unwrap();
    gpu.attach(&session).unwrap();
    let ids = [19, 20, 31, 17, 23, 33, 55, 31, 18, 14, 11];
    let embeds: Vec<Vec<_>> = ids
        .iter()
        .map(|&id| {
            (0..exp.cfg.hidden)
                .map(|i| (((i + id as usize) * 7 % 31) as f32 - 15.) / 256.)
                .collect()
        })
        .collect();
    let mut run = |n: usize, keep: usize| {
        gpu.reset(false).unwrap();
        gpu.install(|| {
            let mut seq = exp.sequence();
            assert!(
                exp.prefill_chunk(&mut seq, &mut session, &embeds[..7], &ids[..7], false)
                    .unwrap()
            );
            if n == 1 {
                exp.step_embed(&mut seq, &mut session, &embeds[7], ids[7])
                    .unwrap();
                // Bước đơn giữ residual cuối trên card.
                crate::gpu::res_read(&mut seq.state.residual).unwrap();
            } else {
                let (mark, _) = exp
                    .verify_chunk(&mut seq, &mut session, &embeds[7..7 + n], &ids[7..7 + n])
                    .unwrap()
                    .unwrap();
                assert!(mark.prefix);
                assert!(exp.finish_verify(&mut seq, &session, mark, keep).unwrap());
            }
            let st = seq.state;
            assert_eq!(st.tokens, ids[..7 + keep]);
            let mut bits = crate::gpu::sequence_bits(exp.cfg.n_kv * exp.cfg.head_dim);
            assert_eq!(bits.len(), 2 + 2 * st.k_cache.len());
            for row in bits.iter().skip(2) {
                assert_eq!(row.len(), (7 + keep) * exp.cfg.n_kv * exp.cfg.head_dim);
            }
            for group in [
                st.k_cache,
                st.v_cache,
                st.idx_k,
                st.idx_blk,
                st.idx_lanes,
                st.k_lanes,
                st.ple_hist,
                vec![st.residual],
            ] {
                bits.extend(
                    group
                        .into_iter()
                        .map(|v| v.into_iter().map(f32::to_bits).collect()),
                );
            }
            bits
        })
    };
    for a in [1, 2, 3] {
        let got = run(4, a);
        let want = run(a, a);
        assert_eq!(got.len(), want.len());
        for (i, (x, y)) in got.iter().zip(want).enumerate() {
            assert_eq!(x.len(), y.len());
            let max = x
                .iter()
                .zip(&y)
                .map(|(&p, &q)| (f32::from_bits(p) - f32::from_bits(q)).abs())
                .fold(0., f32::max);
            assert!(x == &y, "a={a} vùng {i}, lệch tối đa {max}");
        }
    }
}
