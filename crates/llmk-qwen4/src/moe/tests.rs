use super::*;

fn f32_row(slice: &[f32]) -> Vec<u8> {
    slice.iter().flat_map(|f| f.to_le_bytes()).collect()
}

#[test]
fn softmax_sums_to_one() {
    let mut v = [1.0f32, 2.0, 3.0];
    softmax(&mut v);
    let s: f32 = v.iter().sum();
    assert!((s - 1.0).abs() < 1e-6);
    assert!(v[2] > v[1] && v[1] > v[0]);
}

#[test]
fn top_k_zero_returns_empty() {
    let logits = [1.0f32, 2.0];
    let mut out = [7u32; 2];
    top_k_indices(&logits, 0, &mut out).unwrap();
    assert_eq!(out, [u32::MAX; 2]);
    top_k_indices(&[], 0, &mut []).unwrap();
}

#[test]
fn top_k_rejects_overflow() {
    let logits = [0.0; 4];
    let mut out = [0u32; 2];
    assert!(top_k_indices(&logits, 9, &mut out).is_err());
    assert!(top_k_indices(&logits, 2, &mut [0u32; 1]).is_err());
}

#[test]
fn moe_returns_sorted_expert_ids() {
    const H: usize = 2;
    const I: usize = 2;
    let router = f32_row(&[0.0, 1.0, 10.0, 0.0]);
    let zgate = f32_row(&[0.0; H * I]);
    let zup = f32_row(&[0.0; H * I]);
    let zdown = f32_row(&[0.0; I * H]);
    let zero = ExpertWeights {
        gate: &zgate,
        up: &zup,
        down: &zdown,
        intermediate: I,
        hidden: H,
    };
    let routed = [zero, zero];
    let shared = zero;
    let x = [1.0, 0.0];
    let mut out = [0.0; H];
    let mut logits = [0.0; 2];
    let mut scratch = [0.0; H];
    let picked = moe_layer_f32(
        &router,
        &routed,
        shared,
        2,
        2,
        H,
        &x,
        &mut out,
        &mut logits,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(picked, vec![0, 1]);
}

#[test]
fn top_k_tie_breaks_by_index() {
    let logits = [1.0, 1.0, 0.5];
    let mut idx = [0u32; 2];
    top_k_indices(&logits, 2, &mut idx).unwrap();
    assert_eq!(idx[0], 0);
    assert_eq!(idx[1], 1);
}

/// Bản sort cũ, chỉ dùng làm oracle cho logit hữu hạn.
fn top_k_sort_oracle(logits: &[f32], top_k: usize) -> Vec<u32> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(b))
    });
    order.into_iter().take(top_k).map(|i| i as u32).collect()
}

#[test]
fn top_k_puts_nan_after_finite() {
    let logits = [f32::NAN, 0.0, f32::NAN, 1.5];
    let mut idx = [u32::MAX; 3];
    top_k_indices(&logits, 3, &mut idx).unwrap();
    assert_eq!(&idx[..3], &[3, 1, 0]);
    let only_nan = [f32::NAN, f32::NAN];
    let mut one = [u32::MAX; 1];
    top_k_indices(&only_nan, 1, &mut one).unwrap();
    assert_eq!(one[0], 0);
}

#[test]
fn top_k_matches_sort_oracle_on_finite_logits() {
    let mut state = 0x1234_5678_u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state % 1000) as f32 - 500.0
    };
    for n in [1usize, 8, 64, 256] {
        let logits: Vec<f32> = (0..n).map(|_| next()).collect();
        for k in 1..=n.min(TOPK_MAX) {
            let mut got = [u32::MAX; TOPK_MAX];
            top_k_indices(&logits, k, &mut got).unwrap();
            let want = top_k_sort_oracle(&logits, k);
            assert_eq!(&got[..k], want.as_slice(), "n={n} k={k}");
        }
    }
}

#[test]
fn tiny_moe_matches_manual_two_expert_paths() {
    const HIDDEN: usize = 2;
    const INTER: usize = 2;
    let router = f32_row(&[1.0, 0.0]);
    let shared_gate = f32_row(&[0.0; HIDDEN * INTER]);
    let shared_up = f32_row(&[0.0; HIDDEN * INTER]);
    let shared_down = f32_row(&[0.0; INTER * HIDDEN]);
    let gate0 = f32_row(&[8.0, 0.0, 0.0, 0.0]);
    let up0 = f32_row(&[1.0, 0.0, 1.0, 0.0]);
    let down0 = f32_row(&[1.0, 0.0, 0.0, 1.0]);
    let experts = [ExpertWeights {
        gate: &gate0,
        up: &up0,
        down: &down0,
        intermediate: INTER,
        hidden: HIDDEN,
    }];
    let shared = ExpertWeights {
        gate: &shared_gate,
        up: &shared_up,
        down: &shared_down,
        intermediate: INTER,
        hidden: HIDDEN,
    };
    let x = [1.0, 0.0];
    let mut out = [0.0; 2];
    let mut logits = [0.0; 1];
    let mut scratch = [0.0; 2];
    let picked = moe_layer_f32(
        &router,
        &experts,
        shared,
        1,
        1,
        HIDDEN,
        &x,
        &mut out,
        &mut logits,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(picked, vec![0]);
    assert!(out[0] > 0.5);
    assert!(out[1].abs() < 1e-5);
}

#[test]
fn parallel_experts_match_one_thread() {
    use llmk_cpu::WorkerPool;
    const H: usize = 2;
    const I: usize = 2;
    let router = f32_row(&[2.0, 0.0, 1.0, 0.0]);
    let zero = f32_row(&[0.0; H * I]);
    let shared = ExpertWeights {
        gate: &zero,
        up: &zero,
        down: &zero,
        intermediate: I,
        hidden: H,
    };
    let gate0 = f32_row(&[4.0, 0.0, 0.0, 0.0]);
    let up0 = f32_row(&[1.0, 0.0, 0.0, 0.0]);
    let down0 = f32_row(&[1.0, 0.0, 0.0, 1.0]);
    let gate1 = f32_row(&[0.0, 3.0, 0.0, 0.0]);
    let up1 = f32_row(&[0.0, 1.0, 0.0, 0.0]);
    let down1 = f32_row(&[0.5, 0.0, 1.0, 0.0]);
    let experts = [
        ExpertWeights {
            gate: &gate0,
            up: &up0,
            down: &down0,
            intermediate: I,
            hidden: H,
        },
        ExpertWeights {
            gate: &gate1,
            up: &up1,
            down: &down1,
            intermediate: I,
            hidden: H,
        },
    ];
    let x = [1.0, 1.0];
    let run = |out: &mut [f32]| {
        let mut logits = [0.0; 2];
        let mut scratch = [0.0; 2];
        moe_layer_f32(
            &router,
            &experts,
            shared,
            2,
            2,
            H,
            &x,
            out,
            &mut logits,
            &mut scratch,
        )
        .unwrap()
    };
    let mut serial = [0.0; 2];
    let picked_serial = run(&mut serial);
    let pool = WorkerPool::new(2);
    let mut parallel = [0.0; 2];
    let picked_parallel = pool.install(|| run(&mut parallel));
    assert_eq!(picked_serial, picked_parallel);
    assert_eq!(serial, parallel);
    assert_ne!(serial, [0.0, 0.0]);
}

fn f32_mat(rows: usize, cols: usize, fill: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rows * cols * 4);
    for r in 0..rows {
        for c in 0..cols {
            bytes.extend_from_slice(&fill(r, c).to_le_bytes());
        }
    }
    bytes
}

#[test]
fn moe_session_matches_preload_bit_exact_with_two_cache_slots() {
    use llmk_core::{GgmlType, OutValue, Session, TensorOut, write_gguf};
    use llmk_cpu::GemvDType;

    const H: usize = 2;
    const I: usize = 2;
    const E: usize = 4;
    const TOP: usize = 2;
    let slice = H * I * 4;

    let router = f32_mat(E, H, |e, c| match c {
        0 => match e {
            0 => 0.0,
            1 => 3.0,
            2 => 2.0,
            3 => 1.0,
            _ => 0.0,
        },
        1 => match e {
            0 => 0.0,
            1 => 0.5,
            2 => 3.0,
            3 => 2.0,
            _ => 0.0,
        },
        _ => 0.0,
    });
    let z = f32_mat(I, H, |_, _| 0.0);
    let shared_gate = z.clone();
    let shared_up = z.clone();
    let shared_down = z.clone();

    let mut gate_blocks = Vec::new();
    let mut up_blocks = Vec::new();
    let mut down_blocks = Vec::new();
    for e in 0..E {
        let strength = 4.0 + e as f32;
        gate_blocks.extend(f32_mat(
            I,
            H,
            |r, c| {
                if r == 0 && c == 0 { strength } else { 0.0 }
            },
        ));
        up_blocks.extend(f32_mat(
            I,
            H,
            |r, c| if r == 0 && c == 0 { 1.0 } else { 0.0 },
        ));
        down_blocks.extend(f32_mat(
            H,
            I,
            |r, c| if r == 0 && c == 0 { 1.0 } else { 0.0 },
        ));
    }

    let meta = vec![
        ("llama.block_count".into(), OutValue::U32(1)),
        ("llama.expert_count".into(), OutValue::U32(E as u32)),
        ("llama.expert_used_count".into(), OutValue::U32(TOP as u32)),
    ];
    let tensors = vec![
        TensorOut {
            name: "blk.0.ffn_gate_inp.weight".into(),
            dims: vec![E as u64, H as u64],
            ty: GgmlType::F32,
            data: router.clone(),
        },
        TensorOut {
            name: "blk.0.ffn_gate_shexp.weight".into(),
            dims: vec![I as u64, H as u64],
            ty: GgmlType::F32,
            data: shared_gate,
        },
        TensorOut {
            name: "blk.0.ffn_up_shexp.weight".into(),
            dims: vec![I as u64, H as u64],
            ty: GgmlType::F32,
            data: shared_up,
        },
        TensorOut {
            name: "blk.0.ffn_down_shexp.weight".into(),
            dims: vec![H as u64, I as u64],
            ty: GgmlType::F32,
            data: shared_down,
        },
        TensorOut {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![(E * I * H) as u64],
            ty: GgmlType::F32,
            data: gate_blocks.clone(),
        },
        TensorOut {
            name: "blk.0.ffn_up_exps.weight".into(),
            dims: vec![(E * I * H) as u64],
            ty: GgmlType::F32,
            data: up_blocks.clone(),
        },
        TensorOut {
            name: "blk.0.ffn_down_exps.weight".into(),
            dims: vec![(E * H * I) as u64],
            ty: GgmlType::F32,
            data: down_blocks.clone(),
        },
    ];
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-moe-ab-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();

    let pinned = router.len() as u64 + 3 * slice as u64;
    let per_expert = (3 * slice) as u64;
    let ram_two_slots = pinned + per_expert * 2 + 8;

    let geom = MoeGeom {
        hidden: H,
        intermediate: I,
        num_experts: E,
        top_k: TOP,
    };
    let names = MoeResidentNames {
        router: "blk.0.ffn_gate_inp.weight",
        shared_gate: "blk.0.ffn_gate_shexp.weight",
        shared_up: "blk.0.ffn_up_shexp.weight",
        shared_down: "blk.0.ffn_down_shexp.weight",
    };
    let x = [1.0, 0.0];
    let mut logits = [0.0; E];
    let mut scratch = [0.0; H];

    let mut routed = Vec::new();
    for e in 0..E {
        let base = e * slice;
        routed.push(ExpertWeights {
            gate: &gate_blocks[base..base + slice],
            up: &up_blocks[base..base + slice],
            down: &down_blocks[base..base + slice],
            intermediate: I,
            hidden: H,
        });
    }
    let zeros = f32_mat(I, H, |_, _| 0.0);
    let down_zeros = f32_mat(H, I, |_, _| 0.0);
    let shared = ExpertWeights {
        gate: &zeros,
        up: &zeros,
        down: &down_zeros,
        intermediate: I,
        hidden: H,
    };
    let mut preload = [0.0; H];
    let picked_a = moe_layer(
        GemvDType::F32,
        &router,
        &routed,
        shared,
        E,
        TOP,
        H,
        &x,
        &mut preload,
        &mut logits,
        &mut scratch,
    )
    .unwrap();

    let mut session = Session::open(&path, ram_two_slots, 0).expect("plan phải chạy với 2 slot");
    assert_eq!(session.plan().file.decision.slots, 2);
    let mut via_cache = [0.0; H];
    let picked_b = moe_layer_session(
        &mut session,
        0,
        GemvDType::F32,
        geom,
        names,
        &x,
        &mut via_cache,
        &mut logits,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(picked_a, picked_b);
    assert_eq!(
        preload.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        via_cache.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    assert_eq!(session.expert_cache().read_count(), TOP as u64);
    let mut logits2 = [0.0; E];
    let mut scratch2 = [0.0; H];
    let mut out2 = [0.0; H];
    let x_alt = [0.0, 1.0];
    let reads_before_alt = session.expert_cache().read_count();
    let _picked_alt = moe_layer_session(
        &mut session,
        0,
        GemvDType::F32,
        geom,
        names,
        &x_alt,
        &mut out2,
        &mut logits2,
        &mut scratch2,
    )
    .unwrap();
    assert!(session.expert_cache().read_count() > reads_before_alt);

    let _ = std::fs::remove_file(&path);
}
