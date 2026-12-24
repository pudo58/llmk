use super::*;
use llmk_core::{OutValue, TensorOut, open, write_gguf};

#[test]
fn names_the_missing_key() {
    let meta = vec![(
        "general.architecture".into(),
        OutValue::Str("qwen4exp".into()),
    )];
    let tensors = vec![TensorOut {
        name: "token_embd.weight".into(),
        dims: vec![4, 8],
        ty: GgmlType::F32,
        data: vec![0; 128],
    }];
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-qwen4exp-meta-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let index = open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let err = ExpConfig::load(&index).unwrap_err();
    assert!(err.contains("qwen4exp.block_count"), "{err}");
    assert_eq!(runtime_state_bytes(&index, 16, true), 0);
}

#[test]
#[ignore = "cần LLMK_QWEN4_GGUF, chỉ đọc header"]
fn real_header_matches_qwen4exp() {
    let path = llmk_env::QWEN4_GGUF.raw().expect("LLMK_QWEN4_GGUF");
    let index = open(std::path::Path::new(&path)).unwrap();
    let cfg = ExpConfig::load(&index).unwrap();
    assert_eq!(cfg.hidden, 2048);
    assert_eq!(cfg.vocab, 248_320);
    assert_eq!(cfg.n_layers, 40);
    assert_eq!(cfg.hc, 4);
    assert_eq!(cfg.rank, 256);
    assert_eq!(cfg.experts, 256);
    assert_eq!(cfg.top_k, 8);
    assert_eq!(cfg.ffn, 512);
    assert_eq!(cfg.n_q, 16);
    assert_eq!(cfg.n_kv, 2);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.rope_dim, 64);
    assert_eq!(cfg.rope_sections, [11, 11, 10, 0]);
    assert_eq!(cfg.ssm_d, 128);
    assert_eq!(cfg.n_qk, 16);
    assert_eq!(cfg.n_v, 32);
    assert_eq!(cfg.indexer_heads, 4);
    assert_eq!(cfg.indexer_dim, 128);
    assert_eq!(cfg.indexer_topk, 2048);
    assert_eq!(cfg.ple_layers, vec![1]);
    assert_eq!(cfg.ple.eos, 248_044);
    assert_eq!(cfg.ple.heads, 16);
    assert_eq!(cfg.ple.head_dim, 128);
    let linear = cfg.recurrent.iter().filter(|flag| **flag).count();
    assert_eq!(linear, 30);
    let attn: Vec<usize> = cfg
        .recurrent
        .iter()
        .enumerate()
        .filter(|(_, flag)| !**flag)
        .map(|(layer, _)| layer)
        .collect();
    assert_eq!(attn, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
    assert!(cfg.state_bytes(4096, false) > 60 * 1024 * 1024);
}

/// Header `qwen35moe` thu nhỏ: 2 lớp (DeltaNet rồi attention), tensor f32 toàn 0.
fn toy_qwen35(drop: Option<&str>) -> llmk_core::GgufIndex {
    let (h, e, f, nq, hd, d, nqk, nv, k) = (8u64, 2u64, 4u64, 2u64, 4u64, 4u64, 1u64, 2u64, 2u64);
    let key = |rest: &str| format!("qwen35moe.{rest}");
    let meta = vec![
        (
            "general.architecture".into(),
            OutValue::Str("qwen35moe".into()),
        ),
        (key("block_count"), OutValue::U32(2)),
        (key("embedding_length"), OutValue::U32(h as u32)),
        (key("attention.layer_norm_rms_epsilon"), OutValue::F32(1e-6)),
        (key("attention.head_count"), OutValue::U32(nq as u32)),
        (key("attention.head_count_kv"), OutValue::U32(1)),
        (key("attention.key_length"), OutValue::U32(hd as u32)),
        (key("attention.value_length"), OutValue::U32(hd as u32)),
        (key("rope.dimension_count"), OutValue::U32(2)),
        (key("rope.freq_base"), OutValue::F32(1e7)),
        (
            key("rope.dimension_sections"),
            OutValue::I32Array(vec![1, 0, 0, 0]),
        ),
        (key("ssm.conv_kernel"), OutValue::U32(k as u32)),
        (key("ssm.state_size"), OutValue::U32(d as u32)),
        (key("ssm.group_count"), OutValue::U32(nqk as u32)),
        (key("ssm.time_step_rank"), OutValue::U32(nv as u32)),
        (key("ssm.inner_size"), OutValue::U32((nv * d) as u32)),
        (key("expert_count"), OutValue::U32(e as u32)),
        (key("expert_used_count"), OutValue::U32(1)),
        (key("expert_feed_forward_length"), OutValue::U32(f as u32)),
        (key("full_attention_interval"), OutValue::U32(2)),
    ];
    let qkv = nqk * d * 2 + nv * d;
    let z = nv * d;
    let mut shapes: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![h, 16]),
        ("output_norm.weight".into(), vec![h]),
    ];
    for layer in 0..2 {
        let p = |rest: &str| format!("blk.{layer}.{rest}");
        shapes.extend([
            (p("attn_norm.weight"), vec![h]),
            (p("post_attention_norm.weight"), vec![h]),
            (p("ffn_gate_inp.weight"), vec![h, e]),
            (p("ffn_gate_inp_shexp.weight"), vec![h]),
            (p("ffn_gate_shexp.weight"), vec![h, f]),
            (p("ffn_up_shexp.weight"), vec![h, f]),
            (p("ffn_down_shexp.weight"), vec![f, h]),
            (p("ffn_gate_exps.weight"), vec![h, f, e]),
            (p("ffn_up_exps.weight"), vec![h, f, e]),
            (p("ffn_down_exps.weight"), vec![f, h, e]),
        ]);
        if layer == 0 {
            shapes.extend([
                (p("attn_qkv.weight"), vec![h, qkv]),
                (p("attn_gate.weight"), vec![h, z]),
                (p("ssm_beta.weight"), vec![h, nv]),
                (p("ssm_alpha.weight"), vec![h, nv]),
                (p("ssm_a"), vec![nv]),
                (p("ssm_dt.bias"), vec![nv]),
                (p("ssm_conv1d.weight"), vec![k, qkv]),
                (p("ssm_norm.weight"), vec![d]),
                (p("ssm_out.weight"), vec![z, h]),
            ]);
        } else {
            shapes.extend([
                (p("attn_q.weight"), vec![h, nq * hd * 2]),
                (p("attn_k.weight"), vec![h, hd]),
                (p("attn_v.weight"), vec![h, hd]),
                (p("attn_q_norm.weight"), vec![hd]),
                (p("attn_k_norm.weight"), vec![hd]),
                (p("attn_output.weight"), vec![nq * hd, h]),
            ]);
        }
    }
    let tensors: Vec<TensorOut> = shapes
        .into_iter()
        .filter(|(name, _)| Some(name.as_str()) != drop)
        .map(|(name, dims)| TensorOut {
            data: vec![0; dims.iter().product::<u64>() as usize * 4],
            name,
            dims,
            ty: GgmlType::F32,
        })
        .collect();
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let tag = drop.unwrap_or("full").replace('.', "_");
    let path = std::env::temp_dir().join(format!("llmk-qwen35-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let index = open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    index
}

#[test]
fn qwen35moe_header_maps_without_hc() {
    let cfg = ExpConfig::load(&toy_qwen35(None)).unwrap();
    assert_eq!(
        (cfg.residual, cfg.delta_gate),
        (Residual::Single, Gate::Silu)
    );
    assert_eq!((cfg.hidden, cfg.vocab, cfg.n_layers), (8, 16, 2));
    assert_eq!(cfg.recurrent, vec![true, false]);
    assert_eq!((cfg.hc, cfg.rank, cfg.indexer_dim), (1, 0, 0));
    assert_eq!(cfg.compress, vec![1, 1]);
    assert!(cfg.ple_layers.is_empty());
    assert_eq!(cfg.rope_sections, [1, 0, 0, 0]);
    assert_eq!((cfg.experts, cfg.top_k, cfg.ffn), (2, 1, 4));
    assert_eq!((cfg.n_qk, cfg.n_v, cfg.ssm_d, cfg.ssm_k), (1, 2, 4, 2));
    assert!((cfg.eps - 1e-6).abs() < 1e-12);
}

#[test]
fn qwen35moe_names_the_missing_tensor() {
    let err = ExpConfig::load(&toy_qwen35(Some("blk.0.ssm_alpha.weight"))).unwrap_err();
    assert!(err.contains("blk.0.ssm_alpha.weight"), "{err}");
    let err = ExpConfig::load(&toy_qwen35(Some("output_norm.weight"))).unwrap_err();
    assert!(err.contains("output_norm.weight"), "{err}");
}
