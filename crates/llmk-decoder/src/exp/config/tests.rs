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
    zero_index("qwen35", drop, &meta, shapes)
}

/// File GGUF với các tensor f32 toàn 0 trong `shapes`, trừ `drop`.
fn zero_index(
    kind: &str,
    drop: Option<&str>,
    meta: &[(String, OutValue)],
    shapes: Vec<(String, Vec<u64>)>,
) -> llmk_core::GgufIndex {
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
    let bytes = write_gguf(meta, &tensors).unwrap();
    let tag = drop.unwrap_or("full").replace('.', "_");
    // Test chạy song song trong một tiến trình: mỗi lần gọi một file.
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let nth = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = format!("llmk-{kind}-{tag}-{}-{nth}.gguf", std::process::id());
    let path = std::env::temp_dir().join(name);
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

/// Header `qwen3moe` thu nhỏ: 2 lớp attention không cổng, MoE không shared expert.
fn toy_qwen3(drop: Option<&str>, extra: Option<(&str, OutValue)>) -> llmk_core::GgufIndex {
    let (h, e, f, nq, hd) = (8u64, 2u64, 4u64, 2u64, 4u64);
    let key = |rest: &str| format!("qwen3moe.{rest}");
    let mut meta = vec![
        (
            "general.architecture".into(),
            OutValue::Str("qwen3moe".into()),
        ),
        (key("block_count"), OutValue::U32(2)),
        (key("embedding_length"), OutValue::U32(h as u32)),
        (key("attention.layer_norm_rms_epsilon"), OutValue::F32(1e-6)),
        (key("attention.head_count"), OutValue::U32(nq as u32)),
        (key("attention.head_count_kv"), OutValue::U32(1)),
        (key("attention.key_length"), OutValue::U32(hd as u32)),
        (key("attention.value_length"), OutValue::U32(hd as u32)),
        (key("rope.freq_base"), OutValue::F32(1e6)),
        (key("expert_count"), OutValue::U32(e as u32)),
        (key("expert_used_count"), OutValue::U32(1)),
        (key("expert_feed_forward_length"), OutValue::U32(f as u32)),
    ];
    meta.extend(extra.map(|(rest, value)| (key(rest), value)));
    let mut shapes: Vec<(String, Vec<u64>)> = vec![
        ("token_embd.weight".into(), vec![h, 16]),
        ("output_norm.weight".into(), vec![h]),
    ];
    for layer in 0..2 {
        let p = |rest: &str| format!("blk.{layer}.{rest}.weight");
        shapes.extend([
            (p("attn_norm"), vec![h]),
            (p("ffn_norm"), vec![h]),
            (p("attn_q"), vec![h, nq * hd]),
            (p("attn_k"), vec![h, hd]),
            (p("attn_v"), vec![h, hd]),
            (p("attn_q_norm"), vec![hd]),
            (p("attn_k_norm"), vec![hd]),
            (p("attn_output"), vec![nq * hd, h]),
            (p("ffn_gate_inp"), vec![h, e]),
            (p("ffn_gate_exps"), vec![h, f, e]),
            (p("ffn_up_exps"), vec![h, f, e]),
            (p("ffn_down_exps"), vec![f, h, e]),
        ]);
    }
    zero_index("qwen3", drop, &meta, shapes)
}

#[test]
fn qwen3moe_header_has_no_gate_and_no_shared_expert() {
    let cfg = ExpConfig::load(&toy_qwen3(None, None)).unwrap();
    assert_eq!(cfg.residual, Residual::Single);
    assert!(!cfg.attn_gate && !cfg.shared);
    assert_eq!((cfg.hidden, cfg.vocab, cfg.n_layers), (8, 16, 2));
    assert_eq!(cfg.recurrent, vec![false, false]);
    assert_eq!((cfg.q_rows(), cfg.rope_dim), (8, 4));
    assert_eq!((cfg.experts, cfg.top_k, cfg.ffn), (2, 1, 4));
    // K, V và bản K xếp làn của hai lớp, 10 vị trí.
    assert_eq!(cfg.state_bytes(10, false), 2 * 10 * 4 * 3 * 4);
}

#[test]
fn qwen3moe_rejects_what_it_cannot_run() {
    let fails = |drop, extra| ExpConfig::load(&toy_qwen3(drop, extra)).unwrap_err();
    let err = fails(Some("blk.1.attn_q_norm.weight"), None);
    assert!(err.contains("blk.1.attn_q_norm.weight"), "{err}");
    let err = fails(
        None,
        Some(("rope.scaling.type", OutValue::Str("yarn".into()))),
    );
    assert!(err.contains("rope.scaling.type"), "{err}");
    let err = fails(None, Some(("rope.scaling.factor", OutValue::F32(4.0))));
    assert!(err.contains("RoPE"), "{err}");
}

/// Header model FFN thường: một lớp, 2 head q, 1 head k/v, head 4.
fn toy_dense(arch: &str, experts: u32, extra: Option<&str>) -> llmk_core::GgufIndex {
    let key = |rest: &str| format!("{arch}.{rest}");
    let meta = [
        ("general.architecture".into(), OutValue::Str(arch.into())),
        (key("block_count"), OutValue::U32(1)),
        (key("embedding_length"), OutValue::U32(8)),
        (key("feed_forward_length"), OutValue::U32(16)),
        (key("attention.head_count"), OutValue::U32(2)),
        (key("attention.head_count_kv"), OutValue::U32(1)),
        (key("attention.layer_norm_rms_epsilon"), OutValue::F32(1e-6)),
        (key("rope.freq_base"), OutValue::F32(1e4)),
        (key("expert_count"), OutValue::U32(experts)),
    ];
    let mut shapes: Vec<(&str, Vec<u64>)> = vec![
        ("token_embd.weight", vec![8, 5]),
        ("output_norm.weight", vec![8]),
        ("blk.0.attn_norm.weight", vec![8]),
        ("blk.0.ffn_norm.weight", vec![8]),
        ("blk.0.attn_q.weight", vec![8, 8]),
        ("blk.0.attn_k.weight", vec![8, 4]),
        ("blk.0.attn_v.weight", vec![8, 4]),
        ("blk.0.attn_output.weight", vec![8, 8]),
        ("blk.0.ffn_gate.weight", vec![8, 16]),
        ("blk.0.ffn_up.weight", vec![8, 16]),
        ("blk.0.ffn_down.weight", vec![16, 8]),
    ];
    if arch == "qwen3" {
        shapes.push(("blk.0.attn_q_norm.weight", vec![4]));
        shapes.push(("blk.0.attn_k_norm.weight", vec![4]));
    }
    if arch == "qwen2" {
        shapes.push(("blk.0.attn_q.bias", vec![8]));
        shapes.push(("blk.0.attn_k.bias", vec![4]));
        shapes.push(("blk.0.attn_v.bias", vec![4]));
    }
    shapes.extend(extra.map(|name| (name, vec![4])));
    let tensors: Vec<_> = shapes
        .into_iter()
        .map(|(name, dims)| TensorOut {
            name: name.into(),
            data: vec![0; dims.iter().product::<u64>() as usize * 4],
            dims,
            ty: GgmlType::F32,
        })
        .collect();
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("llmk-dense-{}-{id}.gguf", std::process::id()));
    std::fs::write(&path, write_gguf(&meta, &tensors).unwrap()).unwrap();
    let index = open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    index
}

#[test]
fn impossible_layer_counts_fail_before_allocation() {
    for mut index in [
        toy_dense("llama", 0, None),
        toy_qwen3(None, None),
        toy_qwen35(None),
    ] {
        for (key, value) in &mut index.metadata {
            if key.ends_with(".block_count") {
                *value = llmk_core::MetaValue::U64(u64::MAX);
            }
        }
        assert_eq!(runtime_state_bytes(&index, 16, false), 0);
        assert!(ExpConfig::load(&index).unwrap_err().contains("block_count"));
    }
}

#[test]
fn ungated_wide_heads_use_host_attention() {
    use crate::exp::plan::{AttentionKernel, ExecutionPlan};
    let mut cfg = ExpConfig::load(&toy_dense("llama", 0, None)).unwrap();
    cfg.hidden = 2048;
    cfg.n_q = 8;
    cfg.n_kv = 2;
    cfg.head_dim = 256;
    let plan = ExecutionPlan::load(&cfg, true);
    for heads in [8, 16] {
        cfg.n_q = heads;
        let attn = plan.attention(&cfg, 0);
        assert_eq!(attn.select(1, false), AttentionKernel::HostDense);
        assert!(attn.host_batch() && !attn.batch_allowed(1));
    }
    cfg.attn_gate = true;
    assert_eq!(
        plan.attention(&cfg, 0).select(1, false),
        AttentionKernel::Dense
    );
}

#[test]
fn dense_models_load_and_refuse_what_they_cannot_run() {
    let qwen = ExpConfig::load(&toy_dense("qwen3", 0, None)).unwrap();
    let llama = ExpConfig::load(&toy_dense("llama", 0, Some("rope_freqs.weight"))).unwrap_err();
    assert!(llama.contains("rope_freqs.weight"), "sai số cặp: {llama}");
    let llama = ExpConfig::load(&toy_dense("llama", 0, None)).unwrap();
    let old = ExpConfig::load(&toy_dense("qwen2", 0, None)).unwrap();
    for cfg in [&qwen, &llama, &old] {
        // `key_length` thiếu thì chia đều hidden cho các head q.
        assert!(cfg.dense() && cfg.head_dim == 4 && cfg.rope_dim == 4);
        assert_eq!(cfg.q_rows(), 8);
    }
    assert_eq!((qwen.qk_norm, qwen.rope_pairs), (true, false));
    assert_eq!((llama.qk_norm, llama.rope_pairs), (false, true));
    assert_eq!((old.qk_norm, old.rope_pairs), (false, false));
    assert_eq!(
        [qwen.qkv_bias, llama.qkv_bias, old.qkv_bias],
        [false, false, true]
    );
    // Head rộng khác 128 và 64: attention trên CPU, card không giữ K/V.
    assert_eq!(dense_kv_row(&toy_dense("llama", 0, None)), 0);
    let odd = |index| ExpConfig::load(&index).unwrap_err();
    assert!(odd(toy_dense("llama", 8, None)).contains("expert"));
    let bias = odd(toy_dense("llama", 0, Some("blk.0.attn_q.bias")));
    assert!(bias.contains("attn_q.bias"), "{bias}");
    // Hệ số chia của `rope_freqs` làm cặp đó quay chậm lại.
    let mut slow = llama.clone();
    slow.rope_freqs = vec![1.0, 2.0];
    let (plain, scaled) = (llama.rope_at(6), slow.rope_at(6));
    assert!((plain[0].0 - scaled[0].0).abs() < 1e-6);
    assert!((llama.rope_at(3)[1].0 - scaled[1].0).abs() < 1e-6);
}
