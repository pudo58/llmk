//! Cấu hình model FFN thường, một luồng residual: `qwen3` (chuẩn hoá q/k), `qwen2` (q, k, v có bias) và
//! `llama`, gồm cả Mistral (RoPE xoay cặp chiều liền nhau, có thể kèm `rope_freqs.weight`).
//! Các trường MoE, DeltaNet, HC, PLE, indexer để trống.

use super::*;

pub(super) fn load(index: &GgufIndex, arch: &str) -> Result<ExpConfig, String> {
    let key = |rest: &str| format!("{arch}.{rest}");
    let need = |rest: &str| need_usize(index, &key(rest));
    let float = |rest: &str| {
        let name = key(rest);
        index
            .meta_f64(&name)
            .map(|v| v as f32)
            .ok_or_else(|| llmk_env::text!("thiếu {name}", "missing {name}"))
    };
    let or = |rest: &str, other: usize| match index.meta_u64(&key(rest)) {
        Some(n) => usize::try_from(n)
            .map_err(|_| llmk_env::text!("{} quá lớn", "{} is too large", key(rest))),
        None => Ok(other),
    };
    if or("expert_count", 0)? != 0 {
        return Err(llmk_env::text!(
            "{arch} có expert chưa hỗ trợ",
            "{arch} with experts is not supported yet"
        ));
    }
    let n_layers = need("block_count")?;
    let hidden = need("embedding_length")?;
    let n_q = need("attention.head_count")?;
    let n_kv = or("attention.head_count_kv", n_q)?;
    if n_layers == 0 || hidden == 0 {
        return Err(llmk_env::tr!(
            "block_count và embedding_length phải lớn hơn 0",
            "block_count and embedding_length must be greater than 0"
        )
        .into());
    }
    if n_kv == 0 || n_q == 0 || !n_q.is_multiple_of(n_kv) {
        return Err(llmk_env::tr!(
            "head Q không chia hết cho head KV",
            "Q head count is not divisible by KV head count"
        )
        .into());
    }
    let head_dim = or("attention.key_length", hidden / n_q)?;
    if or("attention.value_length", head_dim)? != head_dim {
        return Err(llmk_env::tr!(
            "attention.value_length khác key_length",
            "attention.value_length differs from key_length"
        )
        .into());
    }
    let rope_dim = or("rope.dimension_count", head_dim)?;
    if head_dim == 0 || rope_dim != head_dim || !rope_dim.is_multiple_of(2) {
        return Err(llmk_env::tr!(
            "rope.dimension_count phải chẵn và bằng key_length",
            "rope.dimension_count must be even and equal to key_length"
        )
        .into());
    }
    qwen3::plain_rope(index, arch)?;
    let cfg = ExpConfig {
        residual: Residual::Single,
        delta_gate: Gate::Sigmoid,
        router: crate::exp::ffn::RouterSpec::softmax_norm(),
        attn_gate: false,
        shared: false,
        qk_norm: arch == llmk_core::Arch::Qwen3.name(),
        rope_pairs: arch == llmk_core::Arch::Llama.name(),
        qkv_bias: arch == llmk_core::Arch::Qwen2.name(),
        rope_freqs: Vec::new(),
        oss: None,
        hidden,
        vocab: vocab_of(index)?,
        n_layers,
        hc: 1,
        rank: 0,
        eps: float("attention.layer_norm_rms_epsilon")?,
        recurrent: vec![false; n_layers],
        n_q,
        n_kv,
        head_dim,
        rope_dim,
        rope_base: float("rope.freq_base")?,
        rope_sections: [0; 4],
        ssm_k: 0,
        ssm_d: 0,
        n_qk: 0,
        n_v: 0,
        experts: 0,
        top_k: 0,
        ffn: need("feed_forward_length")?,
        indexer_heads: 0,
        indexer_dim: 0,
        indexer_topk: 0,
        compress: vec![1; n_layers],
        ple_layers: Vec::new(),
        ple: PleMeta::none(),
    };
    check(index, &cfg)?;
    Ok(cfg)
}

fn check(index: &GgufIndex, cfg: &ExpConfig) -> Result<(), String> {
    let (h, ffn) = (cfg.hidden as u64, cfg.ffn as u64);
    let bias =
        |rest: &str| cfg.qkv_bias && ["attn_q.bias", "attn_k.bias", "attn_v.bias"].contains(&rest);
    // Bias và các norm phụ đổi kết quả: có là báo lỗi thay vì bỏ qua.
    let known = |name: &str| match name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some((_, rest)) => {
            bias(rest)
                || matches!(
                    rest,
                    "attn_norm.weight"
                        | "ffn_norm.weight"
                        | "attn_q.weight"
                        | "attn_k.weight"
                        | "attn_v.weight"
                        | "attn_output.weight"
                        | "attn_q_norm.weight"
                        | "attn_k_norm.weight"
                        | "ffn_gate.weight"
                        | "ffn_up.weight"
                        | "ffn_down.weight"
                )
        }
        None => matches!(
            name,
            "token_embd.weight" | "output.weight" | "output_norm.weight" | "rope_freqs.weight"
        ),
    };
    if let Some(odd) = index.tensors.iter().find(|t| !known(&t.name)) {
        return Err(llmk_env::text!(
            "tensor {} chưa hỗ trợ",
            "tensor {} is not supported yet",
            odd.name
        ));
    }
    expect(index, "output_norm.weight", &[h], Kind::F32)?;
    if index.tensors.iter().any(|t| t.name == "rope_freqs.weight") {
        expect(
            index,
            "rope_freqs.weight",
            &[cfg.rope_dim as u64 / 2],
            Kind::F32,
        )?;
    }
    for layer in 0..cfg.n_layers {
        let p = |rest: &str| format!("blk.{layer}.{rest}");
        expect(index, &p("attn_norm.weight"), &[h], Kind::F32)?;
        expect(index, &p("ffn_norm.weight"), &[h], Kind::F32)?;
        expect(index, &p("ffn_gate.weight"), &[h, ffn], Kind::Mat)?;
        expect(index, &p("ffn_up.weight"), &[h, ffn], Kind::Mat)?;
        expect(index, &p("ffn_down.weight"), &[ffn, h], Kind::Mat)?;
        check_attn(index, cfg, layer)?;
    }
    Ok(())
}
