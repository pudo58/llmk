//! Cấu hình `qwen3moe`: mọi lớp là attention đầy đủ không cổng (chuẩn hoá q/k), MoE không có
//! shared expert, RoPE thường. Các trường DeltaNet, HC, PLE, indexer để trống.

use super::*;

pub(super) fn load(index: &GgufIndex) -> Result<ExpConfig, String> {
    let key = |rest: &str| format!("qwen3moe.{rest}");
    let need = |rest: &str| need_usize(index, &key(rest));
    let float = |rest: &str| {
        let name = key(rest);
        index
            .meta_f64(&name)
            .map(|v| v as f32)
            .ok_or_else(|| llmk_env::text!("thiếu {name}", "missing {name}"))
    };
    let n_layers = need("block_count")?;
    let head_dim = need("attention.key_length")?;
    if index.meta_u64(&key("attention.value_length")) != Some(head_dim as u64) {
        return Err(llmk_env::tr!(
            "attention.value_length khác key_length",
            "attention.value_length differs from key_length"
        )
        .into());
    }
    plain_rope(index, "qwen3moe")?;
    let rope_dim = match index.meta_u64(&key("rope.dimension_count")) {
        Some(n) => usize::try_from(n).map_err(|_| {
            llmk_env::tr!(
                "rope.dimension_count quá lớn",
                "rope.dimension_count is too large"
            )
            .to_string()
        })?,
        None => head_dim,
    };
    let cfg = ExpConfig {
        residual: Residual::Single,
        delta_gate: Gate::Sigmoid,
        router: crate::exp::ffn::RouterSpec::softmax_norm(),
        attn_gate: false,
        shared: false,
        qk_norm: true,
        rope_pairs: false,
        qkv_bias: false,
        rope_freqs: Vec::new(),
        oss: None,
        hidden: need("embedding_length")?,
        vocab: vocab_of(index)?,
        n_layers,
        hc: 1,
        rank: 0,
        eps: float("attention.layer_norm_rms_epsilon")?,
        recurrent: vec![false; n_layers],
        n_q: need("attention.head_count")?,
        n_kv: need("attention.head_count_kv")?,
        head_dim,
        rope_dim,
        rope_base: float("rope.freq_base")?,
        rope_sections: [0; 4],
        ssm_k: 0,
        ssm_d: 0,
        n_qk: 0,
        n_v: 0,
        experts: need("expert_count")?,
        top_k: need("expert_used_count")?,
        ffn: need("expert_feed_forward_length")?,
        indexer_heads: 0,
        indexer_dim: 0,
        indexer_topk: 0,
        compress: vec![1; n_layers],
        ple_layers: Vec::new(),
        ple: PleMeta::none(),
    };
    if n_layers == 0 || cfg.hidden == 0 {
        return Err(llmk_env::tr!(
            "block_count và embedding_length phải lớn hơn 0",
            "block_count and embedding_length must be greater than 0"
        )
        .into());
    }
    if cfg.top_k == 0 || cfg.top_k > 8 || cfg.top_k > cfg.experts {
        return Err(llmk_env::tr!(
            "expert_used_count phải từ 1 đến 8",
            "expert_used_count must be from 1 to 8"
        )
        .into());
    }
    if cfg.n_kv == 0 || cfg.n_q == 0 || !cfg.n_q.is_multiple_of(cfg.n_kv) {
        return Err(llmk_env::tr!(
            "head Q không chia hết cho head KV",
            "Q head count is not divisible by KV head count"
        )
        .into());
    }
    if rope_dim == 0 || rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
        return Err(llmk_env::tr!(
            "rope.dimension_count phải chẵn và không quá key_length",
            "rope.dimension_count must be even and not exceed key_length"
        )
        .into());
    }
    check(index, &cfg)?;
    Ok(cfg)
}

/// Chỉ nhận RoPE không kéo giãn: file khai báo YaRN hay hệ số khác 1 thì báo lỗi thay vì chạy sai.
pub(super) fn plain_rope(index: &GgufIndex, arch: &str) -> Result<(), String> {
    let kind = index.meta_str(&format!("{arch}.rope.scaling.type"));
    if kind.is_some_and(|kind| kind != "none") {
        return Err(llmk_env::text!(
            "{arch}.rope.scaling.type chưa hỗ trợ",
            "{arch}.rope.scaling.type is not supported yet"
        ));
    }
    let factor = ["rope.scaling.factor", "rope.scale_linear"]
        .iter()
        .find_map(|rest| index.meta_f64(&format!("{arch}.{rest}")));
    if factor.is_some_and(|factor| factor != 0.0 && factor != 1.0) {
        return Err(llmk_env::text!(
            "hệ số kéo giãn RoPE của {arch} chưa hỗ trợ",
            "RoPE scaling factor of {arch} is not supported yet"
        ));
    }
    Ok(())
}

fn check(index: &GgufIndex, cfg: &ExpConfig) -> Result<(), String> {
    let h = cfg.hidden as u64;
    expect(index, "output_norm.weight", &[h], Kind::F32)?;
    for layer in 0..cfg.n_layers {
        let p = |rest: &str| format!("blk.{layer}.{rest}");
        expect(index, &p("attn_norm.weight"), &[h], Kind::F32)?;
        expect(index, &p("ffn_norm.weight"), &[h], Kind::F32)?;
        check_ffn(index, cfg, layer)?;
        check_attn(index, cfg, layer)?;
    }
    Ok(())
}
