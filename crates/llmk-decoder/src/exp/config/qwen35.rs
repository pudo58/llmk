//! Cấu hình `qwen35moe`: DeltaNet xen attention đầy đủ, MoE có shared expert, imRoPE.
//! Không có HC, PLE, indexer hay MTP; các trường đó để trống (`hc = 1`, `rank = 0`).

use super::*;

pub(super) fn load(index: &GgufIndex) -> Result<ExpConfig, String> {
    let key = |rest: &str| format!("qwen35moe.{rest}");
    let need = |rest: &str| need_usize(index, &key(rest));
    let blocks = need("block_count")?;
    let nextn = index
        .meta_u64(&key("nextn_predict_layers"))
        .map_or(Ok(0), usize::try_from)
        .map_err(|_| "nextn_predict_layers quá lớn".to_string())?;
    if nextn >= blocks {
        return Err("nextn_predict_layers không nhỏ hơn block_count".into());
    }
    let n_layers = blocks - nextn;
    let hidden = need("embedding_length")?;
    let eps = index
        .meta_f64(&key("attention.layer_norm_rms_epsilon"))
        .ok_or_else(|| "thiếu qwen35moe.attention.layer_norm_rms_epsilon".to_string())?
        as f32;
    let n_q = need("attention.head_count")?;
    let n_kv = need("attention.head_count_kv")?;
    let head_dim = need("attention.key_length")?;
    if index.meta_u64(&key("attention.value_length")) != Some(head_dim as u64) {
        return Err("attention.value_length khác key_length".into());
    }
    let rope_base = index
        .meta_f64(&key("rope.freq_base"))
        .ok_or_else(|| "thiếu qwen35moe.rope.freq_base".to_string())? as f32;
    let sections = index
        .meta_i32s(&key("rope.dimension_sections"))
        .filter(|v| v.len() == 4)
        .ok_or_else(|| "thiếu qwen35moe.rope.dimension_sections".to_string())?;
    let ffn = need("expert_feed_forward_length")?;
    if index
        .meta_u64(&key("expert_shared_feed_forward_length"))
        .is_some_and(|n| n != ffn as u64)
    {
        return Err("shared expert khác độ rộng expert trượt".into());
    }
    let cfg = ExpConfig {
        residual: Residual::Single,
        delta_gate: Gate::Silu,
        router: crate::exp::ffn::RouterSpec::softmax_norm(),
        hidden,
        vocab: vocab_of(index)?,
        n_layers,
        hc: 1,
        rank: 0,
        eps,
        recurrent: recurrent_layers(index, blocks)?[..n_layers].to_vec(),
        n_q,
        n_kv,
        head_dim,
        rope_dim: need("rope.dimension_count")?,
        rope_base,
        rope_sections: [sections[0], sections[1], sections[2], sections[3]],
        ssm_k: need("ssm.conv_kernel")?,
        ssm_d: need("ssm.state_size")?,
        n_qk: need("ssm.group_count")?,
        n_v: need("ssm.time_step_rank")?,
        experts: need("expert_count")?,
        top_k: need("expert_used_count")?,
        ffn,
        indexer_heads: 0,
        indexer_dim: 0,
        indexer_topk: 0,
        compress: vec![1; n_layers],
        ple_layers: Vec::new(),
        ple: PleMeta {
            ngram: 0,
            per_gram: 0,
            heads: 0,
            conv_k: 0,
            eos: 0,
            head_dim: 0,
            multipliers: Vec::new(),
            offsets: Vec::new(),
            vocabs: Vec::new(),
            table: String::new(),
        },
    };
    if cfg.top_k == 0 || cfg.top_k > 8 || cfg.top_k > cfg.experts {
        return Err("expert_used_count phải từ 1 đến 8".into());
    }
    if n_kv == 0 || !n_q.is_multiple_of(n_kv) {
        return Err("head Q không chia hết cho head KV".into());
    }
    if cfg.n_qk == 0 || !cfg.n_v.is_multiple_of(cfg.n_qk) {
        return Err("head V của DeltaNet không chia hết cho head QK".into());
    }
    if need("ssm.inner_size")? != cfg.z_dim() {
        return Err("ssm.inner_size không bằng head V × state".into());
    }
    check(index, &cfg)?;
    Ok(cfg)
}

/// `attention.recurrent_layers` nếu có, không thì suy từ `full_attention_interval`
/// (lớp `i` là attention khi `(i + 1) % interval == 0`).
fn recurrent_layers(index: &GgufIndex, blocks: usize) -> Result<Vec<bool>, String> {
    if let Some(flags) = index.meta_bools("qwen35moe.attention.recurrent_layers") {
        if flags.len() != blocks {
            return Err("recurrent_layers không dài bằng block_count".into());
        }
        return Ok(flags);
    }
    let interval = need_usize(index, "qwen35moe.full_attention_interval")?;
    if interval == 0 {
        return Err("full_attention_interval bằng 0".into());
    }
    Ok((0..blocks).map(|i| (i + 1) % interval != 0).collect())
}

fn check(index: &GgufIndex, cfg: &ExpConfig) -> Result<(), String> {
    let h = cfg.hidden as u64;
    let n_v = cfg.n_v as u64;
    expect(index, "output_norm.weight", &[h], Kind::F32)?;
    for layer in 0..cfg.n_layers {
        let p = |rest: &str| format!("blk.{layer}.{rest}");
        expect(index, &p("attn_norm.weight"), &[h], Kind::F32)?;
        expect(index, &p("post_attention_norm.weight"), &[h], Kind::F32)?;
        check_ffn(index, cfg, layer)?;
        if cfg.recurrent[layer] {
            let qkv = cfg.qkv_dim() as u64;
            let z = cfg.z_dim() as u64;
            expect(index, &p("attn_qkv.weight"), &[h, qkv], Kind::Mat)?;
            expect(index, &p("attn_gate.weight"), &[h, z], Kind::Mat)?;
            expect(index, &p("ssm_beta.weight"), &[h, n_v], Kind::Mat)?;
            expect(index, &p("ssm_alpha.weight"), &[h, n_v], Kind::Mat)?;
            check_ssm(index, cfg, layer)?;
        } else {
            check_attn(index, cfg, layer)?;
        }
    }
    Ok(())
}
