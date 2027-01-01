//! Cấu hình `gpt-oss`: attention đầy đủ và attention cửa sổ xen kẽ, có bias và sink; MoE không shared,
//! router và expert có bias, SwiGLU có chặn. RoPE kéo giãn kiểu YaRN.

use super::*;

pub(super) fn load(index: &GgufIndex) -> Result<ExpConfig, String> {
    let key = |rest: &str| format!("gpt-oss.{rest}");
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
    let window = need("attention.sliding_window")?;
    if index.meta_str(&key("rope.scaling.type")) != Some("yarn") {
        return Err(llmk_env::tr!(
            "gpt-oss.rope.scaling.type phải là yarn",
            "gpt-oss.rope.scaling.type must be yarn"
        )
        .into());
    }
    let (rope_base, factor) = (float("rope.freq_base")?, float("rope.scaling.factor")?);
    let yarn = Yarn {
        factor,
        before: need("rope.scaling.original_context_length")? as f32,
        fast: float("rope.scaling.yarn_beta_fast")?,
        slow: float("rope.scaling.yarn_beta_slow")?,
    };
    let cfg = ExpConfig {
        residual: Residual::Single,
        delta_gate: Gate::Sigmoid,
        router: crate::exp::ffn::RouterSpec::softmax_norm(),
        attn_gate: false,
        shared: false,
        qk_norm: false,
        rope_pairs: false,
        qkv_bias: true,
        rope_freqs: yarn.divisors(head_dim, rope_base),
        oss: Some(Oss {
            window,
            rope_gain: 0.1 * factor.ln() + 1.0,
        }),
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
        rope_dim: head_dim,
        rope_base,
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
    if n_layers == 0 || cfg.hidden == 0 || window == 0 {
        return Err(llmk_env::tr!(
            "block_count, embedding_length và sliding_window phải lớn hơn 0",
            "block_count, embedding_length and sliding_window must be greater than 0"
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
    check(index, &cfg)?;
    Ok(cfg)
}

struct Yarn {
    factor: f32,
    /// Số vị trí model được huấn luyện trước khi kéo giãn.
    before: f32,
    fast: f32,
    slow: f32,
}

impl Yarn {
    /// Số chia tần số của từng cặp chiều: tần số cao giữ nguyên, tần số thấp chia đủ `factor`, ở giữa trộn dần.
    fn divisors(&self, dim: usize, base: f32) -> Vec<f32> {
        let turn = |beta: f32| {
            dim as f32 * (self.before / (beta * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = turn(self.fast).max(0.0);
        let high = turn(self.slow).min(dim as f32 - 1.0);
        let mix = |i: usize| {
            let keep = 1.0 - ((i as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
            1.0 / ((1.0 - keep) / self.factor + keep)
        };
        (0..dim / 2).map(mix).collect()
    }
}

fn check(index: &GgufIndex, cfg: &ExpConfig) -> Result<(), String> {
    let (h, inter, experts) = (cfg.hidden as u64, cfg.ffn as u64, cfg.experts as u64);
    expect(index, "output_norm.weight", &[h], Kind::F32)?;
    for layer in 0..cfg.n_layers {
        let p = |rest: &str| format!("blk.{layer}.{rest}");
        for (name, dims) in [
            ("attn_norm.weight", vec![h]),
            ("post_attention_norm.weight", vec![h]),
            ("attn_output.bias", vec![h]),
            ("attn_sinks.weight", vec![cfg.n_q as u64]),
            ("ffn_gate_inp.bias", vec![experts]),
            ("ffn_gate_exps.bias", vec![inter, experts]),
            ("ffn_up_exps.bias", vec![inter, experts]),
            ("ffn_down_exps.bias", vec![h, experts]),
        ] {
            expect(index, &p(name), &dims, Kind::F32)?;
        }
        check_ffn(index, cfg, layer)?;
        check_attn(index, cfg, layer)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Đáp án tính riêng bằng Python theo công thức YaRN, thông số của gpt-oss.
    #[test]
    fn yarn_keeps_fast_pairs_and_stretches_slow_ones() {
        let yarn = Yarn {
            factor: 32.0,
            before: 4096.0,
            fast: 32.0,
            slow: 1.0,
        };
        let got = yarn.divisors(64, 150_000.0);
        assert_eq!(got.len(), 32);
        assert!(got[..9].iter().all(|&d| d == 1.0) && got[18..].iter().all(|&d| d == 32.0));
        for (i, want) in [(9, 1.104_3), (12, 1.685_695), (17, 13.757_521)] {
            assert!((got[i] - want).abs() < 2e-3 * want, "{i}: {}", got[i]);
        }
    }
}
