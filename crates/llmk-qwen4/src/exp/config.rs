use llmk_core::{GgmlType, GgufIndex};

use crate::moe::ggml_gemv_dtype;

#[derive(Clone, Debug)]
pub struct PleMeta {
    pub ngram: usize,
    pub per_gram: usize,
    pub heads: usize,
    pub conv_k: usize,
    pub eos: u32,
    pub head_dim: usize,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocabs: Vec<u64>,
    pub table: String,
}

#[derive(Clone, Debug)]
pub struct ExpConfig {
    pub hidden: usize,
    pub vocab: usize,
    pub n_layers: usize,
    pub hc: usize,
    pub rank: usize,
    pub eps: f32,
    pub recurrent: Vec<bool>,
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rope_sections: [i32; 4],
    pub ssm_k: usize,
    pub ssm_d: usize,
    pub n_qk: usize,
    pub n_v: usize,
    pub experts: usize,
    pub top_k: usize,
    pub ffn: usize,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_topk: usize,
    pub compress: Vec<i32>,
    pub ple_layers: Vec<usize>,
    pub ple: PleMeta,
}

impl ExpConfig {
    pub fn qkv_dim(&self) -> usize {
        self.n_qk * self.ssm_d * 2 + self.n_v * self.ssm_d
    }

    pub fn z_dim(&self) -> usize {
        self.n_v * self.ssm_d
    }

    pub fn state_bytes(&self, ctx: u64) -> u64 {
        let linear = self.recurrent.iter().filter(|flag| **flag).count() as u64;
        let attn = self.n_layers as u64 - linear;
        let qkv = self.qkv_dim() as u64;
        let ssm = linear
            * (self.n_v as u64 * self.ssm_d as u64 * self.ssm_d as u64
                + self.ssm_k.saturating_sub(1) as u64 * qkv)
            * 4;
        let ple_steps = self.ple.conv_k.saturating_sub(1) as u64 * self.ple.ngram as u64;
        let ple =
            self.ple_layers.len() as u64 * ple_steps * self.hc as u64 * self.hidden as u64 * 4;
        let kv = attn
            * (self.n_kv as u64 * self.head_dim as u64 * 2 + self.indexer_dim as u64)
            * ctx
            * 4;
        ssm + ple + kv
    }

    pub fn load(index: &GgufIndex) -> Result<Self, String> {
        let arch = index
            .meta_str("general.architecture")
            .ok_or_else(|| "thiếu general.architecture".to_string())?;
        if arch != "qwen4exp" {
            return Err(format!("architecture {arch}, cần qwen4exp"));
        }
        let blocks = need_usize(index, "qwen4exp.block_count")?;
        let nextn = need_usize(index, "qwen4exp.nextn_predict_layers")?;
        if nextn >= blocks {
            return Err("nextn_predict_layers không nhỏ hơn block_count".into());
        }
        let n_layers = blocks - nextn;
        let hidden = need_usize(index, "qwen4exp.embedding_length")?;
        let vocab = vocab_of(index)?;
        let hc = need_usize(index, "qwen4exp.hyper_connection.count")?;
        let rank = need_usize(index, "qwen4exp.hyper_connection.low_rank")?;
        let eps = index
            .meta_f64("qwen4exp.attention.layer_norm_rms_epsilon")
            .ok_or_else(|| "thiếu qwen4exp.attention.layer_norm_rms_epsilon".to_string())?
            as f32;
        let n_q = need_usize(index, "qwen4exp.attention.head_count")?;
        let n_kv = need_usize(index, "qwen4exp.attention.head_count_kv")?;
        let head_dim = need_usize(index, "qwen4exp.attention.key_length")?;
        let rope_dim = need_usize(index, "qwen4exp.rope.dimension_count")?;
        let rope_base = index
            .meta_f64("qwen4exp.rope.freq_base")
            .ok_or_else(|| "thiếu qwen4exp.rope.freq_base".to_string())?
            as f32;
        let sections = index
            .meta_i32s("qwen4exp.rope.dimension_sections")
            .filter(|v| v.len() == 4)
            .ok_or_else(|| "thiếu qwen4exp.rope.dimension_sections".to_string())?;
        let ssm_k = need_usize(index, "qwen4exp.ssm.conv_kernel")?;
        let ssm_d = need_usize(index, "qwen4exp.ssm.state_size")?;
        let n_qk = need_usize(index, "qwen4exp.ssm.group_count")?;
        let n_v = need_usize(index, "qwen4exp.ssm.time_step_rank")?;
        let inner = need_usize(index, "qwen4exp.ssm.inner_size")?;
        let experts = need_usize(index, "qwen4exp.expert_count")?;
        let top_k = need_usize(index, "qwen4exp.expert_used_count")?;
        let ffn = need_usize(index, "qwen4exp.expert_feed_forward_length")?;
        let indexer_heads = need_usize(index, "qwen4exp.attention.indexer.head_count")?;
        let indexer_dim = need_usize(index, "qwen4exp.attention.indexer.key_length")?;
        let indexer_topk = need_usize(index, "qwen4exp.attention.indexer.top_k")?;
        let recurrent_all = index
            .meta_bools("qwen4exp.attention.recurrent_layers")
            .ok_or_else(|| "thiếu qwen4exp.attention.recurrent_layers".to_string())?;
        let compress_all = index
            .meta_i32s("qwen4exp.attention.compress_ratios")
            .ok_or_else(|| "thiếu qwen4exp.attention.compress_ratios".to_string())?;
        if recurrent_all.len() != blocks || compress_all.len() != blocks {
            return Err("recurrent_layers/compress_ratios không dài bằng block_count".into());
        }
        if top_k == 0 || top_k > 8 || top_k > experts {
            return Err("expert_used_count phải từ 1 đến 8".into());
        }
        if n_kv == 0 || !n_q.is_multiple_of(n_kv) {
            return Err("head Q không chia hết cho head KV".into());
        }
        if inner != n_v * ssm_d {
            return Err("ssm.inner_size không bằng head V × state".into());
        }
        let ngram = need_usize(index, "qwen4exp.ple.ngram_size")?;
        let per_gram = need_usize(index, "qwen4exp.ple.heads_per_ngram")?;
        let conv_k = need_usize(index, "qwen4exp.ple.conv_kernel")?;
        let eos = u32::try_from(need_u64(index, "qwen4exp.ple.eos_token_id")?)
            .map_err(|_| "ple.eos_token_id vượt u32".to_string())?;
        let head_dim_ple = need_usize(index, "qwen4exp.embedding_length_per_layer_input")?;
        let multipliers = index
            .meta_u64s("qwen4exp.ple.layer_multipliers")
            .ok_or_else(|| "thiếu qwen4exp.ple.layer_multipliers".to_string())?;
        let offsets = index
            .meta_u64s("qwen4exp.ple.head_offsets")
            .ok_or_else(|| "thiếu qwen4exp.ple.head_offsets".to_string())?;
        let vocabs = index
            .meta_u64s("qwen4exp.ple.head_vocab_sizes")
            .ok_or_else(|| "thiếu qwen4exp.ple.head_vocab_sizes".to_string())?;
        let heads = per_gram * ngram.saturating_sub(1);
        if multipliers.len() < ngram || offsets.len() != heads || vocabs.len() != heads {
            return Err("PLE multipliers/offsets/vocab không khớp số head".into());
        }
        let ple_layers = index
            .meta_i32s("qwen4exp.ple.layers")
            .ok_or_else(|| "thiếu qwen4exp.ple.layers".to_string())?
            .into_iter()
            .map(|v| usize::try_from(v).map_err(|_| "ple.layers âm".to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        for layer in &ple_layers {
            if *layer >= n_layers {
                return Err(format!("PLE lớp {layer} nằm ngoài 0..{n_layers}"));
            }
        }
        let cfg = Self {
            hidden,
            vocab,
            n_layers,
            hc,
            rank,
            eps,
            recurrent: recurrent_all[..n_layers].to_vec(),
            n_q,
            n_kv,
            head_dim,
            rope_dim,
            rope_base,
            rope_sections: [sections[0], sections[1], sections[2], sections[3]],
            ssm_k,
            ssm_d,
            n_qk,
            n_v,
            experts,
            top_k,
            ffn,
            indexer_heads,
            indexer_dim,
            indexer_topk,
            compress: compress_all[..n_layers].to_vec(),
            ple_layers,
            ple: PleMeta {
                ngram,
                per_gram,
                heads,
                conv_k,
                eos,
                head_dim: head_dim_ple,
                multipliers,
                offsets,
                vocabs,
                table: "per_layer_token_embd.weight".into(),
            },
        };
        cfg.check_tensors(index)?;
        Ok(cfg)
    }

    fn check_tensors(&self, index: &GgufIndex) -> Result<(), String> {
        let h = self.hidden as u64;
        let hc = self.hc as u64;
        let width = h * hc;
        let rank = self.rank as u64;
        expect(index, "output_hc_norm.weight", &[width], Kind::F32)?;
        expect(index, "output_hc_down.weight", &[width, rank], Kind::Mat)?;
        expect(index, "output_hc_up.weight", &[rank, width], Kind::Mat)?;
        if !self.ple_layers.is_empty() {
            let table = index
                .tensors
                .iter()
                .find(|t| t.name == self.ple.table)
                .ok_or_else(|| format!("thiếu {}", self.ple.table))?;
            if table.dims.first().copied() != Some(self.ple.head_dim as u64) {
                return Err(format!(
                    "{} chiều đầu không phải {}",
                    self.ple.table, self.ple.head_dim
                ));
            }
            if table.ty != GgmlType::Q5_0 {
                return Err(format!("{} cần Q5_0", self.ple.table));
            }
        }
        let qkv = self.qkv_dim() as u64;
        let z = self.z_dim() as u64;
        for layer in 0..self.n_layers {
            let p = |rest: &str| format!("blk.{layer}.{rest}");
            expect(index, &p("hc_attn_norm.weight"), &[width], Kind::F32)?;
            expect(
                index,
                &p("hc_attn_down_inject.weight"),
                &[width, rank + hc],
                Kind::Mat,
            )?;
            expect(index, &p("hc_attn_up.weight"), &[rank, width], Kind::Mat)?;
            expect(index, &p("hc_ffn_norm.weight"), &[width], Kind::F32)?;
            expect(
                index,
                &p("hc_ffn_down_inject.weight"),
                &[width, rank + hc],
                Kind::Mat,
            )?;
            expect(index, &p("hc_ffn_up.weight"), &[rank, width], Kind::Mat)?;
            expect(
                index,
                &p("ffn_gate_inp.weight"),
                &[h, self.experts as u64],
                Kind::Mat,
            )?;
            expect(index, &p("ffn_gate_inp_shexp.weight"), &[h], Kind::F32)?;
            expect(
                index,
                &p("ffn_gate_shexp.weight"),
                &[h, self.ffn as u64],
                Kind::Mat,
            )?;
            expect(
                index,
                &p("ffn_up_shexp.weight"),
                &[h, self.ffn as u64],
                Kind::Mat,
            )?;
            expect(
                index,
                &p("ffn_down_shexp.weight"),
                &[self.ffn as u64, h],
                Kind::Mat,
            )?;
            expect(
                index,
                &p("ffn_gate_exps.weight"),
                &[h, self.ffn as u64, self.experts as u64],
                Kind::Mat,
            )?;
            expect(
                index,
                &p("ffn_up_exps.weight"),
                &[h, self.ffn as u64, self.experts as u64],
                Kind::Mat,
            )?;
            expect(
                index,
                &p("ffn_down_exps.weight"),
                &[self.ffn as u64, h, self.experts as u64],
                Kind::Mat,
            )?;
            if self.recurrent[layer] {
                expect(index, &p("attn_qkv_gate.weight"), &[h, qkv + z], Kind::Mat)?;
                expect(
                    index,
                    &p("ssm_beta_alpha.weight"),
                    &[h, self.n_v as u64 * 2],
                    Kind::Mat,
                )?;
                expect(index, &p("ssm_a"), &[self.n_v as u64], Kind::F32)?;
                expect(index, &p("ssm_dt.bias"), &[self.n_v as u64], Kind::F32)?;
                expect(
                    index,
                    &p("ssm_conv1d.weight"),
                    &[self.ssm_k as u64, qkv],
                    Kind::Conv,
                )?;
                expect(
                    index,
                    &p("ssm_norm.weight"),
                    &[self.ssm_d as u64],
                    Kind::F32,
                )?;
                expect(index, &p("ssm_out.weight"), &[z, h], Kind::Mat)?;
            } else {
                expect(
                    index,
                    &p("attn_q.weight"),
                    &[h, self.n_q as u64 * self.head_dim as u64 * 2],
                    Kind::Mat,
                )?;
                expect(
                    index,
                    &p("attn_k.weight"),
                    &[h, self.n_kv as u64 * self.head_dim as u64],
                    Kind::Mat,
                )?;
                expect(
                    index,
                    &p("attn_v.weight"),
                    &[h, self.n_kv as u64 * self.head_dim as u64],
                    Kind::Mat,
                )?;
                expect(
                    index,
                    &p("attn_q_norm.weight"),
                    &[self.head_dim as u64],
                    Kind::F32,
                )?;
                expect(
                    index,
                    &p("attn_k_norm.weight"),
                    &[self.head_dim as u64],
                    Kind::F32,
                )?;
                expect(
                    index,
                    &p("attn_output.weight"),
                    &[self.n_q as u64 * self.head_dim as u64, h],
                    Kind::Mat,
                )?;
                expect(
                    index,
                    &p("indexer.k_proj.weight"),
                    &[h, self.indexer_dim as u64],
                    Kind::Mat,
                )?;
                expect(
                    index,
                    &p("indexer.q_proj.weight"),
                    &[h, self.indexer_heads as u64 * self.indexer_dim as u64],
                    Kind::Mat,
                )?;
                expect(
                    index,
                    &p("indexer.k_norm.weight"),
                    &[self.indexer_dim as u64],
                    Kind::F32,
                )?;
                expect(
                    index,
                    &p("indexer.q_norm.weight"),
                    &[self.indexer_dim as u64],
                    Kind::F32,
                )?;
            }
            if self.ple_layers.contains(&layer) {
                expect(index, &p("ple_key.weight"), &[h, width], Kind::Mat)?;
                expect(index, &p("ple_value.weight"), &[h, h], Kind::Mat)?;
                expect(index, &p("ple_norm_key.weight"), &[width], Kind::F32)?;
                expect(index, &p("ple_norm_query.weight"), &[width], Kind::F32)?;
                expect(index, &p("ple_norm_conv.weight"), &[width], Kind::F32)?;
                expect(
                    index,
                    &p("ple_conv1d.weight"),
                    &[self.ple.conv_k as u64, width],
                    Kind::Conv,
                )?;
            }
        }
        Ok(())
    }
}

pub fn runtime_state_bytes(index: &GgufIndex, ctx: u64) -> u64 {
    ExpConfig::load(index)
        .map(|cfg| cfg.state_bytes(ctx))
        .unwrap_or(0)
}

enum Kind {
    Mat,
    F32,
    Conv,
}

fn expect(index: &GgufIndex, name: &str, dims: &[u64], kind: Kind) -> Result<(), String> {
    let tensor = index
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| format!("thiếu tensor {name}"))?;
    if tensor.dims.as_slice() != dims {
        return Err(format!("{name} shape {:?}, cần {dims:?}", tensor.dims));
    }
    match kind {
        Kind::F32 if tensor.ty != GgmlType::F32 => {
            return Err(format!("{name} cần f32"));
        }
        Kind::Conv if tensor.ty != GgmlType::F32 && tensor.ty != GgmlType::F16 => {
            return Err(format!("{name} cần f32 hoặc f16"));
        }
        Kind::Mat if ggml_gemv_dtype(tensor.ty).is_none() => {
            return Err(format!("{name} dtype {:?} chưa có GEMV", tensor.ty));
        }
        _ => {}
    }
    Ok(())
}

fn need_u64(index: &GgufIndex, key: &str) -> Result<u64, String> {
    index.meta_u64(key).ok_or_else(|| format!("thiếu {key}"))
}

fn need_usize(index: &GgufIndex, key: &str) -> Result<usize, String> {
    let n = need_u64(index, key)?;
    usize::try_from(n).map_err(|_| format!("{key} quá lớn"))
}

fn vocab_of(index: &GgufIndex) -> Result<usize, String> {
    let embed = index
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .ok_or_else(|| "thiếu token_embd.weight".to_string())?;
    let vocab = *embed
        .dims
        .get(1)
        .ok_or_else(|| "token_embd thiếu vocab".to_string())?;
    usize::try_from(vocab).map_err(|_| "vocab quá lớn".to_string())
}

#[cfg(test)]
mod tests {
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
        let path =
            std::env::temp_dir().join(format!("llmk-qwen4exp-meta-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let err = ExpConfig::load(&index).unwrap_err();
        assert!(err.contains("qwen4exp.block_count"), "{err}");
        assert_eq!(runtime_state_bytes(&index, 16), 0);
    }

    #[test]
    #[ignore = "cần LLMK_QWEN4_GGUF, chỉ đọc header"]
    fn real_header_matches_qwen4exp() {
        let path = std::env::var("LLMK_QWEN4_GGUF").expect("LLMK_QWEN4_GGUF");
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
        assert!(cfg.state_bytes(4096) > 60 * 1024 * 1024);
    }
}
