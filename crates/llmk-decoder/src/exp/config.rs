use llmk_consts::decoder::exp::long::{KV_HEADS, KV_ROW, LANE, LANE_BYTES, LONG_MIN};
use llmk_core::{GgmlType, GgufIndex};

use crate::moe::ggml_gemv_dtype;

mod dense;
mod qwen3;
mod qwen35;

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

impl PleMeta {
    /// Model không có PLE.
    fn none() -> Self {
        Self {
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
        }
    }
}

/// Cách nối các khối: HC nhiều luồng có trộn, hoặc một luồng residual (chạy trên đường HC
/// với `hc = 1`, không trộn).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residual {
    Hc,
    Single,
}

/// Hàm cổng của DeltaNet (cổng `z` của gated RMSNorm).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Sigmoid,
    Silu,
}

#[derive(Clone, Debug)]
pub struct ExpConfig {
    pub residual: Residual,
    pub delta_gate: Gate,
    pub router: super::ffn::RouterSpec,
    /// Đầu ra attention nhân cổng sigmoid; hàng cổng đi kèm trong `attn_q`.
    pub attn_gate: bool,
    /// Mỗi lớp MoE có shared expert và cổng của nó.
    pub shared: bool,
    /// q, k qua RMSNorm từng head trước RoPE.
    pub qk_norm: bool,
    /// RoPE xoay cặp chiều liền nhau `(2i, 2i + 1)` (`llama`) thay vì `(i, i + d/2)`.
    pub rope_pairs: bool,
    /// Số chia tần số RoPE của từng cặp (`rope_freqs.weight`), trống khi không kéo giãn.
    pub rope_freqs: Vec<f32>,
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
    /// Cổng DeltaNet là SiLU.
    pub fn silu_gate(&self) -> bool {
        self.delta_gate == Gate::Silu
    }

    /// FFN thường ở mọi lớp, không có router và expert.
    pub fn dense(&self) -> bool {
        self.experts == 0
    }

    /// `(sin, cos)` của từng cặp chiều một head ở vị trí `pos`.
    pub fn rope_at(&self, pos: u32) -> Vec<(f32, f32)> {
        if self.rope_freqs.is_empty() {
            let (dim, base) = (self.rope_dim, self.rope_base);
            return super::rope::imrope_table(self.head_dim, pos, dim, base, self.rope_sections);
        }
        let step = -2.0 / self.rope_dim as f32;
        let angle = |(i, div): (usize, &f32)| {
            (pos as f32 * self.rope_base.powf(step * i as f32) / div).sin_cos()
        };
        self.rope_freqs.iter().enumerate().map(angle).collect()
    }

    /// Số hàng của `attn_q`, gồm cả hàng cổng.
    pub fn q_rows(&self) -> usize {
        self.n_q * self.head_dim * if self.attn_gate { 2 } else { 1 }
    }

    pub fn qkv_dim(&self) -> usize {
        self.n_qk * self.ssm_d * 2 + self.n_v * self.ssm_d
    }

    pub fn z_dim(&self) -> usize {
        self.n_v * self.ssm_d
    }

    /// Model chạy được chuỗi dài (`exp/long.rs`): mỗi token chỉ nhìn các khối do indexer chọn.
    pub(crate) fn long_shape(&self) -> bool {
        let compress = self.compress.iter().copied().max().unwrap_or(0);
        (self.n_q, self.n_kv, self.head_dim, self.hidden) == (16, 2, 256, 2048)
            && (self.indexer_dim, self.indexer_heads) == (128, 4)
            && compress > 1
    }

    /// RAM của trạng thái khi chuỗi dài `ctx`. `gpu`: chạy có card, chuỗi dài giữ K/V 8 bit.
    pub fn state_bytes(&self, ctx: u64, gpu: bool) -> u64 {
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
        // K, V và bản K xếp làn (`ExpState::k_lanes`), cùng khoá indexer.
        let short = |ctx: u64| {
            let row = self.n_kv as u64 * self.head_dim as u64 * 3 + self.indexer_dim as u64;
            attn * row * ctx * 4
        };
        let kv = if gpu && ctx > LONG_MIN as u64 && self.long_shape() {
            let compress = self.compress.iter().copied().max().unwrap_or(1).max(1) as u64;
            // Khoá khối: 128 byte và một hệ số cho mỗi `compress` vị trí.
            let row = (KV_ROW + 4 * KV_HEADS) as u64 + (LANE_BYTES / LANE + 4) as u64 / compress;
            let long = |ctx: u64| attn * row * ctx;
            // Lúc chuyển từ dạng ngắn, hai dạng cùng nằm trong RAM.
            long(ctx).max(short(LONG_MIN as u64) + long(LONG_MIN as u64))
        } else {
            short(ctx)
        };
        ssm + ple + kv
    }

    pub fn load(index: &GgufIndex) -> Result<Self, String> {
        let spec = index.spec();
        let name = spec
            .name
            .as_deref()
            .ok_or_else(|| "thiếu general.architecture".to_string())?;
        match llmk_core::Arch::from_name(name) {
            Some(llmk_core::Arch::Qwen35Moe) => qwen35::load(index),
            Some(llmk_core::Arch::Qwen3Moe) => qwen3::load(index),
            Some(arch) if arch.dense() => dense::load(index, arch.name()),
            Some(llmk_core::Arch::Qwen4Exp) => Self::load_qwen4(index),
            _ => Err(format!(
                "architecture {name}, cần qwen4exp, qwen35moe, qwen3moe, qwen3 hoặc llama"
            )),
        }
    }

    fn load_qwen4(index: &GgufIndex) -> Result<Self, String> {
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
            residual: Residual::Hc,
            delta_gate: Gate::Sigmoid,
            router: super::ffn::RouterSpec::softmax_norm(),
            attn_gate: true,
            shared: true,
            qk_norm: true,
            rope_pairs: false,
            rope_freqs: Vec::new(),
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
            check_ffn(index, self, layer)?;
            if self.recurrent[layer] {
                expect(index, &p("attn_qkv_gate.weight"), &[h, qkv + z], Kind::Mat)?;
                expect(
                    index,
                    &p("ssm_beta_alpha.weight"),
                    &[h, self.n_v as u64 * 2],
                    Kind::Mat,
                )?;
                check_ssm(index, self, layer)?;
            } else {
                check_attn(index, self, layer)?;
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

/// Phần DeltaNet sau chiếu vào: `ssm_a`, bias dt, conv, norm và chiếu ra.
fn check_ssm(index: &GgufIndex, cfg: &ExpConfig, layer: usize) -> Result<(), String> {
    let h = cfg.hidden as u64;
    let qkv = cfg.qkv_dim() as u64;
    let z = cfg.z_dim() as u64;
    let p = |rest: &str| format!("blk.{layer}.{rest}");
    expect(index, &p("ssm_a"), &[cfg.n_v as u64], Kind::F32)?;
    expect(index, &p("ssm_dt.bias"), &[cfg.n_v as u64], Kind::F32)?;
    expect(
        index,
        &p("ssm_conv1d.weight"),
        &[cfg.ssm_k as u64, qkv],
        Kind::Conv,
    )?;
    expect(index, &p("ssm_norm.weight"), &[cfg.ssm_d as u64], Kind::F32)?;
    expect(index, &p("ssm_out.weight"), &[z, h], Kind::Mat)?;
    Ok(())
}

/// Router, shared expert (nếu model có) và expert trượt của một lớp: chung cho mọi kiến trúc.
fn check_ffn(index: &GgufIndex, cfg: &ExpConfig, layer: usize) -> Result<(), String> {
    let h = cfg.hidden as u64;
    let p = |rest: &str| format!("blk.{layer}.{rest}");
    expect(
        index,
        &p("ffn_gate_inp.weight"),
        &[h, cfg.experts as u64],
        Kind::Mat,
    )?;
    if cfg.shared {
        let ffn = cfg.ffn as u64;
        expect(index, &p("ffn_gate_inp_shexp.weight"), &[h], Kind::F32)?;
        expect(index, &p("ffn_gate_shexp.weight"), &[h, ffn], Kind::Mat)?;
        expect(index, &p("ffn_up_shexp.weight"), &[h, ffn], Kind::Mat)?;
        expect(index, &p("ffn_down_shexp.weight"), &[ffn, h], Kind::Mat)?;
    }
    expect(
        index,
        &p("ffn_gate_exps.weight"),
        &[h, cfg.ffn as u64, cfg.experts as u64],
        Kind::Mat,
    )?;
    expect(
        index,
        &p("ffn_up_exps.weight"),
        &[h, cfg.ffn as u64, cfg.experts as u64],
        Kind::Mat,
    )?;
    expect(
        index,
        &p("ffn_down_exps.weight"),
        &[cfg.ffn as u64, h, cfg.experts as u64],
        Kind::Mat,
    )?;
    Ok(())
}

/// q (kèm cổng nếu có), k, v, norm q/k và output của một lớp attention đầy đủ.
fn check_attn(index: &GgufIndex, cfg: &ExpConfig, layer: usize) -> Result<(), String> {
    let h = cfg.hidden as u64;
    let p = |rest: &str| format!("blk.{layer}.{rest}");
    expect(
        index,
        &p("attn_q.weight"),
        &[h, cfg.q_rows() as u64],
        Kind::Mat,
    )?;
    expect(
        index,
        &p("attn_k.weight"),
        &[h, cfg.n_kv as u64 * cfg.head_dim as u64],
        Kind::Mat,
    )?;
    expect(
        index,
        &p("attn_v.weight"),
        &[h, cfg.n_kv as u64 * cfg.head_dim as u64],
        Kind::Mat,
    )?;
    if cfg.qk_norm {
        for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
            expect(index, &p(name), &[cfg.head_dim as u64], Kind::F32)?;
        }
    }
    expect(
        index,
        &p("attn_output.weight"),
        &[cfg.n_q as u64 * cfg.head_dim as u64, h],
        Kind::Mat,
    )?;
    Ok(())
}

/// Byte K/V (FP16) trên card của một vị trí ở mọi lớp model FFN thường; 0 với model khác, kể cả khi
/// attention tính trên CPU.
pub(crate) fn dense_kv_row(index: &GgufIndex) -> u64 {
    match ExpConfig::load(index) {
        Ok(cfg) if cfg.dense() => {
            let heads = (cfg.n_q, cfg.n_kv, cfg.head_dim);
            let shape = crate::gpu::FullShape::of(heads, cfg.hidden, cfg.rope_pairs);
            shape.map_or(0, |_| cfg.n_layers * cfg.n_kv * cfg.head_dim * 4) as u64
        }
        _ => 0,
    }
}

/// Byte trạng thái để dành khi mở model, ít nhất cho 4.096 token. Phép tự chọn RAM và
/// `GreedyDecoder::open_mode` phải cùng hỏi ở đây: lệch nhau thì mức RAM đã chọn không đủ nạp hết.
pub fn runtime_state_bytes(index: &GgufIndex, ctx: u64, gpu: bool) -> u64 {
    const LEAST: u64 = 4096;
    ExpConfig::load(index)
        .map(|cfg| cfg.state_bytes(ctx.max(LEAST), gpu))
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
mod tests;
