//! Forward một token của model không HC (`qwen35moe`): residual một luồng, RMSNorm trước khối
//! (`attn_norm`) và trước MoE (`post_attention_norm`), `output_norm` trước LM head.
//! Khối DeltaNet, attention và MoE dùng chung đường host với `qwen4exp`.

use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::plan::ExecutionPlan;
use super::state::ExpState;
use super::tensor::f32_named;
use super::weights::{BlockWeights, FfnWeights, load_block, load_ffn};
use crate::norm::rms_norm;

pub struct PlainLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    block: BlockWeights,
    ffn: FfnWeights,
}

pub struct PlainWeights {
    layers: Vec<PlainLayer>,
    out_norm: Vec<f32>,
}

impl PlainWeights {
    pub fn load(
        session: &Session,
        cfg: &ExpConfig,
        plan: &ExecutionPlan,
    ) -> Result<Self, ExpError> {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let name = |rest: &str| format!("blk.{layer}.{rest}");
            layers.push(PlainLayer {
                attn_norm: f32_named(session, &name("attn_norm.weight"))?,
                ffn_norm: f32_named(session, &name("post_attention_norm.weight"))?,
                block: load_block(session, cfg, plan, layer)?,
                ffn: load_ffn(session, plan, layer)?,
            });
        }
        Ok(Self {
            layers,
            out_norm: f32_named(session, "output_norm.weight")?,
        })
    }

    /// Đưa `state.residual` (đã chứa embedding) qua mọi lớp. Trả hidden đã qua `output_norm`.
    /// Caller thêm token vào `state.tokens` sau lệnh: attention lấy vị trí từ độ dài đó.
    pub fn step(
        &self,
        session: &mut Session,
        cfg: &ExpConfig,
        state: &mut ExpState,
    ) -> Result<Vec<f32>, ExpError> {
        let mut xn = vec![0f32; cfg.hidden];
        for (layer, lw) in self.layers.iter().enumerate() {
            rms_norm(&state.residual, &lw.attn_norm, cfg.eps, &mut xn)?;
            let block = match &lw.block {
                BlockWeights::Delta(w) => {
                    super::deltanet::step(session, cfg, state, layer, w, &xn)?
                }
                BlockWeights::Attn(w) => super::attn::step(session, cfg, state, layer, w, &xn)?,
            };
            add(&mut state.residual, &block);
            rms_norm(&state.residual, &lw.ffn_norm, cfg.eps, &mut xn)?;
            let moe = super::ffn::step(session, cfg, layer, &lw.ffn, &xn)?;
            add(&mut state.residual, &moe);
        }
        let mut out = vec![0f32; cfg.hidden];
        rms_norm(&state.residual, &self.out_norm, cfg.eps, &mut out)?;
        Ok(out)
    }
}

fn add(residual: &mut [f32], block: &[f32]) {
    for (r, b) in residual.iter_mut().zip(block) {
        *r += b;
    }
}
