//! Trọng số CPU và GPU phân giải khi mở model. Không lưu con trỏ device.

use llmk_core::{ResidentId, Session};
use llmk_cpu::GemvDType;

use super::ExpError;
use super::config::ExpConfig;
use super::plan::{AttentionPlan, ExecutionPlan};
use super::ple::PleWeights;
use super::tensor::{Matrix, dtype_named, f32_named};

/// Ba ma trận của một lần `HC_MIX`.
pub struct HcWeights {
    pub norm: ResidentId,
    pub norm_f32: Vec<f32>,
    pub down: Matrix,
    pub up: Matrix,
}

pub struct DeltaWeights {
    pub device: bool,
    pub dense: bool,
    pub qkv: Matrix,
    pub beta: Matrix,
    pub proj: Matrix,
    pub conv: Vec<f32>,
    pub norm: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub dt: Vec<f32>,
}

pub struct AttnWeights {
    /// q, k, v, khoá indexer: cùng đọc `x`, gộp một lần đợi card.
    pub proj: [Matrix; 4],
    pub out: Matrix,
    pub q_norm: ResidentId,
    pub k_norm: ResidentId,
    pub q_norm_f32: Vec<f32>,
    pub k_norm_f32: Vec<f32>,
    pub indexer: Option<Indexer>,
    pub plan: AttentionPlan,
}

pub struct Indexer {
    pub q: Matrix,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

impl AttnWeights {
    pub fn indexer(&self) -> Result<&Indexer, ExpError> {
        self.indexer
            .as_ref()
            .ok_or_else(|| ExpError::Layout("thiếu indexer sparse".into()))
    }
}

pub enum BlockWeights {
    Delta(DeltaWeights),
    Attn(AttnWeights),
}

pub struct FfnWeights {
    pub router: Matrix,
    pub gpu_route: bool,
    pub shared: [Matrix; 3],
    /// `ffn_gate_inp_shexp`: cổng sigmoid của shared expert.
    pub shared_gate: Vec<f32>,
    pub types: [GemvDType; 3],
    pub part_lens: Vec<usize>,
}

pub struct LayerWeights {
    pub ple: Option<PleWeights>,
    pub hc_attn: HcWeights,
    pub block: BlockWeights,
    pub hc_ffn: HcWeights,
    pub ffn: FfnWeights,
}

pub struct Weights {
    pub layers: Vec<LayerWeights>,
    pub head: HcWeights,
}

impl Weights {
    pub fn load(
        session: &Session,
        cfg: &ExpConfig,
        plan: &ExecutionPlan,
    ) -> Result<Self, ExpError> {
        let id = |name: String| Matrix::load(session, &name);
        let hc = |layer: usize, kind: &str| -> Result<HcWeights, ExpError> {
            Ok(HcWeights {
                norm: session.resident_id(&format!("blk.{layer}.hc_{kind}_norm.weight"))?,
                norm_f32: f32_named(session, &format!("blk.{layer}.hc_{kind}_norm.weight"))?,
                down: id(format!("blk.{layer}.hc_{kind}_down_inject.weight"))?,
                up: id(format!("blk.{layer}.hc_{kind}_up.weight"))?,
            })
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let block = if cfg.recurrent[layer] {
                let norm = f32_named(session, &format!("blk.{layer}.ssm_norm.weight"))?;
                let ssm_a = f32_named(session, &format!("blk.{layer}.ssm_a"))?;
                let dt = f32_named(session, &format!("blk.{layer}.ssm_dt.bias"))?;
                let qkv = id(format!("blk.{layer}.attn_qkv_gate.weight"))?;
                let beta = id(format!("blk.{layer}.ssm_beta_alpha.weight"))?;
                let proj = id(format!("blk.{layer}.ssm_out.weight"))?;
                BlockWeights::Delta(DeltaWeights {
                    dense: plan.dense_delta(cfg, [qkv.ty, beta.ty, proj.ty]),
                    device: plan.gpu
                        && cfg.ssm_d == 128
                        && cfg.ssm_k > 0
                        && cfg.n_qk > 0
                        && norm.len() == cfg.ssm_d
                        && ssm_a.len() == cfg.n_v
                        && dt.len() == cfg.n_v,
                    qkv,
                    beta,
                    proj,
                    conv: f32_named(session, &format!("blk.{layer}.ssm_conv1d.weight"))?,
                    norm,
                    ssm_a,
                    dt,
                })
            } else {
                let attention = plan.attention(cfg, layer);
                let indexer = if attention.compress > 1 {
                    Some(Indexer {
                        q: id(format!("blk.{layer}.indexer.q_proj.weight"))?,
                        q_norm: f32_named(session, &format!("blk.{layer}.indexer.q_norm.weight"))?,
                        k_norm: f32_named(session, &format!("blk.{layer}.indexer.k_norm.weight"))?,
                    })
                } else {
                    None
                };
                BlockWeights::Attn(AttnWeights {
                    plan: attention,
                    indexer,
                    q_norm: session.resident_id(&format!("blk.{layer}.attn_q_norm.weight"))?,
                    k_norm: session.resident_id(&format!("blk.{layer}.attn_k_norm.weight"))?,
                    q_norm_f32: f32_named(session, &format!("blk.{layer}.attn_q_norm.weight"))?,
                    k_norm_f32: f32_named(session, &format!("blk.{layer}.attn_k_norm.weight"))?,
                    proj: [
                        id(format!("blk.{layer}.attn_q.weight"))?,
                        id(format!("blk.{layer}.attn_k.weight"))?,
                        id(format!("blk.{layer}.attn_v.weight"))?,
                        id(format!("blk.{layer}.indexer.k_proj.weight"))?,
                    ],
                    out: id(format!("blk.{layer}.attn_output.weight"))?,
                })
            };
            let types = [
                dtype_named(session, &format!("blk.{layer}.ffn_gate_exps.weight"))?,
                dtype_named(session, &format!("blk.{layer}.ffn_up_exps.weight"))?,
                dtype_named(session, &format!("blk.{layer}.ffn_down_exps.weight"))?,
            ];
            let ffn = FfnWeights {
                gpu_route: plan.gpu_route && super::plan::batched_experts(types),
                router: id(format!("blk.{layer}.ffn_gate_inp.weight"))?,
                shared: [
                    id(format!("blk.{layer}.ffn_gate_shexp.weight"))?,
                    id(format!("blk.{layer}.ffn_up_shexp.weight"))?,
                    id(format!("blk.{layer}.ffn_down_shexp.weight"))?,
                ],
                shared_gate: f32_named(session, &format!("blk.{layer}.ffn_gate_inp_shexp.weight"))?,
                types,
                part_lens: session.catalog()?.part_byte_lens(layer as u32)?,
            };
            layers.push(LayerWeights {
                ple: cfg
                    .ple_layers
                    .iter()
                    .position(|&i| i == layer)
                    .map(|slot| PleWeights::load(session, layer, slot))
                    .transpose()?,
                hc_attn: hc(layer, "attn")?,
                block,
                hc_ffn: hc(layer, "ffn")?,
                ffn,
            });
        }
        let head = HcWeights {
            norm: session.resident_id("output_hc_norm.weight")?,
            norm_f32: f32_named(session, "output_hc_norm.weight")?,
            down: id("output_hc_down.weight".into())?,
            up: id("output_hc_up.weight".into())?,
        };
        Ok(Self { layers, head })
    }
}
