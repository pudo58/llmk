//! Trọng số của từng lớp, tra tên một lần ở token đầu (L5).
//!
//! Đường GPU (`ExpModel::step_dev`) đọc tensor qua `ResidentId` thay vì `format!` tên
//! rồi băm vào HotPool mỗi lớp mỗi token. Vector f32 nhỏ (conv, norm, `ssm_a`, `dt`,
//! cổng shared expert) được giải một lần và giữ địa chỉ cố định, nên runtime GPU ghim
//! được chúng lên card. Đường CPU vẫn tra theo tên như cũ.

use llmk_core::{ResidentId, Session};
use llmk_cpu::GemvDType;

use super::ExpError;
use super::config::ExpConfig;
use super::tensor::{dtype_named, f32_named};

/// Ba ma trận của một lần `HC_MIX`.
pub struct HcWeights {
    pub norm: ResidentId,
    pub down: ResidentId,
    pub up: ResidentId,
}

pub struct DeltaWeights {
    pub qkv: ResidentId,
    pub beta: ResidentId,
    pub proj: ResidentId,
    pub conv: Vec<f32>,
    pub norm: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub dt: Vec<f32>,
}

pub struct AttnWeights {
    /// q, k, v, khoá indexer: cùng đọc `x`, gộp một lần đợi card.
    pub proj: [ResidentId; 4],
    pub out: ResidentId,
}

pub enum BlockWeights {
    Delta(DeltaWeights),
    Attn(AttnWeights),
}

pub struct FfnWeights {
    pub router: ResidentId,
    pub shared: [ResidentId; 3],
    /// `ffn_gate_inp_shexp`: cổng sigmoid của shared expert.
    pub shared_gate: Vec<f32>,
    pub types: [GemvDType; 3],
    pub part_lens: Vec<usize>,
}

pub struct LayerWeights {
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
    pub fn load(session: &Session, cfg: &ExpConfig) -> Result<Self, ExpError> {
        let id = |name: String| session.resident_id(&name).map_err(ExpError::from);
        let hc = |layer: usize, kind: &str| -> Result<HcWeights, ExpError> {
            Ok(HcWeights {
                norm: id(format!("blk.{layer}.hc_{kind}_norm.weight"))?,
                down: id(format!("blk.{layer}.hc_{kind}_down_inject.weight"))?,
                up: id(format!("blk.{layer}.hc_{kind}_up.weight"))?,
            })
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let block = if cfg.recurrent[layer] {
                BlockWeights::Delta(DeltaWeights {
                    qkv: id(format!("blk.{layer}.attn_qkv_gate.weight"))?,
                    beta: id(format!("blk.{layer}.ssm_beta_alpha.weight"))?,
                    proj: id(format!("blk.{layer}.ssm_out.weight"))?,
                    conv: f32_named(session, &format!("blk.{layer}.ssm_conv1d.weight"))?,
                    norm: f32_named(session, &format!("blk.{layer}.ssm_norm.weight"))?,
                    ssm_a: f32_named(session, &format!("blk.{layer}.ssm_a"))?,
                    dt: f32_named(session, &format!("blk.{layer}.ssm_dt.bias"))?,
                })
            } else {
                BlockWeights::Attn(AttnWeights {
                    proj: [
                        id(format!("blk.{layer}.attn_q.weight"))?,
                        id(format!("blk.{layer}.attn_k.weight"))?,
                        id(format!("blk.{layer}.attn_v.weight"))?,
                        id(format!("blk.{layer}.indexer.k_proj.weight"))?,
                    ],
                    out: id(format!("blk.{layer}.attn_output.weight"))?,
                })
            };
            let ffn = FfnWeights {
                router: id(format!("blk.{layer}.ffn_gate_inp.weight"))?,
                shared: [
                    id(format!("blk.{layer}.ffn_gate_shexp.weight"))?,
                    id(format!("blk.{layer}.ffn_up_shexp.weight"))?,
                    id(format!("blk.{layer}.ffn_down_shexp.weight"))?,
                ],
                shared_gate: f32_named(session, &format!("blk.{layer}.ffn_gate_inp_shexp.weight"))?,
                types: [
                    dtype_named(session, &format!("blk.{layer}.ffn_gate_exps.weight"))?,
                    dtype_named(session, &format!("blk.{layer}.ffn_up_exps.weight"))?,
                    dtype_named(session, &format!("blk.{layer}.ffn_down_exps.weight"))?,
                ],
                part_lens: session.catalog()?.part_byte_lens(layer as u32)?,
            };
            layers.push(LayerWeights {
                hc_attn: hc(layer, "attn")?,
                block,
                hc_ffn: hc(layer, "ffn")?,
                ffn,
            });
        }
        let head = HcWeights {
            norm: id("output_hc_norm.weight".into())?,
            down: id("output_hc_down.weight".into())?,
            up: id("output_hc_up.weight".into())?,
        };
        Ok(Self { layers, head })
    }
}
