//! Trọng số CPU và GPU phân giải khi mở model. Không lưu con trỏ device.

use llmk_core::{ResidentId, Session};
use llmk_cpu::GemvDType;

use super::ExpError;
use super::config::ExpConfig;
use super::plan::{AttentionPlan, ExecutionPlan};
use super::ple::PleWeights;
use super::tensor::{Matrix, dtype_named, f32_named, gemv_many};

/// Ba ma trận của một lần `HC_MIX`. `mix` trống (model một luồng như `qwen35moe`): chỉ còn
/// RMSNorm với `norm`, inject bằng 0 nên gain `2·sigmoid(0) = 1` và combine là phép cộng.
pub struct HcWeights {
    pub norm: ResidentId,
    pub norm_f32: Vec<f32>,
    /// `down` (kèm hàng inject) rồi `up`.
    pub mix: Option<[Matrix; 2]>,
}

impl HcWeights {
    /// RMSNorm một luồng bằng tensor `name`, không trộn.
    fn plain(session: &Session, name: &str) -> Result<Self, ExpError> {
        Ok(Self {
            norm: session.resident_id(name)?,
            norm_f32: f32_named(session, name)?,
            mix: None,
        })
    }

    /// Byte của `down`; rỗng khi không trộn.
    pub fn down<'a>(&self, session: &'a Session) -> &'a [u8] {
        self.mix.map_or(&[], |[down, _]| down.bytes(session))
    }

    /// Byte của `up`; rỗng khi không trộn.
    pub fn up<'a>(&self, session: &'a Session) -> &'a [u8] {
        self.mix.map_or(&[], |[_, up]| up.bytes(session))
    }
}

pub struct DeltaWeights {
    pub device: bool,
    pub dense: bool,
    /// `qkv` rồi `z` khi `gate` trống (gộp); không thì chỉ `qkv`, `z` nằm ở `gate`.
    pub qkv: Matrix,
    pub gate: Option<Matrix>,
    /// `beta` rồi `alpha` khi `alpha` trống (gộp); không thì chỉ `beta`.
    pub beta: Matrix,
    pub alpha: Option<Matrix>,
    pub proj: Matrix,
    pub conv: Vec<f32>,
    pub norm: Vec<f32>,
    pub ssm_a: Vec<f32>,
    pub dt: Vec<f32>,
}

impl DeltaWeights {
    /// Chiếu vào của DeltaNet: `qkvz = [q k v | z]`, `ba = [beta | alpha]`, từ tensor gộp hoặc
    /// tách rời (`gate`, `alpha`).
    pub fn project(
        &self,
        session: &Session,
        x: &[f32],
        qkvz: &mut [f32],
        ba: &mut [f32],
        qkv_dim: usize,
    ) -> Result<(), ExpError> {
        match self.gate {
            Some(gate) => {
                let (qkv, z) = qkvz.split_at_mut(qkv_dim);
                gemv_many(session, &[self.qkv, gate], x, &mut [qkv, z])?;
            }
            None => self.qkv.gemv(session, x, qkvz)?,
        }
        match self.alpha {
            Some(alpha) => {
                let (beta, a) = ba.split_at_mut(ba.len() / 2);
                gemv_many(session, &[self.beta, alpha], x, &mut [beta, a])?;
            }
            None => self.beta.gemv(session, x, ba)?,
        }
        Ok(())
    }
}

pub struct AttnWeights {
    /// q (kèm cổng khi `attn_gate`), k, v: cùng đọc `x`, gộp một lần đợi card.
    pub proj: [Matrix; 3],
    /// Khoá indexer, cũng đọc `x`. Trống ở model không có indexer.
    pub idx_k: Option<Matrix>,
    pub out: Matrix,
    /// Trống khi model không chuẩn hoá q/k.
    pub qk_norm: Option<[ResidentId; 2]>,
    pub q_norm_f32: Vec<f32>,
    pub k_norm_f32: Vec<f32>,
    /// Bias của q, k, v nối liền; rỗng khi model không có.
    pub bias: Vec<f32>,
    /// `bias` dạng byte cho card, địa chỉ không đổi khi model còn mở.
    pub bias_raw: Vec<u8>,
    pub indexer: Option<Indexer>,
    pub oss: Option<Box<AttnOss>>,
    pub plan: AttentionPlan,
}

/// Phần riêng của attention `gpt-oss`.
pub struct AttnOss {
    /// Điểm của vị trí ảo mỗi head: lấy bớt khối lượng softmax, không góp gì vào đầu ra.
    pub sinks: Vec<f32>,
    pub out_bias: Vec<f32>,
    /// `sinks` rồi `out_bias` dạng byte cho card.
    pub tail: Vec<u8>,
    /// Số vị trí cuối lớp này nhìn. `None`: nhìn tất cả.
    pub window: Option<usize>,
}

pub struct Indexer {
    pub q: Matrix,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

impl AttnWeights {
    /// Byte norm q, k, hoặc bias rồi `AttnOss::tail` khi model cộng bias; rỗng khi model không có cả hai.
    pub fn norms<'a>(&'a self, session: &'a Session) -> [&'a [u8]; 2] {
        if !self.bias.is_empty() {
            let tail = self.oss.as_ref().map_or(&[][..], |oss| &oss.tail);
            return [&self.bias_raw, tail];
        }
        self.qk_norm
            .map_or([&[]; 2], |ids| ids.map(|id| session.resident(id)))
    }

    /// q, k, v và khoá indexer theo thứ tự các đường card dùng.
    pub fn proj4(&self) -> Result<[Matrix; 4], ExpError> {
        let [q, k, v] = self.proj;
        let idx = self.idx_k.ok_or_else(|| {
            ExpError::Layout(llmk_env::tr!("thiếu khoá indexer", "missing indexer key").into())
        })?;
        Ok([q, k, v, idx])
    }

    pub fn indexer(&self) -> Result<&Indexer, ExpError> {
        self.indexer.as_ref().ok_or_else(|| {
            ExpError::Layout(llmk_env::tr!("thiếu indexer sparse", "missing sparse indexer").into())
        })
    }
}

pub enum BlockWeights {
    Delta(DeltaWeights),
    Attn(AttnWeights),
}

impl BlockWeights {
    /// Bias cộng vào đầu ra của khối (`gpt-oss`); `host_step` đã cộng sẵn, đường card thì chưa.
    pub fn out_bias(&self) -> Option<&[f32]> {
        match self {
            Self::Attn(w) => w.oss.as_ref().map(|oss| oss.out_bias.as_slice()),
            Self::Delta(_) => None,
        }
    }
}

pub struct SharedWeights {
    /// Gate, up, down.
    pub mats: [Matrix; 3],
    /// `ffn_gate_inp_shexp`: cổng sigmoid. Rỗng ở FFN thường: hệ số 1.
    pub gate: Vec<f32>,
}

pub struct FfnWeights {
    /// Trống ở FFN thường.
    pub router: Option<Matrix>,
    pub gpu_route: bool,
    /// Trống ở model không có shared expert (`qwen3moe`). FFN thường nằm ở đây, không cổng.
    pub shared: Option<SharedWeights>,
    pub types: [GemvDType; 3],
    pub part_lens: Vec<usize>,
    pub oss: Option<FfnOss>,
}

/// Phần riêng của MoE `gpt-oss`.
pub struct FfnOss {
    pub router_bias: Vec<f32>,
    /// Bias gate, up, down của mọi expert, nối theo ID.
    pub bias: [Vec<f32>; 3],
}

impl FfnOss {
    pub fn expert(&self, id: usize) -> [&[f32]; 3] {
        let experts = self.router_bias.len();
        self.bias.each_ref().map(|all| {
            let width = all.len() / experts;
            &all[id * width..(id + 1) * width]
        })
    }
}

impl FfnWeights {
    /// Byte router; rỗng ở FFN thường, card và CPU đều từ chối ma trận rỗng.
    pub fn router_bytes<'a>(&self, session: &'a Session) -> &'a [u8] {
        self.router.map_or(&[], |m| m.bytes(session))
    }

    /// Shared expert cùng kiểu nén với expert của lớp. Lô tiếp sức nhân cả hai trong một lệnh nên
    /// cần điều này; các đường khác thì không.
    pub fn one_type(&self) -> bool {
        self.shared
            .as_ref()
            .is_none_or(|shared| shared.mats.map(|m| m.ty) == self.types)
    }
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
        if cfg.residual == super::config::Residual::Single {
            return Self::load_plain(session, cfg, plan);
        }
        let id = |name: String| Matrix::load(session, &name);
        let hc = |layer: usize, kind: &str| -> Result<HcWeights, ExpError> {
            Ok(HcWeights {
                norm: session.resident_id(&format!("blk.{layer}.hc_{kind}_norm.weight"))?,
                norm_f32: f32_named(session, &format!("blk.{layer}.hc_{kind}_norm.weight"))?,
                mix: Some([
                    id(format!("blk.{layer}.hc_{kind}_down_inject.weight"))?,
                    id(format!("blk.{layer}.hc_{kind}_up.weight"))?,
                ]),
            })
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            layers.push(LayerWeights {
                ple: cfg
                    .ple_layers
                    .iter()
                    .position(|&i| i == layer)
                    .map(|slot| PleWeights::load(session, layer, slot))
                    .transpose()?,
                hc_attn: hc(layer, "attn")?,
                block: load_block(session, cfg, plan, layer)?,
                hc_ffn: hc(layer, "ffn")?,
                ffn: load_ffn(session, cfg, plan, layer)?,
            });
        }
        let head = HcWeights {
            norm: session.resident_id("output_hc_norm.weight")?,
            norm_f32: f32_named(session, "output_hc_norm.weight")?,
            mix: Some([
                id("output_hc_down.weight".into())?,
                id("output_hc_up.weight".into())?,
            ]),
        };
        Ok(Self { layers, head })
    }

    /// Model một luồng (`qwen35moe`, `qwen3moe`, `qwen3`, `llama`): HC chỉ còn RMSNorm `attn_norm` trước khối,
    /// `post_attention_norm` hoặc `ffn_norm` trước MoE và `output_norm` ở đầu ra; không PLE.
    fn load_plain(
        session: &Session,
        cfg: &ExpConfig,
        plan: &ExecutionPlan,
    ) -> Result<Self, ExpError> {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let name = |rest: &str| format!("blk.{layer}.{rest}");
            let ffn_norm = ["post_attention_norm.weight", "ffn_norm.weight"]
                .map(name)
                .into_iter()
                .find(|name| has(session, name))
                .ok_or_else(|| {
                    ExpError::Layout(llmk_env::text!(
                        "thiếu norm trước MoE lớp {layer}",
                        "missing pre-MoE norm for layer {layer}"
                    ))
                })?;
            layers.push(LayerWeights {
                ple: None,
                hc_attn: HcWeights::plain(session, &name("attn_norm.weight"))?,
                block: load_block(session, cfg, plan, layer)?,
                hc_ffn: HcWeights::plain(session, &ffn_norm)?,
                ffn: load_ffn(session, cfg, plan, layer)?,
            });
        }
        Ok(Self {
            layers,
            head: HcWeights::plain(session, "output_norm.weight")?,
        })
    }
}

fn has(session: &Session, name: &str) -> bool {
    session.index().tensors.iter().any(|t| t.name == name)
}

/// DeltaNet hoặc attention của lớp `layer`. Nhận cả tensor gộp (`attn_qkv_gate`,
/// `ssm_beta_alpha`) lẫn tách rời (`attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`);
/// card đọc bản tách rời như bản gộp vì runtime ghim hai tensor liền nhau.
pub(super) fn load_block(
    session: &Session,
    cfg: &ExpConfig,
    plan: &ExecutionPlan,
    layer: usize,
) -> Result<BlockWeights, ExpError> {
    let id = |name: String| Matrix::load(session, &name);
    let name = |rest: &str| format!("blk.{layer}.{rest}");
    if cfg.recurrent[layer] {
        let norm = f32_named(session, &name("ssm_norm.weight"))?;
        let ssm_a = f32_named(session, &name("ssm_a"))?;
        let dt = f32_named(session, &name("ssm_dt.bias"))?;
        let (qkv, gate, beta, alpha) = if has(session, &name("attn_qkv_gate.weight")) {
            (
                id(name("attn_qkv_gate.weight"))?,
                None,
                id(name("ssm_beta_alpha.weight"))?,
                None,
            )
        } else {
            (
                id(name("attn_qkv.weight"))?,
                Some(id(name("attn_gate.weight"))?),
                id(name("ssm_beta.weight"))?,
                Some(id(name("ssm_alpha.weight"))?),
            )
        };
        let proj = id(name("ssm_out.weight"))?;
        return Ok(BlockWeights::Delta(DeltaWeights {
            // Bản tách rời được ghim trên card thành một ma trận gộp (`JOIN_SUFFIXES`).
            dense: plan.dense_delta(cfg, [qkv.ty, beta.ty, proj.ty]),
            device: plan.gpu
                && cfg.ssm_d == 128
                && cfg.ssm_k > 0
                && cfg.n_qk > 0
                && norm.len() == cfg.ssm_d
                && ssm_a.len() == cfg.n_v
                && dt.len() == cfg.n_v,
            qkv,
            gate,
            beta,
            alpha,
            proj,
            conv: f32_named(session, &name("ssm_conv1d.weight"))?,
            norm,
            ssm_a,
            dt,
        }));
    }
    let attention = plan.attention(cfg, layer);
    let indexer = if attention.compress > 1 {
        Some(Indexer {
            q: id(name("indexer.q_proj.weight"))?,
            q_norm: f32_named(session, &name("indexer.q_norm.weight"))?,
            k_norm: f32_named(session, &name("indexer.k_norm.weight"))?,
        })
    } else {
        None
    };
    let (mut qk_norm, mut q_norm_f32, mut k_norm_f32) = (None, Vec::new(), Vec::new());
    if cfg.qk_norm {
        let [q, k] = ["attn_q_norm.weight", "attn_k_norm.weight"].map(name);
        qk_norm = Some([session.resident_id(&q)?, session.resident_id(&k)?]);
        q_norm_f32 = f32_named(session, &q)?;
        k_norm_f32 = f32_named(session, &k)?;
    }
    let mut bias = Vec::new();
    if cfg.qkv_bias {
        for part in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
            bias.extend(f32_named(session, &name(part))?);
        }
    }
    let raw = |all: &[f32]| -> Vec<u8> { all.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let oss = match &cfg.oss {
        Some(oss) => {
            let sinks = f32_named(session, &name("attn_sinks.weight"))?;
            let out_bias = f32_named(session, &name("attn_output.bias"))?;
            Some(Box::new(AttnOss {
                tail: [raw(&sinks), raw(&out_bias)].concat(),
                sinks,
                out_bias,
                window: oss.window_of(layer),
            }))
        }
        None => None,
    };
    let idx_k = name("indexer.k_proj.weight");
    Ok(BlockWeights::Attn(AttnWeights {
        plan: attention,
        indexer,
        oss,
        qk_norm,
        q_norm_f32,
        k_norm_f32,
        bias_raw: raw(&bias),
        bias,
        proj: [
            id(name("attn_q.weight"))?,
            id(name("attn_k.weight"))?,
            id(name("attn_v.weight"))?,
        ],
        idx_k: has(session, &idx_k).then(|| id(idx_k)).transpose()?,
        out: id(name("attn_output.weight"))?,
    }))
}

/// Router, shared expert và dtype expert trượt của lớp `layer`.
pub(super) fn load_ffn(
    session: &Session,
    cfg: &ExpConfig,
    plan: &ExecutionPlan,
    layer: usize,
) -> Result<FfnWeights, ExpError> {
    let id = |name: String| Matrix::load(session, &name);
    let name = |rest: &str| format!("blk.{layer}.{rest}");
    if cfg.dense() {
        let [gate, up, down] = ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"].map(name);
        let mats = [id(gate)?, id(up)?, id(down)?];
        return Ok(FfnWeights {
            router: None,
            gpu_route: false,
            types: mats.map(|m| m.ty),
            shared: Some(SharedWeights {
                mats,
                gate: Vec::new(),
            }),
            part_lens: Vec::new(),
            oss: None,
        });
    }
    let types = [
        dtype_named(session, &name("ffn_gate_exps.weight"))?,
        dtype_named(session, &name("ffn_up_exps.weight"))?,
        dtype_named(session, &name("ffn_down_exps.weight"))?,
    ];
    let shared = if cfg.shared {
        Some(SharedWeights {
            mats: [
                id(name("ffn_gate_shexp.weight"))?,
                id(name("ffn_up_shexp.weight"))?,
                id(name("ffn_down_shexp.weight"))?,
            ],
            gate: f32_named(session, &name("ffn_gate_inp_shexp.weight"))?,
        })
    } else {
        None
    };
    let oss = match cfg.oss {
        Some(_) => Some(FfnOss {
            router_bias: f32_named(session, &name("ffn_gate_inp.bias"))?,
            bias: [
                f32_named(session, &name("ffn_gate_exps.bias"))?,
                f32_named(session, &name("ffn_up_exps.bias"))?,
                f32_named(session, &name("ffn_down_exps.bias"))?,
            ],
        }),
        None => None,
    };
    Ok(FfnWeights {
        oss,
        gpu_route: plan.card_router() && super::plan::batched_experts(types),
        router: Some(id(name("ffn_gate_inp.weight"))?),
        shared,
        types,
        part_lens: session.catalog()?.part_byte_lens(layer as u32)?,
    })
}
