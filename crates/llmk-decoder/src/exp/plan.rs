//! Quyết định cố định theo model. Vị trí, độ dài lô, cache và con trỏ device thuộc runtime.
use super::config::ExpConfig;
use super::ffn;
use super::weights::{BlockWeights, Weights};
use crate::gpu::ATTN_MAX_POS;
use llmk_consts::decoder::gpu::drv::attn::ATTN_SPLIT_MAX;

/// Lịch prefill theo lô. `Fixed`: router 256/8 trên card (A2, many, M3). `HostRows`: router khác
/// hình dạng; chiếu router cả lô một lần trên card, chọn trên CPU, rồi đi đường expert trượt
/// theo lô. `CardRows`: router 128/8 không shared, chọn trên card (`moe_route_128`), không được thì như
/// `HostRows`. `Dense`: FFN thường cả lô (`dense_lot`). Ba lịch sau: lớp nào card không nhận thì FFN của lớp đó đi từng token (`LayerRun::ffn_tokens`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prefill {
    Off,
    Fixed,
    HostRows,
    CardRows,
    Dense,
}

impl Prefill {
    /// `shape8`: router đúng 256 expert chọn 8 theo luật `softmax_norm`, thứ duy nhất kernel
    /// router trên card nhận. `plain8`: 128 chọn 8, không có shared.
    fn of(gpu: bool, shape8: bool, plain8: bool) -> Self {
        match (gpu, shape8, plain8) {
            (false, ..) => Self::Off,
            (_, true, _) => Self::Fixed,
            (.., true) => Self::CardRows,
            _ => Self::HostRows,
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum AttentionKernel {
    HostDense,
    HostSparse,
    Dense,
    Gather,
    Pipeline,
}

impl AttentionKernel {
    fn sparse(dense: bool, direct_shape: bool) -> Self {
        match (dense, direct_shape) {
            (false, _) => Self::HostSparse,
            (_, false) => Self::Gather,
            _ => Self::Pipeline,
        }
    }
}

pub struct AttentionPlan {
    pub compress: usize,
    topk: usize,
    dense: bool,
    batch: bool,
    sparse: AttentionKernel,
    /// Không có indexer (`qwen35moe`): mọi hàng nhìn cả prefix, lô theo cửa sổ dài tới giới
    /// hạn split-K của `attention_dense`.
    full: bool,
    /// `attn_full.ptx`: head 128 hoặc 64 không cổng, nhìn cả prefix, không giới hạn số vị trí.
    prefix: Option<crate::gpu::FullShape>,
}

impl AttentionPlan {
    pub fn select(&self, n: usize, precomputed: bool) -> AttentionKernel {
        use AttentionKernel::*;
        if self.compress > 1 && n > self.topk {
            return match self.sparse {
                Pipeline if precomputed => Gather,
                kernel => kernel,
            };
        }
        if self.prefix.is_some() {
            return Dense;
        }
        // Attention đầy đủ (không indexer) chia split-K tới `ATTN_SPLIT_MAX` phần, mỗi phần tối
        // đa `ATTN_MAX_POS` vị trí; attention có indexer chỉ tới `ATTN_MAX_POS` (vượt thì sparse).
        let cap = if self.full {
            ATTN_SPLIT_MAX * ATTN_MAX_POS
        } else {
            ATTN_MAX_POS
        };
        if self.dense && n <= cap {
            Dense
        } else {
            HostDense
        }
    }

    /// Lô đi `attn::full_batch`.
    pub fn full_batch(&self) -> bool {
        self.prefix.is_some()
    }

    pub(crate) fn full_shape(&self) -> Option<crate::gpu::FullShape> {
        self.prefix
    }

    /// Lô đi được `attn::host_batch`: đường lùi khi card không có kernel hay không đủ chỗ.
    pub fn host_batch(&self) -> bool {
        !self.dense && !self.batch && self.compress <= 1
    }

    pub fn batch_allowed(&self, end: usize) -> bool {
        self.batch
            && (end <= self.topk
                || (self.compress > 1 && self.sparse != AttentionKernel::HostSparse)
                || (self.full && end <= ATTN_SPLIT_MAX * ATTN_MAX_POS))
    }
}

/// Số byte mỗi token cho từng buffer độc lập, chưa bao gồm scratch nội bộ driver.
pub struct Workspace {
    pub residual: usize,
    pub hidden: usize,
    pub delta: usize,
    pub hc_mix: usize,
}

/// `LLMK_GPU_HC_MMA`: HC theo lô chạy bằng Tensor Core, trừ khi đặt `0` (FP32).
fn hc_mma_from(parsed: Option<u8>) -> bool {
    parsed != Some(0)
}

pub struct ExecutionPlan {
    pub gpu: bool,
    pub prefill: Prefill,
    pub hc_mma: bool,
    /// Số token tối đa mỗi đoạn GEMM trong một lô (`LLMK_GPU_DENSE_WINDOW`).
    pub window: usize,
    pub bytes: Workspace,
}

impl ExecutionPlan {
    pub fn load(cfg: &ExpConfig, gpu: bool) -> Self {
        Self {
            gpu,
            prefill: match gpu && cfg.dense() {
                _ if gpu && cfg.oss.is_some() => Prefill::HostRows,
                true => Prefill::Dense,
                _ => Prefill::of(gpu, ffn::router_shape8(cfg), ffn::router_plain8(cfg)),
            },
            hc_mma: gpu && hc_mma_from(llmk_env::GPU_HC_MMA.parse()),
            window: crate::gpu::dense_window(),
            bytes: Workspace {
                residual: cfg.hc * cfg.hidden * 4,
                hidden: cfg.hidden * 4,
                delta: (cfg.hidden + cfg.n_v * 2 + cfg.hc.next_multiple_of(4)) * 4,
                hc_mix: (cfg.hc + cfg.hidden) * 4,
            },
        }
    }

    /// Số f32 mà K (hoặc V) của một vị trí chiếm trên card: `attn_full.ptx` giữ FP16.
    pub fn kv_words(&self, cfg: &ExpConfig) -> usize {
        let half = (0..cfg.n_layers)
            .find(|&layer| !cfg.recurrent[layer])
            .is_some_and(|layer| self.attention(cfg, layer).full_batch());
        cfg.n_kv * cfg.head_dim / if half { 2 } else { 1 }
    }

    /// Router 256/8 chọn expert trên card. Lượt kiểm nhiều token (D5) chỉ có trên đường này.
    pub fn card_router(&self) -> bool {
        self.prefill == Prefill::Fixed
    }

    /// Lô prefill chọn expert trên card và coi mọi expert là trượt: nạp trước expert lớp kế được.
    pub fn lot_router(&self) -> bool {
        matches!(self.prefill, Prefill::Fixed | Prefill::CardRows)
    }

    /// Mỗi lớp tự xét card và RAM, không được thì FFN của lớp đó đi từng token.
    pub fn layer_fallback(&self) -> bool {
        matches!(
            self.prefill,
            Prefill::HostRows | Prefill::CardRows | Prefill::Dense
        )
    }

    pub fn dense_delta(&self, cfg: &ExpConfig, types: [llmk_cpu::GemvDType; 3]) -> bool {
        use llmk_cpu::GemvDType::{Q4K, Q6K, Q8_0};
        let shape = (
            cfg.n_qk,
            cfg.n_v,
            cfg.qkv_dim(),
            cfg.ssm_k,
            cfg.qkv_dim() + cfg.z_dim(),
            cfg.hidden,
        );
        self.gpu
            && shape == crate::gpu::DENSE_DELTA_SHAPE
            // Q8_0 (`qwen35moe`) giữ byte Q8_0 trên card, `expand_dense` giải ra FP16.
            && types.iter().all(|ty| matches!(ty, Q4K | Q6K | Q8_0))
    }

    pub fn attention(&self, cfg: &ExpConfig, layer: usize) -> AttentionPlan {
        let compress = cfg.compress.get(layer).copied().unwrap_or(0).max(0) as usize;
        let dense = self.gpu && cfg.head_dim == 256 && cfg.attn_gate;
        let special = (
            cfg.n_q,
            cfg.n_kv,
            cfg.head_dim,
            cfg.indexer_dim,
            cfg.indexer_heads,
            cfg.indexer_topk,
        ) == (16, 2, 256, 128, 4, 2048)
            && compress <= 256;
        let sparse = AttentionKernel::sparse(dense, special);
        let full = cfg.indexer_dim == 0
            && compress <= 1
            && (cfg.n_q, cfg.n_kv, cfg.head_dim) == (16, 2, 256);
        let whole = self.gpu && cfg.indexer_dim == 0 && compress <= 1 && !cfg.attn_gate;
        let heads = (cfg.n_q, cfg.n_kv, cfg.head_dim);
        let prefix = match &cfg.oss {
            Some(oss) => crate::gpu::FullShape::with_sinks(heads, cfg.hidden, oss.window_of(layer)),
            None => crate::gpu::FullShape::of(heads, cfg.hidden, cfg.rope_pairs, cfg.qkv_bias),
        };
        let prefix = prefix.filter(|_| whole);
        AttentionPlan {
            compress,
            prefix,
            topk: cfg.indexer_topk,
            dense,
            batch: dense && (special || full) && cfg.hidden == 2048,
            sparse,
            full,
        }
    }

    pub fn report(&self, weights: &Weights) {
        let b = &self.bytes;
        eprintln!(
            "LLMK_PLAN gpu={} prefill={:?} window={} hc_mma={}",
            self.gpu, self.prefill, self.window, self.hc_mma
        );
        eprintln!(
            "LLMK_PLAN bytes_per_token residual={} hidden={} prefill_delta={} prefill_hc_mix={}",
            b.residual, b.hidden, b.delta, b.hc_mix
        );
        if self.gpu {
            eprintln!(
                "LLMK_PLAN Dense=attn_dec|attn_part+attn_merge>HostDense Gather=attn_gather+Dense>HostSparse Pipeline=pick+part_rows+merge_rows>HostSparse precomputed=Gather"
            );
        }
        for (i, l) in weights.layers.iter().enumerate() {
            let (prefill, decode, ty) = match &l.block {
                BlockWeights::Delta(w) => (
                    if !w.device {
                        "token"
                    } else if w.dense {
                        "dense_delta>delta_chunk>token"
                    } else {
                        "delta_chunk>token"
                    },
                    if w.device { "gdn>host" } else { "host_gdn" }.to_owned(),
                    w.qkv.ty,
                ),
                BlockWeights::Attn(w) => (
                    if w.plan.batch {
                        "attention_dense>token"
                    } else if w.plan.full_batch() {
                        "attention_full>attention_host>token"
                    } else if self.gpu && w.plan.host_batch() && w.idx_k.is_none() {
                        "attention_host>token"
                    } else {
                        "token"
                    },
                    format!(
                        "dense={:?} sparse={:?} topk={} compress={}",
                        w.plan.select(1, false),
                        w.plan.select(w.plan.topk.saturating_add(1), false),
                        w.plan.topk,
                        w.plan.compress
                    ),
                    w.proj[0].ty,
                ),
            };
            let ple = if l.ple.is_none() {
                "off"
            } else if self.gpu {
                "gemm>gemv"
            } else {
                "gemv"
            };
            let moe = if l.ffn.router.is_none() {
                "dense"
            } else if l.ffn.gpu_route {
                "moe_route>host_route"
            } else {
                "host_route"
            };
            eprintln!(
                "LLMK_PLAN layer={i} prefill={prefill} ple={ple} decode={decode} proj={ty:?} moe={moe} experts={:?}",
                l.ffn.types
            );
        }
    }
}

/// Kernel theo lô dùng chung dtype gate/up, down chọn độc lập.
pub fn batched_experts([gate, up, down]: [llmk_cpu::GemvDType; 3]) -> bool {
    use llmk_cpu::GemvDType::{Q4K, Q6K};
    gate == up && matches!(gate, Q4K | Q6K) && matches!(down, Q4K | Q6K)
}

#[cfg(test)]
mod tests {
    use super::{AttentionKernel::*, AttentionPlan, batched_experts};
    use llmk_cpu::GemvDType::*;

    #[test]
    fn sparse_kernel_respects_shape_and_policy() {
        let sparse = super::AttentionKernel::sparse;
        assert_eq!(sparse(false, true), HostSparse);
        assert_eq!(sparse(true, false), Gather);
        assert_eq!(sparse(true, true), Pipeline);
    }

    #[test]
    fn sparse_threshold_and_precomputed_indexer() {
        let mut plan = AttentionPlan {
            compress: 4,
            topk: 2048,
            dense: true,
            batch: true,
            sparse: Pipeline,
            full: false,
            prefix: None,
        };
        assert_eq!(plan.select(2048, false), Dense);
        assert_eq!(plan.select(2049, false), Pipeline);
        assert_eq!(plan.select(2049, true), Gather);
        assert!(plan.batch_allowed(2049));
        plan.sparse = HostSparse;
        assert_eq!(plan.select(2049, true), HostSparse);
        assert!(!plan.batch_allowed(2049));
        assert!(plan.batch_allowed(2048));
        plan.compress = 1;
        plan.dense = false;
        assert_eq!(plan.select(2049, false), HostDense);
        // Attention đầy đủ: decode trên card tới 8 × 2048 vị trí bằng split-K.
        plan.dense = true;
        plan.full = true;
        plan.topk = 0;
        assert_eq!(plan.select(2049, false), Dense);
        assert_eq!(plan.select(16384, false), Dense);
        assert_eq!(plan.select(16385, false), HostDense);
        plan.full = false;
        assert_eq!(plan.select(2048, false), Dense);
        assert_eq!(plan.select(2049, false), HostDense);
        plan.prefix = crate::gpu::FullShape::of((16, 8, 128), 1024, false, false);
        assert_eq!(plan.select(100_000, false), Dense);
    }

    #[test]
    fn route_requires_compatible_gate_and_up() {
        assert!(batched_experts([Q4K, Q4K, Q6K]));
        assert!(batched_experts([Q6K, Q6K, Q4K]));
        assert!(!batched_experts([Q4K, Q6K, Q6K]));
        assert!(!batched_experts([F32, F32, Q6K]));
        assert!(!batched_experts([Q4K, Q4K, Q8_0]));
    }

    #[test]
    fn hc_mma_is_on_unless_zero() {
        for on in [None, Some(1), Some(5)] {
            assert!(super::hc_mma_from(on));
        }
        assert!(!super::hc_mma_from(Some(0)));
        assert!(super::hc_mma_from(
            llmk_env::GPU_HC_MMA.default.parse().ok()
        ));
    }

    #[test]
    fn schedule_follows_card_and_router_shape() {
        use super::Prefill;
        assert_eq!(Prefill::of(true, true, false), Prefill::Fixed);
        assert_eq!(Prefill::of(true, false, true), Prefill::CardRows);
        assert_eq!(Prefill::of(true, false, false), Prefill::HostRows);
        assert_eq!(Prefill::of(false, true, false), Prefill::Off);
        assert_eq!(Prefill::of(false, false, true), Prefill::Off);
    }
}
