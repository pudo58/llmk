//! Quyết định cố định theo model. Vị trí, độ dài lô, cache và con trỏ device thuộc runtime.
use super::config::ExpConfig;
use super::weights::{BlockWeights, Weights};
use super::{deltanet, ffn};
use crate::gpu::{ATTN_MAX_POS, DenseOptions};
pub use llmk_consts::decoder::exp::plan::HC_MMA_DEFAULT;
use llmk_consts::decoder::gpu::drv::attn::ATTN_SPLIT_MAX;

mod flags;
pub use flags::Prefill;
use flags::{Toggles, batch_flags};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum AttentionKernel {
    HostDense,
    HostSparse,
    Dense,
    Gather,
    Direct,
    Pipeline,
}

impl AttentionKernel {
    fn sparse(enabled: bool, direct_shape: bool, g2: u8) -> Self {
        match (enabled, direct_shape, g2) {
            (false, _, _) => Self::HostSparse,
            (_, false, _) | (_, _, 0) => Self::Gather,
            (_, _, 1) => Self::Direct,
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
}

impl AttentionPlan {
    pub fn select(&self, n: usize, precomputed: bool) -> AttentionKernel {
        use AttentionKernel::*;
        if self.compress > 1 && n > self.topk {
            return match self.sparse {
                Pipeline | Direct if precomputed => Gather,
                kernel => kernel,
            };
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

pub(crate) fn hc_mma_mode_from(parsed: Option<u8>) -> u8 {
    parsed.filter(|&v| v <= 8).unwrap_or(HC_MMA_DEFAULT)
}

pub struct ExecutionPlan {
    pub gpu: bool,
    attention: bool,
    sparse: bool,
    g2: u8,
    pub gpu_route: bool,
    pub prefill: Prefill,
    pub verify_chunk: bool,
    pub hc_batch: bool,
    pub hc_mma: u8,
    pub idx_batch: bool,
    pub ple_batch: bool,
    pub delta_batch: bool,
    pub route_batch: bool,
    pub combine_batch: bool,
    pub dense: DenseOptions,
    pub bytes: Workspace,
}

impl ExecutionPlan {
    pub fn load(cfg: &ExpConfig, gpu: bool) -> Self {
        let f = batch_flags(gpu, ffn::router_shape8(cfg), Toggles::read());
        Self {
            gpu,
            gpu_route: f.gpu_route,
            prefill: f.prefill,
            verify_chunk: f.verify_chunk,
            hc_batch: f.hc_batch,
            hc_mma: f.hc_mma,
            attention: gpu && llmk_env::GPU_ATTN.on(),
            sparse: llmk_env::GPU_ATTN_SPARSE.on(),
            g2: llmk_env::GPU_G2.parse().unwrap_or(2),
            idx_batch: f.idx_batch,
            ple_batch: f.ple_batch,
            delta_batch: f.delta_batch,
            route_batch: f.route_batch,
            combine_batch: f.combine_batch,
            dense: DenseOptions::load(),
            bytes: Workspace {
                residual: cfg.hc * cfg.hidden * 4,
                hidden: cfg.hidden * 4,
                delta: (cfg.hidden + cfg.n_v * 2 + cfg.hc.next_multiple_of(4)) * 4,
                hc_mix: (cfg.hc + cfg.hidden) * 4,
            },
        }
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
        self.delta_batch
            && self.hc_batch
            && self.dense.stage > 0
            && shape == crate::gpu::DENSE_DELTA_SHAPE
            // Q8_0 (`qwen35moe`) giữ byte Q8_0 trên card, `expand_dense` giải ra FP16.
            && types.iter().all(|ty| matches!(ty, Q4K | Q6K | Q8_0))
    }

    pub fn attention(&self, cfg: &ExpConfig, layer: usize) -> AttentionPlan {
        let compress = cfg.compress.get(layer).copied().unwrap_or(0).max(0) as usize;
        let dense = self.attention && cfg.head_dim == 256;
        let special = (
            cfg.n_q,
            cfg.n_kv,
            cfg.head_dim,
            cfg.indexer_dim,
            cfg.indexer_heads,
            cfg.indexer_topk,
        ) == (16, 2, 256, 128, 4, 2048)
            && compress <= 256;
        let sparse = AttentionKernel::sparse(dense && self.sparse, special, self.g2);
        let full = cfg.indexer_dim == 0
            && compress <= 1
            && (cfg.n_q, cfg.n_kv, cfg.head_dim) == (16, 2, 256);
        AttentionPlan {
            compress,
            topk: cfg.indexer_topk,
            dense,
            batch: self.idx_batch
                && self.dense.stage >= 5
                && dense
                && (special || full)
                && cfg.hidden == 2048,
            sparse,
            full,
        }
    }

    pub fn report(&self, weights: &Weights) {
        let b = &self.bytes;
        eprintln!(
            "LLMK_PLAN gpu={} prefill_batch={} stage={} window={} wide={} hc_batch={} hc_mma={} idx_batch={} route_batch={} combine_batch={} g2={} verify=unsupported",
            self.gpu,
            self.prefill != Prefill::Off,
            self.dense.stage,
            self.dense.window,
            self.dense.wide,
            self.hc_batch,
            self.hc_mma,
            self.idx_batch,
            self.route_batch,
            self.combine_batch,
            self.g2
        );
        match self.prefill {
            Prefill::HostToken => eprintln!("LLMK_PLAN prefill_schedule=host_token ffn=step_dev"),
            Prefill::HostRows => eprintln!(
                "LLMK_PLAN prefill_schedule=host_rows ffn=router_rows+host_pick+miss>step_dev"
            ),
            Prefill::Off | Prefill::Fixed => {}
        }
        eprintln!(
            "LLMK_PLAN bytes_per_token residual={} hidden={} prefill_delta={} prefill_hc_mix={}",
            b.residual, b.hidden, b.delta, b.hc_mix
        );
        if self.gpu {
            eprintln!(
                "LLMK_PLAN Dense=attn_dec|attn_part+attn_merge>HostDense Gather=attn_gather+Dense>HostSparse Direct=part_rows+merge_rows>HostSparse Pipeline=pick+Direct>HostSparse precomputed=Gather"
            );
        }
        for (i, l) in weights.layers.iter().enumerate() {
            let (prefill, decode, ty) = match &l.block {
                BlockWeights::Delta(w) => (
                    if !self.delta_batch || !w.device {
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
            } else if self.ple_batch {
                "gemm>gemv"
            } else {
                "gemv"
            };
            let moe = if l.ffn.gpu_route {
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
        assert_eq!(sparse(false, true, 2), HostSparse);
        assert_eq!(sparse(true, false, 2), Gather);
        assert_eq!(sparse(true, true, 0), Gather);
        assert_eq!(sparse(true, true, 1), Direct);
        assert_eq!(sparse(true, true, 2), Pipeline);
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
        };
        assert_eq!(plan.select(2048, false), Dense);
        assert_eq!(plan.select(2049, false), Pipeline);
        assert_eq!(plan.select(2049, true), Gather);
        assert!(plan.batch_allowed(2049));
        plan.sparse = Direct;
        assert_eq!(plan.select(2049, true), Gather);
        assert_eq!(plan.select(2049, false), Direct);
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
    fn hc_mma_mode_defaults_to_five_and_matches_registry() {
        assert_eq!(super::HC_MMA_DEFAULT, 5);
        assert_eq!(super::hc_mma_mode_from(None), 5);
        assert_eq!(super::hc_mma_mode_from(Some(0)), 0);
        assert_eq!(super::hc_mma_mode_from(Some(1)), 1);
        assert_eq!(super::hc_mma_mode_from(Some(2)), 2);
        assert_eq!(super::hc_mma_mode_from(Some(3)), 3);
        assert_eq!(super::hc_mma_mode_from(Some(4)), 4);
        assert_eq!(super::hc_mma_mode_from(Some(5)), 5);
        assert_eq!(super::hc_mma_mode_from(Some(6)), 6);
        assert_eq!(super::hc_mma_mode_from(Some(7)), 7);
        assert_eq!(super::hc_mma_mode_from(Some(8)), 8);
        assert_eq!(super::hc_mma_mode_from(Some(9)), 5);
        assert_eq!(
            llmk_env::GPU_HC_MMA.default.parse::<u8>().ok(),
            Some(super::hc_mma_mode_from(None))
        );
    }
}
