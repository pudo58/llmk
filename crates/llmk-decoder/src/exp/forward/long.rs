//! Chuỗi dài hơn `LONG_MIN`: đổi cách giữ K/V trước khi chạy tiếp (`exp/long.rs`).

use llmk_consts::decoder::exp::long::LONG_MIN;

use super::super::long::LongState;
use super::super::plan::AttentionKernel;
use super::*;

pub(super) trait LongSteps {
    /// Gọi trước khi chạy thêm `n` token. Trả `true` khi chuỗi đang ở dạng dài.
    fn lengthen(&self, seq: &mut ExpSequence, n: usize) -> Result<bool, ExpError>;

    /// Model và card chạy được chuỗi dài.
    fn can_lengthen(&self, seq: &ExpSequence) -> bool;
}

fn least() -> usize {
    llmk_env::LONG_CTX.parse().unwrap_or(LONG_MIN)
}

impl LongSteps for ExpModel {
    fn can_lengthen(&self, seq: &ExpSequence) -> bool {
        let cfg = &self.cfg;
        let len = seq.state.tokens.len();
        let whole = |rows: &[Vec<f32>], dim| rows.iter().all(|row| row.len() == len * dim);
        cfg.long_shape()
            && whole(&seq.state.idx_k, 128)
            && whole(&seq.state.k_cache, 512)
            && seq.mtp.is_none()
            && crate::gpu::gpu_on()
            && self.weights.layers.iter().all(|lw| match &lw.block {
                BlockWeights::Attn(w) => {
                    let sparse = w.plan.select(cfg.indexer_topk + 1, false);
                    w.idx_k.is_some() && sparse == AttentionKernel::Pipeline
                }
                BlockWeights::Delta(_) => true,
            })
    }

    fn lengthen(&self, seq: &mut ExpSequence, n: usize) -> Result<bool, ExpError> {
        let cfg = &self.cfg;
        if seq.state.long.is_none() {
            if seq.state.tokens.len() + n <= least() || !self.can_lengthen(seq) {
                return Ok(false);
            }
            let mut long = LongState::default();
            for (layer, lw) in self.weights.layers.iter().enumerate() {
                if let (Some(slot), BlockWeights::Attn(w)) = (seq.state.attn_slot[layer], &lw.block)
                {
                    long.slots
                        .push(super::super::attn::lengthen(cfg, &mut seq.state, slot, w)?);
                }
            }
            long.pools.resize_with(long.slots.len(), Default::default);
            seq.state.long = Some(long);
        }
        let (len, compress) = (seq.state.tokens.len(), seq.state.compress);
        if let Some(long) = &mut seq.state.long {
            if !long.holds(len, compress) {
                return Err(ExpError::Layout("K/V của chuỗi dài lệch số token".into()));
            }
            let era = crate::gpu::long_ready(long.slots.len())?
                .ok_or_else(|| ExpError::Layout("chuỗi dài cần card".into()))?;
            if long.era != era {
                long.pools.iter_mut().for_each(|pool| pool.clear());
                long.era = era;
            }
        }
        Ok(true)
    }
}
