//! Chuỗi dài hơn `LONG_MIN`: đổi cách giữ K/V trước khi chạy tiếp (`exp/long.rs`).

use llmk_consts::decoder::decode::{LONG_BATCHES, LONG_GAP};
use llmk_consts::decoder::exp::long::LONG_MIN;
use llmk_consts::decoder::gpu::drv::long::KV_BYTES;

use super::super::long::LongState;
use super::super::plan::AttentionKernel;
use super::*;

pub(crate) trait LongSteps {
    /// Sắp đọc tới token thứ `total` của chuỗi. Trả cỡ lô nên dùng khi lô thường (4.096) quá nhỏ.
    fn plan_read(&self, seq: &mut ExpSequence, total: usize) -> Option<usize>;

    /// Gọi trước khi chạy thêm `n` token. Trả `true` khi chuỗi đang ở dạng dài.
    fn lengthen(&self, seq: &mut ExpSequence, n: usize) -> Result<bool, ExpError>;

    /// Model và card chạy được chuỗi dài.
    fn can_lengthen(&self, seq: &ExpSequence) -> bool;
}

fn least() -> usize {
    llmk_env::LONG_CTX.parse().unwrap_or(LONG_MIN)
}

impl LongSteps for ExpModel {
    fn plan_read(&self, seq: &mut ExpSequence, total: usize) -> Option<usize> {
        seq.expect = total;
        // K/V trên card: chuỗi dài chỉ để một lớp mỗi lúc, chuỗi thường giữ mọi lớp.
        let held = if total <= least() && seq.state.long.is_none() {
            if total <= 2 * LONG_GAP || !self.cfg.long_shape() {
                return None;
            }
            seq.state.k_cache.len()
        } else if seq.state.long.is_none() && !self.can_lengthen(seq) {
            return None;
        } else {
            1
        };
        let card = crate::gpu::mem_stats()?;
        // Hạn mức VRAM chỉ thể hiện ở phần còn trống.
        let room = (card.free + card.live).saturating_sub((total * held * KV_BYTES) as u64);
        let fits = |&&(_, least): &&(usize, u64)| room >= least;
        LONG_BATCHES.iter().find(fits).map(|&(batch, _)| batch)
    }

    fn can_lengthen(&self, seq: &ExpSequence) -> bool {
        let cfg = &self.cfg;
        let len = seq.state.tokens.len();
        let whole = |rows: &[Vec<f32>], dim| rows.iter().all(|row| row.len() == len * dim);
        cfg.long_shape()
            && whole(&seq.state.idx_k, 128)
            && whole(&seq.state.k_cache, 512)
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
            let total = seq.expect.max(seq.state.tokens.len() + n);
            if total <= least() || !self.can_lengthen(seq) {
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
                return Err(ExpError::Layout(
                    llmk_env::tr!(
                        "K/V của chuỗi dài lệch số token",
                        "long sequence K/V token count mismatch"
                    )
                    .into(),
                ));
            }
            // Đọc theo lô thì cấp vùng tạm cho cả prompt một lần, trước khi các vùng khác chiếm chỗ.
            let rows = if n > 1 { seq.expect.max(len + n) } else { 0 };
            let era = crate::gpu::long_ready(long.slots.len(), rows)?.ok_or_else(|| {
                ExpError::Layout(
                    llmk_env::tr!("chuỗi dài cần card", "long sequence needs the card").into(),
                )
            })?;
            if long.era != era {
                long.pools.iter_mut().for_each(|pool| pool.clear());
                long.era = era;
            }
        }
        Ok(true)
    }
}
