//! Attention theo lô của một lô prefill trên card.

use super::super::attn;
use super::chunk_layer::LayerRun;
use super::chunk_run::{ChunkRun, since};
use super::*;

impl LayerRun<'_> {
    /// Bước 9: HC trước khối của cả lô, attention theo lô và combine. `false`: lớp không phải
    /// attention hoặc card không nhận; residual chưa đổi.
    pub(super) fn attn_lot(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
    ) -> Result<bool, ExpError> {
        let cfg = &self.model.cfg;
        let BlockWeights::Attn(w) = &self.lw.block else {
            return Ok(false);
        };
        if !cx.dense.on || !self.whole_hc() || !w.plan.batch_allowed(cx.base + cx.n) {
            return Ok(false);
        }
        let out = cx.split_out()?;
        if !cx.hc_lot(session, cfg, &self.lw.hc_attn, out, cx.hc_mma)? {
            return Ok(false);
        }
        let tick = cx.tick();
        let (state, layer) = (&mut seq.state, self.layer);
        let (dense, rope) = (&mut cx.dense, &mut cx.rope);
        let inject = (cx.injbuf, &mut cx.tok_inj[..]);
        let late = if state.long.is_some() {
            Some(attn::long_batch(
                session, cfg, state, layer, w, dense, rope, cx.xbuf, cx.ys, cx.n, inject,
            )?)
        } else {
            attn::dense_batch(
                session, cfg, state, layer, w, dense, rope, cx.xbuf, cx.ys, cx.n, inject,
            )?
        };
        let ran = late.is_some();
        if let Some(late) = late {
            cx.kv_late = Some(late);
            cx.gains_from_inject();
            cx.combine_block()?;
            cx.dense_layers[1] += 1;
        }
        cx.attn_t += since(tick);
        Ok(ran)
    }
}
