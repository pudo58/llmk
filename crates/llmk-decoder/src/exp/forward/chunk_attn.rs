//! Attention theo lô của một lô prefill trên card.

use super::super::attn;
use super::chunk_layer::LayerRun;
use super::chunk_run::{ChunkRun, since};
use super::*;

impl LayerRun<'_> {
    /// Attention theo lô với lõi trên CPU (`attn::host_batch`), gồm HC trước khối và combine. `false`:
    /// lớp không đi đường này hoặc card không nhận; residual chưa đổi.
    pub(super) fn attn_host_lot(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
    ) -> Result<bool, ExpError> {
        let cfg = &self.model.cfg;
        let BlockWeights::Attn(w) = &self.lw.block else {
            return Ok(false);
        };
        // Lượt kiểm cần trạng thái sau từng token.
        if cx.verify || !self.whole_hc() || !attn::host_batch_ready(&seq.state, w) {
            return Ok(false);
        }
        let out = cx.split_out()?;
        if !cx.hc_lot(session, cfg, &self.lw.hc_attn, out, cx.hc_mma)? {
            return Ok(false);
        }
        if cfg.oss.is_some() && cx.heads == 0 {
            cx.heads = cx.tmp.alloc(cx.n * cfg.n_q * cfg.head_dim * 4)?;
        }
        let tick = cx.tick();
        let bufs = (cx.xbuf, cx.ys, cx.heads);
        let inject = (cx.injbuf, &mut cx.tok_inj[..]);
        let state = &mut seq.state;
        let ran = attn::host_batch(session, cfg, state, self.layer, w, bufs, cx.n, inject)?;
        if ran {
            cx.gains_from_inject();
            cx.combine_block()?;
        }
        cx.attn_t += since(tick);
        Ok(ran)
    }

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
        if !cx.dense.on
            || !self.whole_hc()
            || !(w.plan.full_batch() || w.plan.batch_allowed(cx.base + cx.n))
        {
            return Ok(false);
        }
        let out = cx.split_out()?;
        if !cx.hc_lot(session, cfg, &self.lw.hc_attn, out, cx.hc_mma)? {
            return Ok(false);
        }
        let tick = cx.tick();
        let room = seq.expect + 256;
        let (state, layer) = (&mut seq.state, self.layer);
        let (dense, rope) = (&mut cx.dense, &mut cx.rope);
        let inject = (cx.injbuf, &mut cx.tok_inj[..]);
        let late = if w.plan.full_batch() {
            let io = (cx.xbuf, cx.ys);
            let rows = (cx.n, room);
            attn::full_batch(session, cfg, state, layer, w, dense, rope, io, rows, inject)?
        } else if state.long.is_some() {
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
            cx.kv_late.push(late);
            cx.gains_from_inject();
            cx.combine_block()?;
            cx.dense_layers[1] += 1;
        }
        cx.attn_t += since(tick);
        Ok(ran)
    }
}
