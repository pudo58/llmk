use super::super::weights::LayerWeights;
use super::*;

impl ExpModel {
    /// Bước 9: HC trước khối và attention của cả lô trên card. Trả `true` khi khối đã xong.
    pub(super) fn chunk_attn_batch(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        layer: usize,
        lw: &LayerWeights,
        ple_done: bool,
    ) -> Result<bool, ExpError> {
        let cfg = &self.cfg;
        let mut block_done = false;
        // Bước 9: lớp không đi DeltaNet hai lượt (attention): HC trước khối của cả lô theo lô;
        // attention có indexer thì q/khoá indexer của các token quá `indexer_topk` vị trí
        // cũng tính trước cả lô (một lần đợi card).
        if cx.dense.stage > 0
            && self.plan.idx_batch
            && (ple_done || lw.ple.is_none())
            && let BlockWeights::Attn(w) = &lw.block
            && w.plan.batch_allowed(cx.base + cx.n)
        {
            if cx.xbuf == 0 {
                cx.xbuf = cx.tmp.alloc(cx.n * self.plan.bytes.hidden)?;
                cx.injbuf = cx.tmp.alloc((cx.n * cx.hc).next_multiple_of(4) * 4)?;
            }
            let tick = cx.profile.then(std::time::Instant::now);
            let ok = crate::gpu::hc_batch(
                &hc_job(session, cfg, &lw.hc_attn, true),
                cx.slots,
                (cx.xbuf, cx.hidden, cx.injbuf, cx.hc),
                cx.hc_mma,
            )?;
            if let Some(tick) = tick {
                cx.hc_t += tick.elapsed();
            }
            if ok {
                let tick = cx.profile.then(std::time::Instant::now);
                let late = if seq.state.long.is_some() {
                    Some(super::super::attn::long_batch(
                        session,
                        cfg,
                        &mut seq.state,
                        layer,
                        w,
                        &mut cx.dense,
                        &mut cx.rope,
                        cx.xbuf,
                        cx.ys,
                        cx.n,
                        (cx.injbuf, &mut cx.tok_inj),
                    )?)
                } else {
                    super::super::attn::dense_batch(
                        session,
                        cfg,
                        &mut seq.state,
                        layer,
                        w,
                        &mut cx.dense,
                        &mut cx.rope,
                        cx.xbuf,
                        cx.ys,
                        cx.n,
                        (cx.injbuf, &mut cx.tok_inj),
                    )?
                };
                if let Some(late) = late {
                    cx.kv_late = Some(late);
                    for (inj, gain) in cx
                        .tok_inj
                        .chunks_exact(cx.hc)
                        .zip(cx.tok_gains.chunks_exact_mut(cx.hc))
                    {
                        gains_of(inj, gain);
                    }
                    crate::gpu::combine_batch(
                        cx.slots,
                        cx.ys,
                        0,
                        &cx.no_extra,
                        &[],
                        &cx.tok_gains,
                        cx.hidden,
                    )?;
                    cx.dense_layers[1] += 1;
                    block_done = true;
                }
                if let Some(tick) = tick {
                    cx.attn_t += tick.elapsed();
                }
            }
        }
        Ok(block_done)
    }
}
