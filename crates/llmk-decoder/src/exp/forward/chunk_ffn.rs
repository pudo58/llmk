//! FFN của một lớp trong lô prefill: router (`chunk_route`), expert trượt, combine, chép trước.

use super::super::ffn::{self, ChunkTok};
use super::super::weights::FfnWeights;
use super::chunk_layer::LayerRun;
use super::chunk_route::{RouteBy, Routes};
use super::chunk_run::{ChunkRun, since};
use super::*;
use llmk_consts::decoder::exp::ffn::COLD_LOT;

impl LayerRun<'_> {
    /// HC trước FFN, router, expert trượt và combine. `ffns` là FFN của mọi lớp (chép trước expert
    /// của các lớp sau).
    pub(super) fn ffn(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        ffns: &[&FfnWeights],
    ) -> Result<(), ExpError> {
        let (cfg, layer) = (&self.model.cfg, self.layer);
        if cfg.dense() {
            if !dense_lot(self, cx, seq, session)? {
                self.ffn_tokens(cx, seq, session)?;
            }
            return Ok(());
        }
        if self.lw.ffn.oss.is_some() {
            if !oss_lot(self, cx, seq, session)? {
                self.ffn_tokens(cx, seq, session)?;
            }
            return Ok(());
        }
        let Some(Routes { by, toks, fence }) = self.route(cx, seq, session)? else {
            // Lớp này không ghi heat: bỏ danh sách làm nóng cuối lô thay vì để thiếu lớp.
            cx.heat_partial = true;
            return self.ffn_tokens(cx, seq, session);
        };
        cx.kv_done(&mut seq.state, 0)?;
        // PF48: luồng chép trước chỉ được đợi sau đường trượt. Mỗi lần lấy expert chép trước đã
        // đợi riêng DMA của nó, slot RAM nguồn vẫn giữ tới lúc đó.
        let tick = cx.tick();
        self.note_routes(cx, &toks);
        if cx.gbuf == 0 && ffn::chunk_gpu_on() {
            cx.gbuf = cx.tmp.alloc(cx.n * cx.hidden * 4)?;
        }
        if cx.side == 0 && cx.gbuf != 0 && by == RouteBy::Lot && cx.n < COLD_LOT {
            cx.side = cx.tmp.alloc(ffn::side_len(cx.n, cx.hidden) * 4)?;
        }
        // Expert nạp thẳng cho lớp này: mọi kernel xếp sau đợi DMA của chúng.
        crate::gpu::prewarm_layer(layer)?;
        let missed = ffn::chunk_cpu(
            session,
            cfg,
            layer,
            &self.lw.ffn,
            &toks,
            (cx.gbuf, cx.side, fence),
            &mut seq.admission,
            // D5: lượt kiểm chạy trên cache đã nóng, giữ chính sách chèn của decode (G1).
            seq.decode_cache.as_mut().filter(|_| cx.verify),
        );
        if let Some(run) = cx.prefetch.take() {
            run.finish(session)?;
        }
        let (missed, on_card) = missed?;
        combine_moe(cx, &missed, on_card, by)?;
        if by == RouteBy::Lot {
            self.next_experts(cx, session, ffns)?;
        }
        cx.moe_t += since(tick);
        Ok(())
    }

    /// Ghi expert đã chọn cho lượt kiểm (`trace_route`) và cho danh sách làm nóng cuối lô.
    fn note_routes(&self, cx: &mut ChunkRun<'_>, toks: &[ChunkTok]) {
        let (cfg, layer) = (&self.model.cfg, self.layer);
        if cx.verify {
            for (t, tok) in toks.iter().enumerate() {
                ffn::trace_route(t, layer, tok.route(cfg.top_k));
            }
        }
        if cx.warm > 0 {
            for (t, tok) in toks.iter().enumerate().skip(cx.warm_from) {
                cx.heat
                    .record(layer, t, cfg.n_layers, tok.route(cfg.top_k).ids());
            }
        }
    }

    /// Sau MoE của lớp: đưa expert của các lớp sau lên card trước khi cần.
    fn next_experts(
        &self,
        cx: &mut ChunkRun<'_>,
        session: &mut Session,
        ffns: &[&FfnWeights],
    ) -> Result<(), ExpError> {
        let (cfg, next) = (&self.model.cfg, self.layer + 1);
        if cx.ahead {
            return ffn::load_ahead(session, cfg, ffns, next, &cx.heat);
        }
        if cx.side != 0 && cx.steady {
            ffn::keep_later(cfg, next, &cx.heat);
            return Ok(());
        }
        // Router batch xem mọi expert là trượt. warm() vẫn duyệt đủ khoá theo thứ tự cũ, kể cả
        // khi đã có trên card.
        if cx.keep_warm {
            let keys = cx.heat.candidates(cx.cap, cfg.experts);
            if !keys.is_empty() {
                crate::gpu::restamp_experts(&keys);
            }
        }
        if let Some(w) = ffns.get(next)
            && ffn::prefetch_on(cfg, cx.n, w)
        {
            cx.prefetch = ffn::Prefetch::start(session, cfg, next, w)?;
        }
        Ok(())
    }

    /// Lớp mà card không nhận router cả lô: FFN từng token như decode (`step_dev`: router chiếu
    /// trên card, chọn trên CPU, shared và expert đã có trên card, expert trượt trên CPU), combine
    /// ngay trước token kế vì scratch HC và đầu ra bị ghi đè. Kết thúc ở slot của token cuối.
    fn ffn_tokens(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
    ) -> Result<(), ExpError> {
        let (cfg, layer) = (&self.model.cfg, self.layer);
        let layers = &self.model.weights.layers;
        for t in 0..cx.n {
            crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
            let word = llmk_env::tr!("lớp", "layer");
            let what = format_args!("HC ffn {word} {layer}");
            let x_dev = cx.hc_one(session, cfg, &self.lw.hc_ffn, what)?;
            let tick = cx.tick();
            let (inject, admission) = (&mut cx.inject, &mut seq.admission);
            match ffn::step_dev(session, cfg, layer, layers, x_dev, inject, None, admission)? {
                ffn::DevFfn::Queued { y, cpu } => {
                    gains_of(&cx.inject, &mut cx.gains);
                    crate::gpu::combine(y, None, cpu.as_deref(), &cx.gains, cx.hidden)?;
                }
                ffn::DevFfn::Host { x } => {
                    let moe = ffn::step(session, cfg, layer, &self.lw.ffn, &x)?;
                    cx.combine_one(0, Some(&moe))?;
                }
            }
            cx.moe_t += since(tick);
        }
        Ok(())
    }
}

/// Cộng đầu ra MoE của cả lô vào residual: phần shared và expert trúng ở `ys`, phần trượt `missed`
/// (xem `token_outs`), trong đó hàng `Some(rỗng)` nằm sẵn ở `on_card`.
fn combine_moe(
    cx: &ChunkRun<'_>,
    missed: &[Option<Vec<f32>>],
    on_card: u64,
    by: RouteBy,
) -> Result<(), ExpError> {
    // D5: expert trượt của lượt kiểm tính trên CPU, chép vào `ebuf`.
    let extra = match (on_card, by) {
        (0, RouteBy::Many) => cx.ebuf,
        (0, _) => {
            for (t, extra) in missed.iter().enumerate() {
                crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
                crate::gpu::combine(
                    cx.ys + (t * cx.hidden * 4) as u64,
                    None,
                    extra.as_deref(),
                    &cx.tok_gains[t * cx.hc..(t + 1) * cx.hc],
                    cx.hidden,
                )?;
            }
            return Ok(());
        }
        (ptr, _) => ptr,
    };
    let mut flags = vec![0u32; cx.n];
    let mut host: Vec<(usize, &[f32])> = Vec::new();
    for (t, row) in missed.iter().enumerate() {
        if let Some(row) = row {
            flags[t] = 1;
            if !row.is_empty() {
                host.push((t, row.as_slice()));
            }
        }
    }
    let run = crate::gpu::combine_batch(
        cx.slots,
        cx.ys,
        extra,
        &flags,
        &host,
        &cx.tok_gains,
        cx.hidden,
    );
    if run.is_err() && on_card != 0 {
        // R8: lỗi có thể xảy ra trước lần đợi card của combine; kernel còn đọc `on_card`.
        crate::gpu::dev_settle();
    }
    Ok(run?)
}

/// MoE của gpt-oss cho cả lô và combine. `false`: card không nhận, residual chưa đổi.
fn oss_lot(
    at: &LayerRun<'_>,
    cx: &mut ChunkRun<'_>,
    seq: &mut ExpSequence,
    session: &mut Session,
) -> Result<bool, ExpError> {
    let cfg = &at.model.cfg;
    let out = cx.split_out()?;
    if !cx.hc_lot(session, cfg, &at.lw.hc_ffn, out, cx.hc_mma)? {
        return Ok(false);
    }
    let tick = cx.tick();
    crate::gpu::dev_zero(cx.ys, cx.n * cx.hidden * 4)?;
    if cx.lists == 0 {
        cx.lists = cx.tmp.alloc(cx.n * cfg.top_k * 8)?;
    }
    let bufs = (cx.xbuf, cx.ys, cx.lists);
    let keep = (&mut cx.keep, &mut seq.admission.heat);
    let ran = ffn::oss_lot(session, cfg, at.layer, &at.lw.ffn, bufs, cx.n, keep)?;
    if ran {
        // Một luồng residual: inject luôn bằng 0.
        cx.tok_inj.fill(0.0);
        cx.gains_from_inject();
        cx.swap_last()?;
        cx.combine_block()?;
    }
    // Router đã đợi attention của lớp này, nên K/V có sẵn ở host.
    cx.kv_done(&mut seq.state, 0)?;
    cx.moe_t += since(tick);
    Ok(ran)
}

/// FFN thường của cả lô và combine. `false`: card không nhận, residual chưa đổi.
fn dense_lot(
    at: &LayerRun<'_>,
    cx: &mut ChunkRun<'_>,
    seq: &mut ExpSequence,
    session: &mut Session,
) -> Result<bool, ExpError> {
    let cfg = &at.model.cfg;
    let out = cx.split_out()?;
    let ok = cx.hc_lot(session, cfg, &at.lw.hc_ffn, out, cx.hc_mma)?;
    let tick = cx.tick();
    let ran = ok && ffn::dense_lot(session, cfg, &at.lw.ffn, (cx.xbuf, cx.ys), cx.n)?;
    if ran {
        // Một luồng residual: inject luôn bằng 0, không cần đợi card để đọc.
        cx.tok_inj.fill(0.0);
        cx.gains_from_inject();
        cx.swap_last()?;
        cx.combine_block()?;
    }
    // Chỉ nối K/V của lớp trước: card đã có FFN lớp này, và lớp kế được xếp mà không đợi attention lớp này.
    cx.kv_done(&mut seq.state, usize::from(ran))?;
    cx.moe_t += since(tick);
    Ok(ran)
}
