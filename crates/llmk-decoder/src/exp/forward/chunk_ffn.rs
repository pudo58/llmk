//! Bước FFN theo lớp của một lô prefill trên card: HC trước FFN, router, expert trượt, combine.

use super::super::weights::LayerWeights;
use super::*;

impl ExpModel {
    /// HC trước FFN, router (theo lô, nhiều token hoặc từng token), expert trượt và combine.
    /// `next` là trọng số lớp kế (để chép trước expert của nó), `None` ở lớp cuối; `ffns` là FFN
    /// của mọi lớp (nạp trước vài lớp).
    pub(super) fn chunk_ffn(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        layer: usize,
        (lw, next): (&LayerWeights, Option<&LayerWeights>),
        ffns: &[&super::super::weights::FfnWeights],
    ) -> Result<(), ExpError> {
        use super::super::plan::Prefill;
        let cfg = &self.cfg;
        let mut routed = Vec::with_capacity(cx.n);
        // Router CPU cho cả lô (model khác 256/8); card không nhận thì lớp này đi từng token.
        let mut route_h = false;
        match self.plan.prefill {
            Prefill::HostToken => return self.chunk_ffn_token(cx, seq, session, layer),
            Prefill::HostRows => {
                // Đường trượt theo lô giữ mọi expert riêng biệt của lớp cùng lúc trong cache RAM;
                // không chắc đủ ô thì đi từng token (mỗi lần chỉ giữ k ô).
                let unique = cfg.experts.min(cx.n.saturating_mul(cfg.top_k));
                let rows = if unique <= session.expert_cache().available() {
                    self.chunk_rows_host(cx, session, layer, lw)?
                } else {
                    None
                };
                match rows {
                    Some(toks) => routed = toks,
                    None => {
                        // Lớp này không ghi heat: bỏ danh sách làm nóng cuối lô thay vì để thiếu lớp.
                        cx.heat_partial = true;
                        return self.chunk_ffn_token(cx, seq, session, layer);
                    }
                }
                route_h = true;
            }
            Prefill::Off | Prefill::Fixed => {}
        }
        // Bước 8: HC trước FFN của cả lô trong vài launch. Token `t` ghi [inject | mixed]
        // liền nhau ở `ffbuf`, chép vào chỗ của HC thường để router đọc như cũ.
        // Bước A2: router + shared expert của cả lô trên card, một lần đợi mỗi lớp.
        let mut route_b = false;
        let mut fence = None;
        // D5: router theo lô báo mọi expert là trượt (đúng với prefill cache nguội). Lượt
        // kiểm chạy trên cache đã nóng nên đi đường từng token: expert trúng tính trên card
        // cùng shared như decode, chỉ expert trượt về CPU.
        if !route_h && self.plan.route_batch && !super::super::ffn::MissOnCpu::active() {
            if cx.xbuf == 0 {
                cx.xbuf = cx.tmp.alloc(cx.n * self.plan.bytes.hidden)?;
                cx.injbuf = cx.tmp.alloc((cx.n * cx.hc).next_multiple_of(4) * 4)?;
            }
            let tick = cx.profile.then(std::time::Instant::now);
            let ok = crate::gpu::hc_batch(
                &hc_job(session, cfg, &lw.hc_ffn, true),
                cx.slots,
                (cx.xbuf, cx.hidden, cx.injbuf, cx.hc),
                cx.hc_mma,
            )?;
            if let Some(tick) = tick {
                cx.hc_t += tick.elapsed();
            }
            // Card đang chạy HC: lúc này nối K/V của lớp attention vào cache host.
            cx.kv_done(&mut seq.state)?;
            if ok {
                let tick = cx.profile.then(std::time::Instant::now);
                let guard = super::super::ffn::CopyGuard::before_shared(cx.n)?;
                if let Some(toks) = super::super::ffn::chunk_route_batch(
                    session,
                    cfg,
                    layer,
                    &lw.ffn,
                    (cx.xbuf, cx.injbuf, cx.ys),
                    cx.n,
                    &mut cx.tok_inj,
                )? {
                    for t in 0..cx.n {
                        gains_of(
                            &cx.tok_inj[t * cx.hc..(t + 1) * cx.hc],
                            &mut cx.tok_gains[t * cx.hc..(t + 1) * cx.hc],
                        );
                    }
                    routed = toks;
                    // Như vòng từng token: residual đang dùng là của token cuối.
                    crate::gpu::res_swap(cx.slots[cx.n - 1], cx.bytes)?;
                    route_b = true;
                    fence = Some(guard);
                }
                if let Some(tick) = tick {
                    cx.moe_t += tick.elapsed();
                }
            }
        }
        // D5: lượt kiểm chạy router và expert trúng của cả lô trong một lượt xếp lệnh:
        // HC theo lô ghi thẳng `x` cho router, đầu ra vào thẳng `ys`.
        let mut route_m = false;
        if !route_h && !route_b && cx.verify && self.plan.hc_batch {
            if cx.xbuf == 0 {
                cx.xbuf = cx.tmp.alloc(cx.n * self.plan.bytes.hidden)?;
                cx.injbuf = cx.tmp.alloc((cx.n * cx.hc).next_multiple_of(4) * 4)?;
            }
            if cx.rbuf == 0 {
                cx.rbuf = cx.tmp.alloc(cx.n * 128)?;
                cx.ebuf = cx.tmp.alloc(cx.n * self.plan.bytes.hidden)?;
            }
            let tick = cx.profile.then(std::time::Instant::now);
            let ok = crate::gpu::hc_batch(
                &hc_job(session, cfg, &lw.hc_ffn, true),
                cx.slots,
                (cx.xbuf, cx.hidden, cx.injbuf, cx.hc),
                0,
            )?;
            if let Some(tick) = tick {
                cx.hc_t += tick.elapsed();
            }
            let tick = cx.profile.then(std::time::Instant::now);
            if ok
                && let Some(toks) = super::super::ffn::chunk_route_many(
                    session,
                    cfg,
                    layer,
                    &lw.ffn,
                    (cx.xbuf, cx.injbuf, cx.rbuf, cx.ys),
                    cx.n,
                    &mut cx.tok_inj,
                )?
            {
                for t in 0..cx.n {
                    gains_of(
                        &cx.tok_inj[t * cx.hc..(t + 1) * cx.hc],
                        &mut cx.tok_gains[t * cx.hc..(t + 1) * cx.hc],
                    );
                }
                routed = toks;
                crate::gpu::res_swap(cx.slots[cx.n - 1], cx.bytes)?;
                route_m = true;
            }
            if let Some(tick) = tick {
                cx.moe_t += tick.elapsed();
            }
        }
        if !route_h && !route_b && !route_m {
            let ffw = cx.hc + cx.hidden;
            let ffn_hc = if self.plan.hc_batch {
                if cx.ffbuf == 0 {
                    cx.ffbuf = cx.tmp.alloc(cx.n * self.plan.bytes.hc_mix)?;
                }
                let tick = cx.profile.then(std::time::Instant::now);
                let ok = crate::gpu::hc_batch(
                    &hc_job(session, cfg, &lw.hc_ffn, true),
                    cx.slots,
                    (cx.ffbuf + (cx.hc * 4) as u64, ffw, cx.ffbuf, ffw),
                    cx.hc_mma,
                )?;
                if let Some(tick) = tick {
                    cx.hc_t += tick.elapsed();
                }
                ok
            } else {
                false
            };
            for t in 0..cx.n {
                crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
                let tick = cx.profile.then(std::time::Instant::now);
                let x_dev = if ffn_hc {
                    let dst = crate::gpu::hc_inject_ptr();
                    if dst == 0 {
                        return Err(ExpError::Layout("thiếu chỗ HC trên card".into()));
                    }
                    crate::gpu::dev_copy(dst, cx.ffbuf + (t * ffw * 4) as u64, ffw * 4)?;
                    dst + (cx.hc * 4) as u64
                } else {
                    hc_dev(session, cfg, &lw.hc_ffn, true)?
                        .ok_or_else(|| ExpError::Layout(format!("HC ffn lớp {layer} rời card")))?
                };
                if let Some(tick) = tick {
                    cx.hc_t += tick.elapsed();
                }
                let tick = cx.profile.then(std::time::Instant::now);
                if cx.rslots == 0 {
                    // Kích thước ô router chỉ biết sau HC đầu tiên trên card.
                    cx.rslot_bytes = crate::gpu::route_slot_bytes();
                    if cx.rslot_bytes > 128 {
                        cx.rslots = cx.tmp.alloc(cx.n * cx.rslot_bytes)?;
                    }
                }
                let defer = if cx.rslots != 0 {
                    cx.rslots + (t * cx.rslot_bytes) as u64
                } else {
                    0
                };
                let tok = super::super::ffn::chunk_route(
                    session,
                    cfg,
                    layer,
                    &lw.ffn,
                    x_dev,
                    &mut cx.inject,
                    defer,
                )?;
                // Scratch đầu ra MoE bị token kế ghi đè: giữ bản sao của token này.
                crate::gpu::dev_copy(cx.ys + (t * cx.hidden * 4) as u64, tok.y, cx.hidden * 4)?;
                if defer == 0 {
                    gains_of(&cx.inject, &mut cx.tok_gains[t * cx.hc..(t + 1) * cx.hc]);
                }
                routed.push(tok);
                if let Some(tick) = tick {
                    cx.moe_t += tick.elapsed();
                }
            }
            if cx.rslots != 0 {
                let mut injects = vec![0f32; cx.n * cx.hc];
                super::super::ffn::chunk_collect(cfg, layer, &mut routed, cx.rslots, &mut injects)?;
                for t in 0..cx.n {
                    gains_of(
                        &injects[t * cx.hc..(t + 1) * cx.hc],
                        &mut cx.tok_gains[t * cx.hc..(t + 1) * cx.hc],
                    );
                }
            }
        }
        cx.kv_done(&mut seq.state)?;
        // PF48: luồng chép trước chỉ được đợi sau đường trượt. Mỗi lần lấy expert chép trước đã
        // đợi riêng DMA của nó, slot RAM nguồn vẫn giữ tới lúc đó.
        let tick = cx.profile.then(std::time::Instant::now);
        if cx.verify {
            for (t, tok) in routed.iter().enumerate() {
                super::super::ffn::trace_route(t, layer, tok.route(cfg.top_k));
            }
        }
        if cx.warm > 0 {
            for (t, tok) in routed.iter().enumerate().skip(cx.warm_from) {
                cx.heat
                    .record(layer, t, cfg.n_layers, tok.route(cfg.top_k).ids());
            }
        }
        if cx.gbuf == 0 && self.plan.combine_batch && super::super::ffn::chunk_gpu_on() {
            cx.gbuf = cx.tmp.alloc(cx.n * self.plan.bytes.hidden)?;
        }
        // Expert nạp thẳng cho lớp này: mọi kernel xếp sau đợi DMA của chúng.
        crate::gpu::prewarm_layer(layer)?;
        let cpu_cbuf = super::super::ffn::chunk_cpu(
            session,
            cfg,
            layer,
            &lw.ffn,
            &routed,
            (self.plan.combine_batch, cx.gbuf, fence),
            &mut seq.admission,
            // D5: lượt kiểm chạy trên cache đã nóng, giữ chính sách chèn của decode (G1).
            seq.decode_cache.as_mut().filter(|_| cx.verify),
        );
        if let Some(run) = cx.prefetch.take() {
            run.finish(session)?;
        }
        let (cpu, cbuf) = cpu_cbuf?;
        if cbuf != 0 {
            // Bước A: `Some(rỗng)` = đầu ra trượt đã ở hàng `t` của `cbuf`; `Some(v)` = tính
            // trên CPU, chép vào hàng đó; `None` = không có expert trượt.
            let mut flags = vec![0u32; cx.n];
            let mut host: Vec<(usize, &[f32])> = Vec::new();
            for (t, extra) in cpu.iter().enumerate() {
                if let Some(v) = extra {
                    flags[t] = 1;
                    if !v.is_empty() {
                        host.push((t, v.as_slice()));
                    }
                }
            }
            let run = crate::gpu::combine_batch(
                cx.slots,
                cx.ys,
                cbuf,
                &flags,
                &host,
                &cx.tok_gains,
                cx.hidden,
            );
            if run.is_err() {
                // R8: lỗi có thể xảy ra trước lần đợi card của combine; kernel còn đọc `cbuf`.
                crate::gpu::dev_settle();
            }
            if cx.gbuf == 0 {
                crate::gpu::dev_free(cbuf);
            }
            run?;
        } else if route_m {
            // D5: combine của cả lô trong một launch, phần expert trượt chép vào `ebuf`.
            let mut flags = vec![0u32; cx.n];
            let mut host: Vec<(usize, &[f32])> = Vec::new();
            for (t, extra) in cpu.iter().enumerate() {
                if let Some(v) = extra {
                    flags[t] = 1;
                    host.push((t, v.as_slice()));
                }
            }
            crate::gpu::combine_batch(
                cx.slots,
                cx.ys,
                cx.ebuf,
                &flags,
                &host,
                &cx.tok_gains,
                cx.hidden,
            )?;
        } else {
            for (t, extra) in cpu.iter().enumerate() {
                crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
                crate::gpu::combine(
                    cx.ys + (t * cx.hidden * 4) as u64,
                    None,
                    extra.as_deref(),
                    &cx.tok_gains[t * cx.hc..(t + 1) * cx.hc],
                    cx.hidden,
                )?;
            }
        }
        if cx.ahead && route_b {
            super::super::ffn::load_ahead(session, cfg, ffns, layer + 1, &cx.heat)?;
        }
        // Router batch xem mọi expert là trượt. warm() vẫn duyệt đủ khoá
        // theo thứ tự cũ, kể cả khi đã có trên card.
        if cx.keep_warm && !cx.ahead && route_b {
            let keys = cx.heat.candidates(cx.cap, cfg.experts);
            if !keys.is_empty() {
                crate::gpu::restamp_experts(&keys);
            }
        }
        if let Some(next) = next
            && route_b
            && !cx.ahead
            && super::super::ffn::prefetch_on(cfg, cx.n, &next.ffn)
        {
            cx.prefetch = super::super::ffn::Prefetch::start(session, cfg, layer + 1, &next.ffn)?;
        }
        if let Some(tick) = tick {
            cx.moe_t += tick.elapsed();
        }
        Ok(())
    }

    /// Lịch `HostRows`: HC trước FFN theo lô vào `xbuf`/`injbuf`, rồi `chunk_route_host`.
    /// `None` khi HC theo lô hay router trên card từ chối (residual chưa đổi); khi nhận, residual
    /// đang dùng là của token cuối như các đường theo lô khác.
    fn chunk_rows_host(
        &self,
        cx: &mut ChunkRun<'_>,
        session: &mut Session,
        layer: usize,
        lw: &LayerWeights,
    ) -> Result<Option<Vec<super::super::ffn::ChunkTok>>, ExpError> {
        let cfg = &self.cfg;
        if cx.xbuf == 0 {
            cx.xbuf = cx.tmp.alloc(cx.n * self.plan.bytes.hidden)?;
            cx.injbuf = cx.tmp.alloc((cx.n * cx.hc).next_multiple_of(4) * 4)?;
        }
        let tick = cx.profile.then(std::time::Instant::now);
        let ok = crate::gpu::hc_batch(
            &hc_job(session, cfg, &lw.hc_ffn, true),
            cx.slots,
            (cx.xbuf, cx.hidden, cx.injbuf, cx.hc),
            cx.hc_mma,
        )?;
        if let Some(tick) = tick {
            cx.hc_t += tick.elapsed();
        }
        if !ok {
            return Ok(None);
        }
        let tick = cx.profile.then(std::time::Instant::now);
        let toks = super::super::ffn::chunk_route_host(
            session,
            cfg,
            layer,
            &lw.ffn,
            (cx.xbuf, cx.injbuf, cx.ys),
            cx.n,
            &mut cx.tok_inj,
        )?;
        if toks.is_some() {
            for t in 0..cx.n {
                gains_of(
                    &cx.tok_inj[t * cx.hc..(t + 1) * cx.hc],
                    &mut cx.tok_gains[t * cx.hc..(t + 1) * cx.hc],
                );
            }
            crate::gpu::res_swap(cx.slots[cx.n - 1], cx.bytes)?;
        }
        if let Some(tick) = tick {
            cx.moe_t += tick.elapsed();
        }
        Ok(toks)
    }

    /// Lịch `HostToken`: FFN từng token như decode (`step_dev`: router chiếu trên card, chọn
    /// trên CPU, shared và expert đã có trên card, expert trượt trên CPU), combine ngay trước
    /// token kế vì scratch HC và đầu ra bị ghi đè. Kết thúc ở slot của token cuối.
    fn chunk_ffn_token(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        layer: usize,
    ) -> Result<(), ExpError> {
        let cfg = &self.cfg;
        let lw = &self.weights.layers[layer];
        let mut gains = vec![0f32; cx.hc];
        for t in 0..cx.n {
            crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
            let tick = cx.profile.then(std::time::Instant::now);
            let x_dev = hc_dev(session, cfg, &lw.hc_ffn, true)?
                .ok_or_else(|| ExpError::Layout(format!("HC ffn lớp {layer} rời card")))?;
            if let Some(tick) = tick {
                cx.hc_t += tick.elapsed();
            }
            let tick = cx.profile.then(std::time::Instant::now);
            match super::super::ffn::step_dev(
                session,
                cfg,
                layer,
                &self.weights.layers,
                x_dev,
                &mut cx.inject,
                None,
                &mut seq.admission,
            )? {
                super::super::ffn::DevFfn::Queued { y, cpu } => {
                    gains_of(&cx.inject, &mut gains);
                    crate::gpu::combine(y, None, cpu.as_deref(), &gains, cx.hidden)?;
                }
                super::super::ffn::DevFfn::Host { x } => {
                    let moe = super::super::ffn::step(session, cfg, layer, &lw.ffn, &x)?;
                    gains_of(&cx.inject, &mut gains);
                    crate::gpu::combine(0, Some(&moe), None, &gains, cx.hidden)?;
                }
            }
            if let Some(tick) = tick {
                cx.moe_t += tick.elapsed();
            }
        }
        Ok(())
    }
}
