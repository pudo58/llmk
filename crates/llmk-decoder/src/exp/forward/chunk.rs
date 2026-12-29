//! Một lô prefill trên card (`chunk_dev`).

use super::chunk_layer::LayerRun;
use super::chunk_run::{ChunkRun, Lot, since};
use super::*;

/// Lượt gom hàng PLE của lô, chạy từ đầu prefill tới trước lớp 1.
struct PleAhead<'w> {
    table: llmk_core::GatherPlan,
    /// Token của chuỗi trước lô.
    before: Vec<u32>,
    stream: Option<super::ple_stream::PleStream<'w>>,
    rows: Option<llmk_core::RowAhead>,
}

impl<'w> PleAhead<'w> {
    fn start(
        session: &mut Session,
        cfg: &ExpConfig,
        table: llmk_core::GatherPlan,
        before: &[u32],
        tokens: &[u32],
        plan: impl FnOnce(usize) -> Option<super::ple_stream::PleStream<'w>>,
    ) -> Result<Self, ExpError> {
        let stream = plan(tokens.len());
        let whole = [tokens.len()];
        let ends = stream.as_ref().map_or(&whole[..], |s| s.ends());
        let rows = super::super::ple::read_ahead(session, table, cfg, before, tokens, ends)?;
        Ok(Self {
            table,
            before: before.to_vec(),
            stream,
            rows,
        })
    }
}

impl ExpModel {
    /// Hàng PLE của cả lô. `n` lớn thì trả `PleAhead` thay cho hàng: SSD đọc ngay từ đây, trước cả
    /// khi card có embedding, và lớp 0 chạy trong lúc đọc.
    #[allow(clippy::type_complexity)]
    fn chunk_ples(
        &self,
        seq: &ExpSequence,
        session: &mut Session,
        lot: Lot<'_>,
    ) -> Result<(Vec<Option<Vec<f32>>>, Option<PleAhead<'_>>), ExpError> {
        let cfg = &self.cfg;
        let n = lot.tokens.len();
        let before = &seq.state.tokens;
        let Some(table) = self.ple_table else {
            return Ok((vec![None; n], None));
        };
        let layers = &self.weights.layers;
        let ahead = n >= 2048
            && !super::super::ffn::MissOnCpu::active()
            && layers.first().is_some_and(|w| w.ple.is_none());
        if ahead {
            let plan = |n| super::ple_stream::PleStream::plan(layers, lot.packed, n);
            let ahead = PleAhead::start(session, cfg, table, before, lot.tokens, plan)?;
            return Ok((Vec::new(), Some(ahead)));
        }
        // Gom một lần (đọc song song phần thiếu), byte như gom từng token.
        let rows = super::super::ple::gather_many(session, table, cfg, before, lot.tokens)?;
        Ok((rows.into_iter().map(Some).collect(), None))
    }

    /// Chạy cả lô qua mọi lớp. Khi `Ok(true)`, `seq` đã ở sau token cuối.
    pub(super) fn chunk_dev(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        lot: Lot<'_>,
    ) -> Result<bool, ExpError> {
        let tick = profile_enabled().then(std::time::Instant::now);
        let (ples, pending) = self.chunk_ples(seq, session, lot)?;
        // Khai báo trước `cx`: khi thoát, kể cả do lỗi, `cx` đợi stream và giải phóng vùng tạm rồi
        // host mới bỏ residual đầu đã xếp lên card.
        let starts = residual_starts(embeds, lot, self.cfg.hc)?;
        let base = seq.state.tokens.len();
        let mut cx = ChunkRun::new(self, session, lot, base, since(tick));
        let ran = self.chunk_layers(&mut cx, seq, session, ples, pending, lot.purpose);
        if let Some(run) = cx.prefetch.take() {
            // Chỉ còn khi một lớp lỗi: thả slot RAM nguồn trước khi báo lỗi đó.
            let _ = run.finish(session);
        }
        let kept = cx.kv_done(&mut seq.state, 0);
        ran?;
        kept?;
        crate::gpu::prefetch_release()?;
        if cx.verify
            && let Some(cache) = &mut seq.decode_cache
        {
            cache.advance(cx.n);
        }
        // Chạy combine cuối trước khi trả buffer; host giữ `starts` tới đây.
        read_residual(&cx, seq)?;
        std::mem::take(&mut cx.tmp).finish()?;
        drop(starts);
        cx.report_residual(&seq.state.residual);
        seq.state.tokens.truncate(cx.base);
        seq.state.tokens.extend_from_slice(cx.tokens);
        cx.warm_lists(seq);
        cx.report(session);
        Ok(true)
    }

    /// Chạy lần lượt mọi lớp của lô. Lớp 0 chạy trong lúc gom hàng PLE khi có `pending`.
    /// Khi lỗi, `cx.prefetch` có thể còn giữ slot RAM; caller phải kết thúc nó.
    fn chunk_layers(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        mut ples: Vec<Option<Vec<f32>>>,
        mut pending: Option<PleAhead<'_>>,
        purpose: ChunkPurpose,
    ) -> Result<(), ExpError> {
        let cfg = &self.cfg;
        let weights = &self.weights;
        let (n, profile) = (cx.n, cx.profile);
        let (tokens, slots, bytes) = (cx.tokens, cx.slots, cx.bytes);
        // Nạp sẵn chỉ có khi router của lô chạy trên card.
        let fixed = self.plan.lot_router();
        let ffns: Vec<_> = weights.layers.iter().map(|w| &w.ffn).collect();
        // Lớp 1 đã cộng PLE theo đoạn trong lúc gom hàng (`ple_stream`).
        let mut ple_pre = false;
        let cold = super::super::ffn::cold_layers(session, cfg, n);
        cx.ahead = fixed && cx.steady && super::super::ffn::ahead_on(cfg, n, ffns[0]);
        if cx.ahead {
            super::super::ffn::ahead_open(cfg);
            super::super::ffn::load_ahead(session, cfg, &ffns, 0, &cx.heat)?;
        }
        let (base, seq_room) = (cx.base, seq.expect + 256);
        for layer in 0..cfg.n_layers {
            let lw = &weights.layers[layer];
            let before = pending.take_if(|_| layer == 0);
            let pre = std::mem::take(&mut ple_pre) && lw.ple.is_some();
            let mut run = |session: &mut Session| {
                let mut at = LayerRun {
                    model: self,
                    layer,
                    lw,
                    ples: &ples,
                    ple_done: pre,
                };
                at.ple_done = pre || at.ple(cx, seq, session)?;
                let path = at.block(cx, seq, session)?;
                if purpose != ChunkPurpose::Decode {
                    self.paths.block(layer, path, cx.n);
                }
                at.ffn(cx, seq, session, &ffns)
            };
            if let Some(PleAhead {
                table,
                before,
                stream,
                rows,
            }) = before
            {
                let tick = profile.then(std::time::Instant::now);
                let mut body = std::time::Duration::ZERO;
                let first = stream.as_ref().map_or(n, |s| s.ends()[0]);
                // Nạp sẵn expert các lớp sau vào ô trống của card trong lúc đợi gom hàng PLE.
                let mut warm = None;
                let got = super::super::ple::gather_while(
                    session,
                    table,
                    cfg,
                    &before,
                    &tokens[..first],
                    rows.as_ref().map(|rows| (rows, 0)),
                    Some(|s: &mut Session| {
                        let start = std::time::Instant::now();
                        let result = run(s);
                        body = start.elapsed();
                        result?;
                        if fixed && super::super::ffn::prewarm_on(n) {
                            warm = Some(super::super::ffn::Prewarm::start(s, cfg, 1, &ffns)?);
                        }
                        Ok(())
                    }),
                );
                let rest = got.and_then(|mut got| {
                    if let Some(stream) = stream {
                        ple_pre = stream.rest(
                            session,
                            cfg,
                            table,
                            &before,
                            tokens,
                            &mut seq.state,
                            &mut got,
                            rows.as_ref(),
                        )?;
                        if ple_pre {
                            // Như `chunk_ple`: residual đang dùng là của token cuối.
                            crate::gpu::res_swap(slots[n - 1], bytes)?;
                        }
                    }
                    Ok(got)
                });
                // Lượt nạp sẵn phải trả slot RAM cả khi gom hàng lỗi.
                let warmed = warm.take().map_or(Ok(()), |warm| warm.finish(session));
                let got = rest?;
                warmed?;
                ples = got.into_iter().map(Some).collect();
                if let Some(t) = tick {
                    cx.ple_t += t.elapsed().saturating_sub(body);
                }
            } else if cfg.dense() && n >= llmk_consts::decoder::gpu::split::LOT_MIN {
                let room = (seq_room.max(base + n), cfg.n_kv * cfg.head_dim);
                crate::gpu::layer_enter(session, layer, room)?;
                let ran = run(session);
                // Cả khi lỗi: ô khách và K/V khách phải về chỗ.
                crate::gpu::layer_leave(session, layer, ran.is_ok())?;
                ran?;
            } else {
                run(session)?;
            }
            if let Some(cold) = &cold {
                super::super::ffn::drop_cold(session, &cold[layer]);
            }
        }
        Ok(())
    }
}

/// Ghi residual đầu của từng token: embedding lặp cho mọi luồng HC. Trả các hàng host mà card có
/// thể còn đang đọc.
fn residual_starts(
    embeds: &[Vec<f32>],
    lot: Lot<'_>,
    hc: usize,
) -> Result<Vec<Vec<f32>>, ExpError> {
    if let Some(base) = lot.packed {
        // `ys` chưa ai dùng tới MoE lớp 0: làm chỗ tạm cho embedding.
        crate::gpu::residual_start(base, lot.ys, embeds, hc)?;
        // Như đường từng token: residual đang dùng là của token cuối.
        crate::gpu::res_swap(lot.slots[embeds.len() - 1], lot.bytes)?;
        return Ok(Vec::new());
    }
    let mut starts = Vec::with_capacity(embeds.len());
    for (embed, &slot) in embeds.iter().zip(lot.slots) {
        let start = embed.repeat(hc);
        crate::gpu::res_swap(slot, lot.bytes)?;
        crate::gpu::res_write(&start)?;
        starts.push(start);
    }
    Ok(starts)
}

/// Đọc residual sau lớp cuối: của token cuối, hoặc của mọi token khi đang ở lượt kiểm.
fn read_residual(cx: &ChunkRun<'_>, seq: &mut ExpSequence) -> Result<(), ExpError> {
    if seq.verify.active == 0 {
        crate::gpu::res_read(&mut seq.state.residual)?;
        return Ok(());
    }
    let rows = &mut seq.verify.residuals;
    rows.resize(cx.n * cx.width, 0.);
    if let Some(ptr) = cx.packed {
        crate::gpu::dev_read(ptr, rows)?;
    } else {
        for (&ptr, row) in cx.slots.iter().zip(rows.chunks_exact_mut(cx.width)) {
            crate::gpu::dev_read(ptr, row)?;
        }
    }
    seq.state
        .residual
        .copy_from_slice(&rows[(cx.n - 1) * cx.width..]);
    Ok(())
}
