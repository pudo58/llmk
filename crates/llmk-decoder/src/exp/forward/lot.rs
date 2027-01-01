//! Lượt kiểm theo lô có tiếp sức: mọi token của lượt qua từng lớp cùng nhau, host không đợi giữa
//! các lớp. Xem `gpu/drv/lot.rs`.

use super::super::attn;
use super::super::weights::LayerWeights;
use super::flow::FlowLayers;
use super::relay::RelaySteps;
use super::*;

pub(super) trait LotSteps {
    /// Như `verify_chunk`. `None`: không chạy được đường này, chưa đổi trạng thái nào.
    fn verify_lot(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
    ) -> Result<Option<Verified>, ExpError>;

    /// Attention ở mọi vị trí của lượt cùng một kiểu: `Some(các lớp CPU phải chọn khối)`.
    fn lot_picks(&self, state: &ExpState, n: usize) -> Option<Vec<usize>>;

    /// Xếp lệnh của cả lượt rồi đọc đầu ra HC cuối của từng token. `res` là residual trên card.
    fn lot_queue(
        &self,
        state: &mut ExpState,
        session: &Session,
        marks: &mut [super::super::state::StateMark],
        embeds: &[Vec<f32>],
        ples: &[Option<Vec<f32>>],
        res: u64,
    ) -> Result<Vec<Vec<f32>>, ExpError>;

    /// PLE của lớp có PLE, tính trên host cho cả lô.
    fn lot_ple(
        &self,
        state: &mut ExpState,
        session: &Session,
        marks: &mut [super::super::state::StateMark],
        lw: &LayerWeights,
        ples: &[Option<Vec<f32>>],
        res: u64,
    ) -> Result<(), ExpError>;

    /// Ghi sổ cache card của `keep` token đầu trong lượt `n` token, lần lượt như các bước một token.
    fn lot_settle(
        &self,
        seq: &mut ExpSequence,
        session: &Session,
        n: usize,
        keep: usize,
    ) -> Result<(), ExpError>;
}

impl LotSteps for ExpModel {
    fn lot_picks(&self, state: &ExpState, n: usize) -> Option<Vec<usize>> {
        let mut picks = Vec::new();
        for (layer, lw) in self.weights.layers.iter().enumerate() {
            let BlockWeights::Attn(w) = &lw.block else {
                continue;
            };
            let first = attn::relay_kind(&self.cfg, state, layer, w, 0)?;
            if attn::relay_kind(&self.cfg, state, layer, w, n - 1) != Some(first) {
                return None;
            }
            if first {
                picks.push(layer);
            }
        }
        Some(picks)
    }

    fn verify_lot(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
    ) -> Result<Option<Verified>, ExpError> {
        use llmk_consts::decoder::decode::VERIFY_MAX;
        let cfg = &self.cfg;
        let n = tokens.len();
        if cfg.rank == 0
            || n > VERIFY_MAX + 1
            || !self.relay_ready(session)
            || !self.weights.layers.iter().all(|lw| lw.ffn.one_type())
        {
            return Ok(None);
        }
        let Some(layers) = self.lot_picks(&seq.state, n) else {
            return Ok(None);
        };
        if !self.flow_begin(&seq.state, n)?.mode.relay {
            return Ok(None);
        }
        let Some(true) = crate::gpu::seq_save(n - 1, &mut seq.verify.dev_kv)? else {
            return Ok(None);
        };
        let Some(res) = crate::gpu::lot_begin(n, (cfg.hc, cfg.hidden, cfg.rank))? else {
            return Ok(None);
        };
        let ples: Vec<Option<Vec<f32>>> = match self.ple_table {
            Some(table) => {
                super::super::ple::gather_many(session, table, cfg, &seq.state.tokens, tokens)?
                    .into_iter()
                    .map(Some)
                    .collect()
            }
            None => vec![None; n],
        };
        let base = seq.state.tokens.len();
        let tick = profile_enabled().then(std::time::Instant::now);
        let ExpSequence { state, verify, .. } = seq;
        if verify.rows.len() < n {
            verify.rows.resize_with(n, Default::default);
        }
        let marks = &mut verify.rows[..n - 1];
        for (t, row) in marks.iter_mut().enumerate() {
            row.prepare(state, t + 1);
        }
        let mut picks = attn::Picks::take(state, layers.into_iter());
        let session: &Session = session;
        let slots = state.k_cache.len();
        let ran = self.relay_run(
            session,
            cfg.n_layers * n,
            |ram, port, stop| {
                super::super::ffn::lot_serve(
                    ram,
                    cfg,
                    &self.weights.layers,
                    port,
                    (&mut picks, slots),
                    n,
                    stop,
                )
            },
            || self.lot_queue(state, session, marks, embeds, &ples, res),
        );
        for (t, row) in marks.iter_mut().enumerate() {
            row.attention_rows(state, &picks, base + t + 1, cfg);
        }
        picks.put_back(state);
        let Some(heads) = ran? else {
            return Ok(None);
        };
        verify.routes = self.flow_read(state);
        state.tokens.extend_from_slice(tokens);
        if let Some(tick) = tick {
            eprintln!(
                "LLMK_PROFILE lot={n} lot_ms={:.1} {} {}",
                tick.elapsed().as_secs_f64() * 1000.0,
                crate::gpu::profile_note(),
                super::super::ffn::moe_note(),
            );
        }
        let mark = SeqMark {
            prefix: true,
            n,
            host: false,
            relay: true,
        };
        Ok(Some((mark, heads)))
    }

    fn lot_queue(
        &self,
        state: &mut ExpState,
        session: &Session,
        marks: &mut [super::super::state::StateMark],
        embeds: &[Vec<f32>],
        ples: &[Option<Vec<f32>>],
        res: u64,
    ) -> Result<Vec<Vec<f32>>, ExpError> {
        let cfg = &self.cfg;
        let n = embeds.len();
        let start: Vec<f32> = embeds.iter().flat_map(|e| e.repeat(cfg.hc)).collect();
        crate::gpu::dev_write(res, &start)?;
        let x = crate::gpu::lot_x()?;
        let base = state.tokens.len();
        let tables: Vec<Vec<f32>> = (0..n).map(|t| attn::rope_row(cfg, base + t)).collect();
        for (layer, lw) in self.weights.layers.iter().enumerate() {
            if lw.ple.is_some() {
                self.lot_ple(state, session, marks, lw, ples, res)?;
            }
            crate::gpu::lot_hc(&hc_job(session, cfg, &lw.hc_attn, true))?;
            match &lw.block {
                BlockWeights::Delta(w) => {
                    let job = super::super::deltanet::chunk_job(session, cfg, state, layer, w, x)
                        .ok_or_else(|| {
                        ExpError::Layout(llmk_env::text!(
                            "DeltaNet lớp {layer} rời card",
                            "DeltaNet layer {layer} left the card"
                        ))
                    })?;
                    crate::gpu::lot_delta(&job, n)?;
                }
                BlockWeights::Attn(w) => {
                    let pick = attn::relay_kind(cfg, state, layer, w, 0) == Some(true);
                    attn::lot_step(session, cfg, state, layer, w, x, pick, &tables)?;
                }
            }
            crate::gpu::lot_hc(&hc_job(session, cfg, &lw.hc_ffn, true))?;
            super::super::ffn::lot_moe(session, cfg, layer, &lw.ffn)?;
        }
        crate::gpu::lot_hc(&hc_job(session, cfg, &self.weights.head, false))?;
        crate::gpu::flow_close()?;
        let mut out = vec![0f32; n * cfg.hidden];
        crate::gpu::lot_read(&mut out)?;
        Ok(out.chunks_exact(cfg.hidden).map(<[f32]>::to_vec).collect())
    }

    fn lot_ple(
        &self,
        state: &mut ExpState,
        session: &Session,
        marks: &mut [super::super::state::StateMark],
        lw: &LayerWeights,
        ples: &[Option<Vec<f32>>],
        res: u64,
    ) -> Result<(), ExpError> {
        let cfg = &self.cfg;
        let Some(pw) = &lw.ple else {
            return Ok(());
        };
        let (keys, values) =
            super::super::ple::batch_kv(session, cfg, pw, ples)?.ok_or_else(|| {
                ExpError::Layout(
                    llmk_env::tr!("PLE của lô không ở card", "batch PLE is not on the card").into(),
                )
            })?;
        let mut residuals = vec![0f32; ples.len() * cfg.hc * cfg.hidden];
        crate::gpu::dev_read(res, &mut residuals)?;
        super::super::ple::apply_batch(cfg, state, pw, &keys, &values, &mut residuals, marks)?;
        Ok(crate::gpu::dev_write(res, &residuals)?)
    }

    fn lot_settle(
        &self,
        seq: &mut ExpSequence,
        session: &Session,
        n: usize,
        keep: usize,
    ) -> Result<(), ExpError> {
        let routes = std::mem::take(&mut seq.verify.routes);
        let mut run = || -> Result<(), ExpError> {
            for t in 0..keep {
                seq.admission.clock += 1;
                if let Some(cache) = &mut seq.decode_cache {
                    cache.begin_token();
                }
                for (layer, lw) in self.weights.layers.iter().enumerate() {
                    let rb = routes.get(layer * n + t).ok_or_else(|| {
                        ExpError::Layout(
                            llmk_env::tr!(
                                "thiếu kết quả router của lượt",
                                "missing router result for the turn"
                            )
                            .into(),
                        )
                    })?;
                    super::super::ffn::relay_settle(
                        session,
                        &self.cfg,
                        layer,
                        &lw.ffn,
                        rb,
                        seq.decode_cache.as_mut(),
                        &mut seq.admission,
                    )?;
                }
            }
            Ok(())
        };
        let done = run();
        crate::gpu::relay_end();
        done
    }
}
