//! Khối (DeltaNet hoặc attention) của một lớp trong lô prefill: lô trước, rồi các token còn lại.

use super::super::attn::{self, IdxPre};
use super::super::deltanet;
use super::super::weights::DeltaWeights;
use super::chunk_layer::LayerRun;
use super::chunk_run::{ChunkRun, gains_rows, since};
use super::*;
use crate::exp::path_stats::BlockPath;

/// Việc đã làm cho cả lô trước vòng từng token.
#[derive(Default)]
struct Ready {
    /// HC trước khối của mọi token nằm trong `ffbuf`.
    hc: bool,
    /// q và khoá indexer của các token từ chỉ số này trở đi.
    idx: Option<(usize, IdxPre)>,
}

impl LayerRun<'_> {
    /// Khối của lớp cho cả lô, gồm combine vào residual. Trả đường đã đi.
    pub(super) fn block(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
    ) -> Result<BlockPath, ExpError> {
        let pass = self.pass1(cx, seq, session)?;
        if pass.block_done {
            return Ok(BlockPath::DeltaBatch);
        }
        if self.attn_lot(cx, seq, session)? || self.attn_host_lot(cx, seq, session)? {
            return Ok(BlockPath::AttnBatch);
        }
        if let (Some(all), BlockWeights::Delta(w)) = (pass.d2.as_deref(), &self.lw.block) {
            if !self.delta_late(cx, seq, session, w, all, pass.qpre)? {
                self.each_token(cx, seq, session, |cx, seq, session, t| {
                    self.delta_tail(cx, seq, session, w, (all, pass.qpre), t)
                })?;
            }
            return Ok(BlockPath::DeltaTwoPass);
        }
        let ready = self.block_ready(cx, session)?;
        self.each_token(cx, seq, session, |cx, seq, session, t| {
            self.block_token(cx, seq, session, &ready, t)
        })?;
        Ok(BlockPath::Token)
    }

    /// Gọi `step` cho từng token theo thứ tự, với chuỗi và residual của token đó. Lượt kiểm lưu
    /// trạng thái sau mỗi token để lùi được về đó.
    fn each_token(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        mut step: impl FnMut(
            &mut ChunkRun<'_>,
            &mut ExpSequence,
            &mut Session,
            usize,
        ) -> Result<(), ExpError>,
    ) -> Result<(), ExpError> {
        for t in 0..cx.n {
            seq.state.tokens.truncate(cx.base);
            seq.state.tokens.extend_from_slice(&cx.tokens[..t]);
            crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
            step(cx, seq, session, t)?;
            if t < seq.verify.active {
                if let Some(slot) = seq.state.attn_slot[self.layer] {
                    seq.verify.rows[t].attention(&seq.state, slot);
                } else if let Some(slot) = seq.state.linear_slot[self.layer] {
                    crate::gpu::seq_slot(t, slot, seq.state.ssm_s.len())?;
                }
            }
        }
        Ok(())
    }

    /// D5: lượt 2 DeltaNet khi lượt 1 đã có qkv cả lô: phần tuần tự của mọi token trong một lần gọi
    /// runtime, rồi `proj` và combine một lần cho cả lô (residual các token độc lập trong một
    /// lớp, chỉ state DeltaNet là tuần tự). `false`: chưa xếp gì.
    fn delta_late(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &ExpSequence,
        session: &Session,
        w: &DeltaWeights,
        all: &[f32],
        qpre: u64,
    ) -> Result<bool, ExpError> {
        let (cfg, state, layer) = (&self.model.cfg, &seq.state, self.layer);
        if qpre == 0 || !deltanet::chunk_proj_ready(session, cfg, state, layer, w) {
            return Ok(false);
        }
        if cx.obuf == 0 {
            cx.obuf = cx.tmp.alloc(cx.n * cx.orow)?;
        }
        let tick = cx.tick();
        let (ba, inject) = all.split_at(cx.n * cx.nba);
        let save = seq.verify.active != 0;
        let io = (qpre, cx.obuf);
        deltanet::chunk_tails(session, cfg, state, layer, w, ba, cx.n, io, save)?;
        gains_rows(inject, cx.hcp, &mut cx.tok_gains, cx.hc);
        deltanet::chunk_proj(session, cfg, state, layer, w, cx.n, (cx.obuf, cx.ys))?;
        cx.combine_block()?;
        cx.linear_t += since(tick);
        Ok(true)
    }

    /// Lượt 2 DeltaNet của token `t` và combine. `all`: `ba` và inject của lượt 1.
    fn delta_tail(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &ExpSequence,
        session: &Session,
        w: &DeltaWeights,
        (all, qpre): (&[f32], u64),
        t: usize,
    ) -> Result<(), ExpError> {
        let tick = cx.tick();
        let xt = cx.d2buf + (t * cx.hidden * 4) as u64;
        let ba = &all[t * cx.nba..(t + 1) * cx.nba];
        let qkv = if qpre != 0 {
            qpre + (t * cx.qrow) as u64
        } else {
            0
        };
        let cfg = &self.model.cfg;
        let y = deltanet::chunk_tail(session, cfg, &seq.state, self.layer, w, xt, ba, qkv)?;
        let io = cx.n * cx.nba + t * cx.hcp;
        cx.inject.copy_from_slice(&all[io..io + cx.hc]);
        cx.combine_one(y, None)?;
        cx.linear_t += since(tick);
        Ok(())
    }

    /// HC trước khối của cả lô, và với attention có indexer thì q/khoá indexer của các token quá
    /// `indexer_topk` vị trí (một lần đợi card).
    fn block_ready(&self, cx: &mut ChunkRun<'_>, session: &Session) -> Result<Ready, ExpError> {
        let cfg = &self.model.cfg;
        let mut ready = Ready::default();
        if !self.whole_hc() {
            return Ok(ready);
        }
        let out = cx.mix_out()?;
        ready.hc = cx.hc_lot(session, cfg, &self.lw.hc_attn, out, cx.hc_mma)?;
        let from = cfg.indexer_topk.saturating_sub(cx.base);
        if let (true, BlockWeights::Attn(w)) = (ready.hc, &self.lw.block)
            && w.plan.compress > 1
            && from < cx.n
        {
            let tick = cx.tick();
            let (x, row, ..) = out;
            let x = x + (from * row * 4) as u64;
            let rows = attn::indexer_batch(session, cfg, w, x, row, cx.n - from)?;
            ready.idx = rows.map(|rows| (from, rows));
            cx.attn_t += since(tick);
        }
        Ok(ready)
    }

    /// Cả khối của token `t` như decode: PLE, HC, khối trên card (không nhận thì trên host), combine.
    fn block_token(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        ready: &Ready,
        t: usize,
    ) -> Result<(), ExpError> {
        let (cfg, layer) = (&self.model.cfg, self.layer);
        self.ple_token(cx, seq, session, t)?;
        let x_dev = if ready.hc {
            let tick = cx.tick();
            let x = cx.mixed_row(t)?;
            cx.hc_t += since(tick);
            x
        } else {
            let word = llmk_env::tr!("lớp", "layer");
            let what = format_args!("HC {word} {layer}");
            cx.hc_one(session, cfg, &self.lw.hc_attn, what)?
        };
        let tick = cx.tick();
        let (state, inject) = (&mut seq.state, &mut cx.inject);
        let queued = match &self.lw.block {
            BlockWeights::Delta(w) => {
                deltanet::step_dev(session, cfg, state, layer, w, x_dev, inject)?
            }
            BlockWeights::Attn(w) => {
                let (qd, kd) = (cfg.indexer_heads * cfg.indexer_dim, cfg.indexer_dim);
                let pre = ready.idx.as_ref().and_then(|(from, (q, k))| {
                    let i = t.checked_sub(*from)?;
                    Some((&q[i * qd..(i + 1) * qd], &k[i * kd..(i + 1) * kd]))
                });
                attn::step_dev_pre(session, cfg, state, layer, w, x_dev, inject, pre, false)?
            }
        };
        match queued {
            Some(y) => {
                gains_of(&cx.inject, &mut cx.gains);
                let bias = self.lw.block.out_bias();
                crate::gpu::combine(y, None, bias, &cx.gains, cx.hidden)?;
            }
            None => {
                let mut x = vec![0f32; cx.hidden];
                crate::gpu::mix_read(&mut cx.inject, Some(&mut x))?;
                let host = self.lw.block.host_step(session, cfg, state, layer, &x)?;
                cx.combine_one(0, Some(&host))?;
            }
        }
        let spent = since(tick);
        if cfg.recurrent[layer] {
            cx.linear_t += spent;
        } else {
            cx.attn_t += spent;
        }
        Ok(())
    }
}
