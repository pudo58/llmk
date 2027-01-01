//! Một lớp của lô prefill trên card (`LayerRun`): PLE cả lô và lượt 1 của DeltaNet hai lượt.

use super::super::deltanet;
use super::super::weights::{DeltaWeights, LayerWeights};
use super::chunk_run::{ChunkRun, gains_rows, since};
use super::*;

/// Một lớp đang chạy. Các bước theo đúng thứ tự `ple`, `block`, `ffn`; trong một bước, lô đi trước
/// và từng token là đường lùi.
pub(super) struct LayerRun<'a> {
    pub(super) model: &'a ExpModel,
    pub(super) layer: usize,
    pub(super) lw: &'a LayerWeights,
    /// Hàng PLE của từng token.
    pub(super) ples: &'a [Option<Vec<f32>>],
    /// PLE của lớp đã cộng vào residual của mọi token.
    pub(super) ple_done: bool,
}

/// Kết quả lượt 1 DeltaNet của một lớp.
#[derive(Default)]
pub(super) struct Pass1 {
    /// `[n, nba]` số `ba` rồi `[n, hcp]` số inject.
    pub(super) d2: Option<Vec<f32>>,
    /// Hàng `qkv · x` của từng token trên card, 0 khi chưa tính.
    pub(super) qpre: u64,
    pub(super) block_done: bool,
}

impl LayerRun<'_> {
    /// Residual của mọi token đã sẵn sàng cho HC trước khối.
    pub(super) fn whole_hc(&self) -> bool {
        self.ple_done || self.lw.ple.is_none()
    }

    /// Bước 7: key/value PLE của cả lô bằng GEMM, rồi PLE của mọi token trước vòng token (residual
    /// từng token độc lập, lịch sử conv PLE vẫn theo thứ tự token), nên chỉ đợi card một lần.
    /// Trả `true` khi PLE của lớp đã chạy xong cho cả lô.
    pub(super) fn ple(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
    ) -> Result<bool, ExpError> {
        let cfg = &self.model.cfg;
        let Some(pw) = &self.lw.ple else {
            return Ok(false);
        };
        let tick = cx.tick();
        let kv = super::super::ple::batch_kv(session, cfg, pw, self.ples)?;
        cx.ple_t += since(tick);
        let Some((keys, values)) = &kv else {
            return Ok(false);
        };
        let tick = cx.tick();
        let mut residuals = vec![0f32; cx.n * cx.width];
        if let Some(base) = cx.packed {
            // `dev_read` chạy combine đang treo của token cuối trước khi đợi stream.
            crate::gpu::dev_read(base, &mut residuals)?;
        } else {
            for (&slot, row) in cx.slots.iter().zip(residuals.chunks_exact_mut(cx.width)) {
                crate::gpu::res_swap(slot, cx.bytes)?;
                crate::gpu::res_read(row)?;
            }
        }
        super::super::ple::apply_batch(
            cfg,
            &mut seq.state,
            pw,
            keys,
            values,
            &mut residuals,
            &mut seq.verify.rows[..seq.verify.active],
        )?;
        if let Some(base) = cx.packed {
            crate::gpu::dev_write(base, &residuals)?;
            cx.swap_last()?;
        } else {
            for (&slot, row) in cx.slots.iter().zip(residuals.chunks_exact(cx.width)) {
                crate::gpu::res_swap(slot, cx.bytes)?;
                crate::gpu::res_write(row)?;
            }
        }
        cx.ple_t += since(tick);
        Ok(true)
    }

    /// PLE của token `t` khi `ple` không chạy được cho cả lô. Residual đang dùng là của token đó.
    pub(super) fn ple_token(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        t: usize,
    ) -> Result<(), ExpError> {
        let Some(pw) = self.lw.ple.as_ref().filter(|_| !self.ple_done) else {
            return Ok(());
        };
        let ple = self.ples[t]
            .as_deref()
            .ok_or_else(|| ExpError::Layout(llmk_env::tr!("thiếu PLE", "missing PLE").into()))?;
        let tick = cx.tick();
        crate::gpu::res_read(&mut seq.state.residual)?;
        super::super::ple::apply(session, &self.model.cfg, &mut seq.state, pw, ple)?;
        seq.verify.capture_ple(&seq.state, pw.slot, t);
        crate::gpu::res_write(&seq.state.residual)?;
        cx.ple_t += since(tick);
        Ok(())
    }

    /// M4: DeltaNet hai lượt, lượt 1 cho mọi token: HC và `ba = beta·x`, hoặc cả khối dense. `x` và
    /// `inject` ở lại trên card; một lần đọc cho cả lớp, rồi lượt 2 chạy phần tuần tự.
    pub(super) fn pass1(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
    ) -> Result<Pass1, ExpError> {
        let cfg = &self.model.cfg;
        let mut pass = Pass1::default();
        let BlockWeights::Delta(w) = &self.lw.block else {
            return Ok(pass);
        };
        if !deltanet::chunk_ready(session, cfg, &seq.state, self.layer, w) {
            return Ok(pass);
        }
        if cx.d2buf == 0 {
            cx.d2buf = cx.tmp.alloc(cx.n * self.model.plan.bytes.delta)?;
        }
        let bab = cx.d2buf + (cx.n * cx.hidden * 4) as u64;
        let ib = bab + (cx.n * cx.nba * 4) as u64;
        // Bước 8: HC attention của cả lô trong vài launch (residual các token độc lập).
        let out = (cx.d2buf, cx.hidden, ib, cx.hcp);
        let hc_done =
            self.whole_hc() && cx.hc_lot(session, cfg, &self.lw.hc_attn, out, cx.hc_mma)?;
        if w.dense && hc_done && cx.dense.on {
            pass.block_done = self.delta_dense(cx, seq, session, w, bab)?;
        }
        if !pass.block_done && hc_done && cx.n <= DELTA_PRE_MAX {
            pass = self.delta_pre(cx, seq, session, w, bab)?;
        }
        if !pass.block_done && pass.d2.is_none() {
            pass.d2 = Some(self.pass1_tokens(cx, seq, session, w, (bab, ib), hc_done)?);
        }
        Ok(pass)
    }

    /// Cả khối DeltaNet của lô bằng kernel dense, gồm combine. `false`: card không nhận.
    fn delta_dense(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &ExpSequence,
        session: &Session,
        w: &DeltaWeights,
        bab: u64,
    ) -> Result<bool, ExpError> {
        let cfg = &self.model.cfg;
        let tick = cx.tick();
        let job = deltanet::chunk_job(session, cfg, &seq.state, self.layer, w, cx.d2buf)
            .ok_or_else(|| {
                ExpError::Layout(
                    llmk_env::tr!("thiếu trọng số DeltaNet", "missing DeltaNet weights").into(),
                )
            })?;
        let mut all = vec![0.; cx.n * (cx.nba + cx.hcp)];
        let ran = crate::gpu::delta_dense(&mut cx.dense, &job, cx.n, bab, &mut all, cx.ys)?;
        if ran {
            let inject = &all[cx.n * cx.nba..];
            gains_rows(inject, cx.hcp, &mut cx.tok_gains, cx.hc);
            cx.combine_block()?;
            cx.dense_layers[0] += 1;
        }
        cx.linear_t += since(tick);
        Ok(ran)
    }

    /// D5: lô nhỏ (lượt kiểm, lô lẻ): `ba` và `qkv` của mọi token bằng hai GEMM, trọng số đọc một
    /// lần cho cả lô. Lượt 2 chỉ chép hàng qkv của token.
    fn delta_pre(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &ExpSequence,
        session: &Session,
        w: &DeltaWeights,
        bab: u64,
    ) -> Result<Pass1, ExpError> {
        let mut pass = Pass1::default();
        let tick = cx.tick();
        if cx.qbuf == 0 {
            cx.qbuf = cx.tmp.alloc(cx.n * cx.qrow)?;
        }
        let mut all = vec![0f32; cx.n * (cx.nba + cx.hcp)];
        if deltanet::chunk_pre(
            session,
            &self.model.cfg,
            &seq.state,
            self.layer,
            w,
            (cx.d2buf, cx.n),
            (bab, cx.qbuf, &mut all),
        )? {
            pass.d2 = Some(all);
            pass.qpre = cx.qbuf;
        }
        cx.linear_t += since(tick);
        Ok(pass)
    }

    /// Lượt 1 từng token: PLE và HC khi lô chưa chạy được (`hc_done`), rồi `ba`. Đọc `ba` và
    /// inject của mọi token một lần.
    fn pass1_tokens(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        w: &DeltaWeights,
        (bab, ib): (u64, u64),
        hc_done: bool,
    ) -> Result<Vec<f32>, ExpError> {
        let cfg = &self.model.cfg;
        for t in 0..cx.n {
            seq.state.tokens.truncate(cx.base);
            seq.state.tokens.extend_from_slice(&cx.tokens[..t]);
            crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
            let xt = cx.d2buf + (t * cx.hidden * 4) as u64;
            if !hc_done {
                self.ple_token(cx, seq, session, t)?;
                let word = llmk_env::tr!("lớp", "layer");
                let what = format_args!("HC {word} {}", self.layer);
                let x_dev = cx.hc_one(session, cfg, &self.lw.hc_attn, what)?;
                crate::gpu::dev_copy(xt, x_dev, cx.hidden * 4)?;
                let inj = crate::gpu::hc_inject_ptr();
                if inj == 0 {
                    return Err(ExpError::Layout(
                        llmk_env::tr!("thiếu inject HC", "missing HC inject").into(),
                    ));
                }
                crate::gpu::dev_copy(ib + (t * cx.hcp * 4) as u64, inj, cx.hc * 4)?;
            }
            let tick = cx.tick();
            let ba = bab + (t * cx.nba * 4) as u64;
            deltanet::chunk_ba(session, cfg, &seq.state, self.layer, w, xt, ba)?;
            cx.linear_t += since(tick);
        }
        let tick = cx.tick();
        let mut all = vec![0f32; cx.n * (cx.nba + cx.hcp)];
        crate::gpu::dev_read(bab, &mut all)?;
        cx.linear_t += since(tick);
        Ok(all)
    }
}
