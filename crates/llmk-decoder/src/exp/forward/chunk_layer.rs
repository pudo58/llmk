//! Các bước theo lớp của một lô prefill trên card, gọi từ `chunk_dev` theo đúng thứ tự cũ.

use super::super::weights::LayerWeights;
use super::*;

impl ExpModel {
    /// Bước 7: key/value PLE của cả lô bằng GEMM, rồi PLE của mọi token trước vòng token.
    /// Trả `true` khi PLE của lớp đã chạy xong cho cả lô.
    pub(super) fn chunk_ple(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        lw: &LayerWeights,
        ples: &[Option<Vec<f32>>],
    ) -> Result<bool, ExpError> {
        let cfg = &self.cfg;
        // Bước 7: GEMV key/value PLE chỉ phụ thuộc token, nên cả lô gộp thành GEMM.
        let ple_kv = if self.plan.ple_batch
            && let Some(pw) = &lw.ple
        {
            let tick = cx.profile.then(std::time::Instant::now);
            let kv = super::super::ple::batch_kv(session, cfg, pw, ples)?;
            if let Some(tick) = tick {
                cx.ple_t += tick.elapsed();
            }
            kv
        } else {
            None
        };
        // Có key/value của cả lô thì PLE chạy hết các token trước vòng token (residual từng
        // token độc lập, lịch sử conv PLE vẫn theo thứ tự token), nên chỉ đợi card một lần.
        let done = if let (Some((keys, values)), Some(pw)) = (&ple_kv, &lw.ple) {
            let tick = cx.profile.then(std::time::Instant::now);
            let mut residuals = vec![0f32; cx.n * cx.width];
            if let Some(base_ptr) = cx.packed {
                // `dev_read` chạy combine đang treo của token cuối trước khi đợi stream.
                crate::gpu::dev_read(base_ptr, &mut residuals)?;
            } else {
                for t in 0..cx.n {
                    crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
                    crate::gpu::res_read(&mut residuals[t * cx.width..(t + 1) * cx.width])?;
                }
            }
            super::super::ple::apply_batch(cfg, &mut seq.state, pw, keys, values, &mut residuals)?;
            if let Some(base_ptr) = cx.packed {
                crate::gpu::dev_write(base_ptr, &residuals)?;
                crate::gpu::res_swap(cx.slots[cx.n - 1], cx.bytes)?;
            } else {
                for t in 0..cx.n {
                    crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
                    crate::gpu::res_write(&residuals[t * cx.width..(t + 1) * cx.width])?;
                }
            }
            if let Some(tick) = tick {
                cx.ple_t += tick.elapsed();
            }
            true
        } else {
            false
        };
        Ok(done)
    }

    /// M4: DeltaNet hai lượt, lượt 1 cho mọi token (HC, `ba = beta·x`, hoặc cả khối dense).
    // `t` vừa chỉ hàng PLE vừa là số token đã qua của chuỗi.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    pub(super) fn chunk_pass1(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        layer: usize,
        lw: &LayerWeights,
        ples: &[Option<Vec<f32>>],
        ple_done: bool,
    ) -> Result<Pass1, ExpError> {
        let cfg = &self.cfg;
        // M4: DeltaNet hai lượt. Lượt 1 (mọi token): PLE, HC, `ba = beta·x`; giữ `x` và
        // `inject` trên card. Một lần đọc cho cả lớp, rồi lượt 2 chạy phần tuần tự.
        let mut d2: Option<Vec<f32>> = None;
        let mut qpre = 0u64;
        let d2w = match &lw.block {
            BlockWeights::Delta(w)
                if self.plan.delta_batch
                    && super::super::deltanet::chunk_ready(session, cfg, &seq.state, layer, w) =>
            {
                Some(w)
            }
            _ => None,
        };
        let mut block_done = false;
        if let Some(w) = d2w {
            {
                if cx.d2buf == 0 {
                    cx.d2buf = cx.tmp.alloc(cx.n * self.plan.bytes.delta)?;
                }
                let bab = cx.d2buf + (cx.n * cx.hidden * 4) as u64;
                let ib = bab + (cx.n * cx.nba * 4) as u64;
                // Bước 8: HC attention của cả lô trong vài launch (residual các token độc lập,
                // PLE của lớp đã chạy trước vòng token).
                let hc_done = if self.plan.hc_batch && (ple_done || lw.ple.is_none()) {
                    let tick = cx.profile.then(std::time::Instant::now);
                    let ok = crate::gpu::hc_batch(
                        &hc_job(session, cfg, &lw.hc_attn, true),
                        cx.slots,
                        (cx.d2buf, cx.hidden, ib, cx.hcp),
                        cx.hc_mma,
                    )?;
                    if let Some(tick) = tick {
                        cx.hc_t += tick.elapsed();
                    }
                    ok
                } else {
                    false
                };
                if w.dense && hc_done && cx.dense.stage > 0 {
                    let tick = cx.profile.then(std::time::Instant::now);
                    let job = super::super::deltanet::chunk_job(
                        session, cfg, &seq.state, layer, w, cx.d2buf,
                    )
                    .ok_or_else(|| ExpError::Layout("thiếu trọng số DeltaNet".into()))?;
                    let mut all = vec![0.; cx.n * (cx.nba + cx.hcp)];
                    if crate::gpu::delta_dense(&mut cx.dense, &job, cx.n, bab, &mut all, cx.ys)? {
                        for (inj, gain) in all[cx.n * cx.nba..]
                            .chunks_exact(cx.hcp)
                            .zip(cx.tok_gains.chunks_exact_mut(cx.hc))
                        {
                            gains_of(&inj[..cx.hc], gain);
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
                        cx.dense_layers[0] += 1;
                        block_done = true;
                    }
                    if let Some(tick) = tick {
                        cx.linear_t += tick.elapsed();
                    }
                }
                // D5: lô nhỏ (lượt kiểm, lô lẻ): `ba` và `qkv` của mọi token bằng hai GEMM,
                // trọng số đọc một lần cho cả lô. Lượt 2 chỉ chép hàng qkv của token.
                if !block_done && hc_done && cx.n <= DELTA_PRE_MAX {
                    let tick = cx.profile.then(std::time::Instant::now);
                    if cx.qbuf == 0 {
                        cx.qbuf = cx.tmp.alloc(cx.n * cx.qrow)?;
                    }
                    if super::super::deltanet::chunk_pre(
                        session,
                        cfg,
                        &seq.state,
                        layer,
                        w,
                        (cx.d2buf, cx.n),
                        (bab, cx.qbuf),
                    )? {
                        let mut all = vec![0f32; cx.n * (cx.nba + cx.hcp)];
                        crate::gpu::dev_read(bab, &mut all)?;
                        d2 = Some(all);
                        qpre = cx.qbuf;
                    }
                    if let Some(tick) = tick {
                        cx.linear_t += tick.elapsed();
                    }
                }
                if !block_done && d2.is_none() {
                    for t in 0..cx.n {
                        seq.state.tokens.truncate(cx.base);
                        seq.state.tokens.extend_from_slice(&cx.tokens[..t]);
                        crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
                        let xt = cx.d2buf + (t * cx.hidden * 4) as u64;
                        if !hc_done {
                            if !ple_done && let Some(pw) = &lw.ple {
                                let ple = ples[t]
                                    .as_deref()
                                    .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                                let tick = cx.profile.then(std::time::Instant::now);
                                crate::gpu::res_read(&mut seq.state.residual)?;
                                super::super::ple::apply(session, cfg, &mut seq.state, pw, ple)?;
                                crate::gpu::res_write(&seq.state.residual)?;
                                if let Some(tick) = tick {
                                    cx.ple_t += tick.elapsed();
                                }
                            }
                            let tick = cx.profile.then(std::time::Instant::now);
                            let x_dev =
                                hc_dev(session, cfg, &lw.hc_attn, true)?.ok_or_else(|| {
                                    ExpError::Layout(format!("HC lớp {layer} rời card"))
                                })?;
                            if let Some(tick) = tick {
                                cx.hc_t += tick.elapsed();
                            }
                            crate::gpu::dev_copy(xt, x_dev, cx.hidden * 4)?;
                            let inj = crate::gpu::hc_inject_ptr();
                            if inj == 0 {
                                return Err(ExpError::Layout("thiếu inject HC".into()));
                            }
                            crate::gpu::dev_copy(ib + (t * cx.hcp * 4) as u64, inj, cx.hc * 4)?;
                        }
                        let tick = cx.profile.then(std::time::Instant::now);
                        super::super::deltanet::chunk_ba(
                            session,
                            cfg,
                            &seq.state,
                            layer,
                            w,
                            xt,
                            bab + (t * cx.nba * 4) as u64,
                        )?;
                        if let Some(tick) = tick {
                            cx.linear_t += tick.elapsed();
                        }
                    }
                    let tick = cx.profile.then(std::time::Instant::now);
                    let mut all = vec![0f32; cx.n * (cx.nba + cx.hcp)];
                    crate::gpu::dev_read(bab, &mut all)?;
                    if let Some(tick) = tick {
                        cx.linear_t += tick.elapsed();
                    }
                    d2 = Some(all);
                }
            }
        }
        Ok(Pass1 {
            d2,
            qpre,
            block_done,
        })
    }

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
        if cx.dense.stage >= 5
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
                if super::super::attn::dense_batch(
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
                )? {
                    crate::gpu::dev_read(cx.injbuf, &mut cx.tok_inj)?;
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

    /// Khối của lớp cho các token chưa xong ở bước trước: HC trước khối theo lô, q/khoá
    /// indexer, phần tuần tự DeltaNet hoặc attention từng token, `proj` hoãn.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn chunk_block(
        &self,
        cx: &mut ChunkRun<'_>,
        seq: &mut ExpSequence,
        session: &mut Session,
        layer: usize,
        lw: &LayerWeights,
        ples: &[Option<Vec<f32>>],
        ple_done: bool,
        pass: Pass1,
    ) -> Result<(), ExpError> {
        let cfg = &self.cfg;
        let Pass1 {
            d2,
            qpre,
            block_done,
        } = pass;
        let bw = cx.hc + cx.hidden;
        let blk_hc = if !block_done
            && d2.is_none()
            && self.plan.hc_batch
            && (ple_done || lw.ple.is_none())
        {
            if cx.ffbuf == 0 {
                cx.ffbuf = cx.tmp.alloc(cx.n * self.plan.bytes.hc_mix)?;
            }
            let tick = cx.profile.then(std::time::Instant::now);
            let ok = crate::gpu::hc_batch(
                &hc_job(session, cfg, &lw.hc_attn, true),
                cx.slots,
                (cx.ffbuf + (cx.hc * 4) as u64, bw, cx.ffbuf, bw),
                cx.hc_mma,
            )?;
            if let Some(tick) = tick {
                cx.hc_t += tick.elapsed();
            }
            ok
        } else {
            false
        };
        let mut idx_pre: Option<(usize, super::super::attn::IdxPre)> = None;
        if let (true, true, BlockWeights::Attn(w)) = (blk_hc, self.plan.idx_batch, &lw.block) {
            let compress = w.plan.compress;
            let t0 = cfg.indexer_topk.saturating_sub(cx.base);
            if compress > 1 && t0 < cx.n {
                let tick = cx.profile.then(std::time::Instant::now);
                idx_pre = super::super::attn::indexer_batch(
                    session,
                    cfg,
                    w,
                    cx.ffbuf + ((t0 * bw + cx.hc) * 4) as u64,
                    bw,
                    cx.n - t0,
                )?
                .map(|kv| (t0, kv));
                if let Some(tick) = tick {
                    cx.attn_t += tick.elapsed();
                }
            }
        }
        let qd = cfg.indexer_heads * cfg.indexer_dim;
        let kd = cfg.indexer_dim;
        // D5: lô nhỏ đã có qkv cả lô thì `proj` và combine của khối cũng chạy một lần cho
        // cả lô. Residual các token độc lập trong một lớp, chỉ state DeltaNet là tuần tự.
        let proj_late = match &lw.block {
            BlockWeights::Delta(w) if d2.is_some() && qpre != 0 => {
                super::super::deltanet::chunk_proj_ready(session, cfg, &seq.state, layer, w)
            }
            _ => false,
        };
        if proj_late && cx.obuf == 0 {
            cx.obuf = cx.tmp.alloc(cx.n * cx.orow)?;
        }
        // Khi `proj` hoãn, phần tuần tự của mọi token xếp trong một lần gọi runtime.
        let mut tails_done = false;
        if proj_late && let (Some(all), BlockWeights::Delta(w)) = (d2.as_deref(), &lw.block) {
            let tick = cx.profile.then(std::time::Instant::now);
            super::super::deltanet::chunk_tails(
                session,
                cfg,
                &seq.state,
                layer,
                w,
                &all[..cx.n * cx.nba],
                cx.n,
                (qpre, cx.obuf),
            )?;
            for t in 0..cx.n {
                let io = cx.n * cx.nba + t * cx.hcp;
                gains_of(
                    &all[io..io + cx.hc],
                    &mut cx.tok_gains[t * cx.hc..(t + 1) * cx.hc],
                );
            }
            tails_done = true;
            if let Some(tick) = tick {
                cx.linear_t += tick.elapsed();
            }
        }
        for t in 0..if block_done || tails_done { 0 } else { cx.n } {
            seq.state.tokens.truncate(cx.base);
            seq.state.tokens.extend_from_slice(&cx.tokens[..t]);
            crate::gpu::res_swap(cx.slots[t], cx.bytes)?;
            if let (Some(all), BlockWeights::Delta(w)) = (d2.as_deref(), &lw.block) {
                let tick = cx.profile.then(std::time::Instant::now);
                let xt = cx.d2buf + (t * cx.hidden * 4) as u64;
                let y = super::super::deltanet::chunk_tail(
                    session,
                    cfg,
                    &seq.state,
                    layer,
                    w,
                    xt,
                    &all[t * cx.nba..(t + 1) * cx.nba],
                    if qpre != 0 {
                        qpre + (t * cx.qrow) as u64
                    } else {
                        0
                    },
                    if proj_late {
                        cx.obuf + (t * cx.orow) as u64
                    } else {
                        0
                    },
                )?;
                let io = cx.n * cx.nba + t * cx.hcp;
                cx.inject.copy_from_slice(&all[io..io + cx.hc]);
                if proj_late {
                    gains_of(&cx.inject, &mut cx.tok_gains[t * cx.hc..(t + 1) * cx.hc]);
                } else {
                    gains_of(&cx.inject, &mut cx.gains);
                    crate::gpu::combine(y, None, None, &cx.gains, cx.hidden)?;
                }
                if let Some(tick) = tick {
                    cx.linear_t += tick.elapsed();
                }
            } else {
                if !ple_done && let Some(pw) = &lw.ple {
                    let ple = ples[t]
                        .as_deref()
                        .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                    let tick = cx.profile.then(std::time::Instant::now);
                    crate::gpu::res_read(&mut seq.state.residual)?;
                    super::super::ple::apply(session, cfg, &mut seq.state, pw, ple)?;
                    crate::gpu::res_write(&seq.state.residual)?;
                    if let Some(tick) = tick {
                        cx.ple_t += tick.elapsed();
                    }
                }
                let tick = cx.profile.then(std::time::Instant::now);
                let x_dev = if blk_hc {
                    let dst = crate::gpu::hc_inject_ptr();
                    if dst == 0 {
                        return Err(ExpError::Layout("thiếu chỗ HC trên card".into()));
                    }
                    crate::gpu::dev_copy(dst, cx.ffbuf + (t * bw * 4) as u64, bw * 4)?;
                    dst + (cx.hc * 4) as u64
                } else {
                    hc_dev(session, cfg, &lw.hc_attn, true)?
                        .ok_or_else(|| ExpError::Layout(format!("HC lớp {layer} rời card")))?
                };
                if let Some(tick) = tick {
                    cx.hc_t += tick.elapsed();
                }
                let pre = idx_pre.as_ref().and_then(|(t0, (q, k))| {
                    let i = t.checked_sub(*t0)?;
                    Some((&q[i * qd..(i + 1) * qd], &k[i * kd..(i + 1) * kd]))
                });
                let tick = cx.profile.then(std::time::Instant::now);
                let queued = match &lw.block {
                    BlockWeights::Delta(w) => super::super::deltanet::step_dev(
                        session,
                        cfg,
                        &seq.state,
                        layer,
                        w,
                        x_dev,
                        &mut cx.inject,
                    )?,
                    BlockWeights::Attn(w) => super::super::attn::step_dev_pre(
                        session,
                        cfg,
                        &mut seq.state,
                        layer,
                        w,
                        x_dev,
                        &mut cx.inject,
                        pre,
                    )?,
                };
                match queued {
                    Some(y) => {
                        gains_of(&cx.inject, &mut cx.gains);
                        crate::gpu::combine(y, None, None, &cx.gains, cx.hidden)?;
                    }
                    None => {
                        let mut x = vec![0f32; cx.hidden];
                        crate::gpu::mix_read(&mut cx.inject, Some(&mut x))?;
                        let block = lw
                            .block
                            .host_step(session, cfg, &mut seq.state, layer, &x)?;
                        gains_of(&cx.inject, &mut cx.gains);
                        crate::gpu::combine(0, Some(&block), None, &cx.gains, cx.hidden)?;
                    }
                }
                if let Some(tick) = tick {
                    if cfg.recurrent[layer] {
                        cx.linear_t += tick.elapsed();
                    } else {
                        cx.attn_t += tick.elapsed();
                    }
                }
            }
        }
        if proj_late && let BlockWeights::Delta(w) = &lw.block {
            let tick = cx.profile.then(std::time::Instant::now);
            super::super::deltanet::chunk_proj(
                session,
                cfg,
                &seq.state,
                layer,
                w,
                cx.n,
                (cx.obuf, cx.ys),
            )?;
            crate::gpu::combine_batch(
                cx.slots,
                cx.ys,
                0,
                &cx.no_extra,
                &[],
                &cx.tok_gains,
                cx.hidden,
            )?;
            if let Some(tick) = tick {
                cx.linear_t += tick.elapsed();
            }
        }
        Ok(())
    }
}
