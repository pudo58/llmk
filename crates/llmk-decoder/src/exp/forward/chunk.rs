//! Một lô prefill trên card (`chunk_dev`).

use super::*;
use crate::exp::path_stats::BlockPath;

/// Trạng thái một lô prefill trên card: đầu vào, vùng tạm cấp lười và bộ đếm thời gian.
///
/// `dense` đứng trước `tmp`: khi thoát do lỗi, workspace dense được trả trước rồi `tmp` mới đợi
/// stream và giải phóng (đúng thứ tự huỷ của các biến cục bộ trước đây). `ChunkRun` sống trong
/// `chunk_dev` sau `starts`, nên huỷ trước khi host bỏ residual đầu.
pub(super) struct ChunkRun<'a> {
    pub(super) dense: crate::gpu::DenseBatch,
    pub(super) rope: Option<(usize, Vec<f32>)>,
    /// D3: vùng tạm cấp lười trong lô.
    pub(super) tmp: DevBufs,
    pub(super) n: usize,
    pub(super) hidden: usize,
    pub(super) hc: usize,
    pub(super) base: usize,
    pub(super) profile: bool,
    pub(super) width: usize,
    pub(super) packed: Option<u64>,
    pub(super) ple_t: std::time::Duration,
    pub(super) hc_t: std::time::Duration,
    pub(super) linear_t: std::time::Duration,
    pub(super) attn_t: std::time::Duration,
    pub(super) moe_t: std::time::Duration,
    pub(super) inject: Vec<f32>,
    pub(super) gains: Vec<f32>,
    pub(super) tok_gains: Vec<f32>,
    /// M3: ô device cho kết quả router hoãn của từng token (cấp ở lần route đầu).
    pub(super) rslots: u64,
    pub(super) rslot_bytes: usize,
    /// Bước 8: [inject | mixed] của HC trước FFN theo lô, mỗi token.
    pub(super) ffbuf: u64,
    pub(super) gbuf: u64,
    /// Bước A2: mixed (`[n, hidden]`) và inject (`[n, hc]`) của HC trước FFN cho router theo lô.
    pub(super) xbuf: u64,
    pub(super) injbuf: u64,
    pub(super) tok_inj: Vec<f32>,
    /// M4: buffer device của DeltaNet hai lượt: `x`, `ba`, `inject` mỗi token.
    pub(super) nba: usize,
    pub(super) hcp: usize,
    pub(super) d2buf: u64,
    /// D5: hàng `qkv · x` của từng token khi lượt 1 chạy GEMM.
    pub(super) qbuf: u64,
    pub(super) qrow: usize,
    /// D5: kết quả router từng token (128 byte) và phần expert trượt cho combine theo lô.
    pub(super) rbuf: u64,
    pub(super) ebuf: u64,
    /// D5: đầu vào `proj` của DeltaNet, một hàng mỗi token, cho GEMM sau vòng token.
    pub(super) obuf: u64,
    pub(super) orow: usize,
    pub(super) dense_layers: [usize; 2],
    pub(super) no_extra: Vec<u32>,
    /// Bước 1: tần suất (lớp, ID) trong `warm` token cuối: (số lần, vị trí gần nhất).
    pub(super) warm: usize,
    pub(super) warm_from: usize,
    pub(super) heat: super::super::copy_plan::Heat,
    pub(super) verify: bool,
    /// `HostRows`: có lớp đã lùi về từng token nên heat thiếu lớp đó.
    pub(super) heat_partial: bool,
    pub(super) hc_mma: u8,
    pub(super) cap: usize,
    pub(super) keep_warm: bool,
    pub(super) slots: &'a [u64],
    pub(super) ys: u64,
    pub(super) bytes: usize,
    pub(super) tokens: &'a [u32],
    /// PF47: expert lớp này đang được chép trước từ cuối lớp trước.
    pub(super) prefetch: Option<super::super::ffn::Prefetch>,
    /// K/V lớp attention vừa xếp, chưa nối vào cache host.
    pub(super) kv_late: Option<super::super::attn::KvLate>,
    /// Expert các lớp kế nạp thẳng vào cache card (`ffn::load_ahead`) thay cho PF48.
    pub(super) ahead: bool,
}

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

impl ChunkRun<'_> {
    /// Nối K/V của lớp attention vừa xếp vào cache host. Gọi sau khi card đã có việc kế tiếp.
    pub(super) fn kv_done(&mut self, state: &mut ExpState) -> Result<(), ExpError> {
        self.kv_late.take().map_or(Ok(()), |kv| kv.finish(state))
    }
}

/// Kết quả lượt 1 DeltaNet của một lớp.
pub(super) struct Pass1 {
    pub(super) d2: Option<Vec<f32>>,
    pub(super) qpre: u64,
    pub(super) block_done: bool,
}

impl ExpModel {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn chunk_dev(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        weights: &Weights,
        embeds: &[Vec<f32>],
        tokens: &[u32],
        slots: &[u64],
        ys: u64,
        bytes: usize,
        purpose: ChunkPurpose,
    ) -> Result<bool, ExpError> {
        let cfg = &self.cfg;
        let n = tokens.len();
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        let base = seq.state.tokens.len();
        let profile = profile_enabled();
        let tick = profile.then(std::time::Instant::now);
        // Hàng PLE của cả lô gom một lần (đọc song song phần thiếu), byte như gom từng token.
        let pending = self.ple_table.filter(|_| {
            n >= 2048
                && !super::super::ffn::MissOnCpu::active()
                && weights.layers.first().is_some_and(|w| w.ple.is_none())
        });
        let ples: Vec<Option<Vec<f32>>> = match self.ple_table {
            Some(_) if pending.is_some() => Vec::new(),
            Some(table) => {
                super::super::ple::gather_many(session, table, cfg, &seq.state.tokens, tokens)?
                    .into_iter()
                    .map(Some)
                    .collect()
            }
            None => vec![None; n],
        };
        // Residual đầu của từng token: embedding lặp cho mọi luồng HC.
        let width = hc * hidden;
        // Mục 1 PREFILL_1000: residual của cả lô nằm liền nhau trong arena thì đọc/ghi một lần
        // cho cả lô thay vì mỗi token một lần (mỗi lần đọc phải đợi stream).
        let packed = packed_base(slots, bytes, width);
        // SSD đọc hàng PLE của cả lô ngay từ đây, trước cả khi card có embedding.
        let pending = match pending {
            Some(table) => Some(PleAhead::start(
                session,
                cfg,
                table,
                &seq.state.tokens,
                tokens,
                |n| {
                    let batch = self.plan.ple_batch;
                    super::ple_stream::PleStream::plan(batch, &weights.layers, packed, n)
                },
            )?),
            None => None,
        };
        let mut starts: Vec<Vec<f32>> = Vec::with_capacity(n);
        if let Some(base_ptr) = packed {
            // `ys` chưa ai dùng tới MoE lớp 0: làm chỗ tạm cho embedding.
            crate::gpu::residual_start(base_ptr, ys, embeds, hc)?;
            // Như đường từng token: residual đang dùng là của token cuối.
            crate::gpu::res_swap(slots[n - 1], bytes)?;
        } else {
            for (t, embed) in embeds.iter().enumerate() {
                let mut start = vec![0f32; width];
                for s in 0..hc {
                    start[s * hidden..(s + 1) * hidden].copy_from_slice(embed);
                }
                crate::gpu::res_swap(slots[t], bytes)?;
                crate::gpu::res_write(&start)?;
                starts.push(start);
            }
        }
        let ple_t = tick.map(|tick| tick.elapsed()).unwrap_or_default();
        let hc_t = std::time::Duration::ZERO;
        let linear_t = std::time::Duration::ZERO;
        let attn_t = std::time::Duration::ZERO;
        let moe_t = std::time::Duration::ZERO;
        let inject = vec![0f32; hc];
        let gains = vec![0f32; hc];
        let tok_gains = vec![0f32; n * hc];
        // D3: vùng tạm cấp lười trong lô. Khai báo sau `starts` để khi thoát, kể cả do lỗi,
        // nó đợi stream rồi giải phóng trước khi host bỏ dữ liệu đã xếp lên card.
        let tmp = DevBufs::default();
        // M3: ô device cho kết quả router hoãn của từng token (cấp ở lần route đầu).
        let rslots = 0u64;
        let rslot_bytes = 0usize;
        // Bước 8: [inject | mixed] của HC trước FFN theo lô, mỗi token.
        let ffbuf = 0u64;
        let gbuf = 0;
        // Bước A2: mixed (`[n, hidden]`) và inject (`[n, hc]`) của HC trước FFN cho router theo lô.
        let xbuf = 0u64;
        let injbuf = 0u64;
        let tok_inj = vec![0f32; n * hc];
        // M4: buffer device của DeltaNet hai lượt: `x`, `ba`, `inject` mỗi token.
        let nba = cfg.n_v * 2;
        let hcp = hc.next_multiple_of(4);
        let d2buf = 0u64;
        // D5: hàng `qkv · x` của từng token khi lượt 1 chạy GEMM.
        let qbuf = 0u64;
        let qrow = super::super::deltanet::qkv_rows(cfg) * 4;
        // D5: kết quả router từng token (128 byte) và phần expert trượt cho combine theo lô.
        let rbuf = 0u64;
        let ebuf = 0u64;
        // D5: đầu vào `proj` của DeltaNet, một hàng mỗi token, cho GEMM sau vòng token.
        let obuf = 0u64;
        let orow = cfg.n_v * cfg.ssm_d * 4;
        let dense = self.plan.dense.batch(n);
        let dense_layers = [0usize; 2];
        let no_extra = vec![0; n];
        // Bước 1: tần suất (lớp, ID) trong `warm` token cuối: (số lần, vị trí gần nhất).
        let warm = prefill_warm_window();
        let warm_from = n.saturating_sub(warm);
        let heat = super::super::copy_plan::Heat::default();
        let _ = super::super::ffn::take_pcie_ms();
        let _ = super::super::attn::take_core_ms();
        let verify = super::super::ffn::MissOnCpu::active();
        // `LLMK_GPU_HC_MMA` chỉ áp cho prefill theo lô; lượt kiểm/nạp lại decode giữ nguyên FP32.
        let hc_mma = if verify { 0 } else { self.plan.hc_mma };
        let cap = crate::gpu::expert_slots();
        let keep_warm = super::super::copy_plan::keep_warm(
            purpose == ChunkPurpose::BeforeWarm,
            warm,
            cap,
            cfg.experts,
            self.plan.route_batch,
            super::super::ffn::chunk_gpu_on,
            session.plan().file.decision.mode == llmk_core::ExpertMode::Preload,
        );
        let mut cx = ChunkRun {
            dense,
            rope: None,
            tmp,
            n,
            hidden,
            hc,
            base,
            profile,
            width,
            packed,
            ple_t,
            hc_t,
            linear_t,
            attn_t,
            moe_t,
            inject,
            gains,
            tok_gains,
            rslots,
            rslot_bytes,
            ffbuf,
            gbuf,
            xbuf,
            injbuf,
            tok_inj,
            nba,
            hcp,
            d2buf,
            qbuf,
            qrow,
            rbuf,
            ebuf,
            obuf,
            orow,
            dense_layers,
            no_extra,
            warm,
            warm_from,
            heat,
            verify,
            heat_partial: false,
            hc_mma,
            cap,
            keep_warm,
            slots,
            ys,
            bytes,
            tokens,
            prefetch: None,
            kv_late: None,
            ahead: false,
        };
        let ran = self.chunk_layers(&mut cx, seq, session, ples, pending, purpose);
        if let Some(run) = cx.prefetch.take() {
            // Chỉ còn khi một lớp lỗi: thả slot RAM nguồn trước khi báo lỗi đó.
            let _ = run.finish(session);
        }
        let kept = cx.kv_done(&mut seq.state);
        ran?;
        kept?;
        crate::gpu::prefetch_release()?;
        if cx.verify
            && let Some(cache) = &mut seq.decode_cache
        {
            cache.advance(cx.n);
        }
        // Chạy combine cuối trước khi trả buffer; host giữ `starts` tới đây.
        if seq.verify.active == 0 {
            crate::gpu::res_read(&mut seq.state.residual)?;
        } else {
            let rows = &mut seq.verify.residuals;
            rows.resize(n * width, 0.);
            if let Some(ptr) = packed {
                crate::gpu::dev_read(ptr, rows)?;
            } else {
                for (&ptr, row) in slots.iter().zip(rows.chunks_exact_mut(width)) {
                    crate::gpu::dev_read(ptr, row)?;
                }
            }
            seq.state.residual.copy_from_slice(&rows[(n - 1) * width..]);
        }
        cx.tmp.finish()?;
        drop(starts);
        if cx.profile && cx.dense.stage > 0 {
            let fingerprint = seq
                .state
                .residual
                .iter()
                .fold(0xcbf29ce484222325u64, |acc, x| {
                    (acc ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3)
                });
            eprintln!("LLMK_PROFILE prefill_last_residual={fingerprint:016x}");
        }
        seq.state.tokens.truncate(cx.base);
        seq.state.tokens.extend_from_slice(cx.tokens);
        let lists = if cx.heat_partial {
            Default::default()
        } else {
            super::super::habit::batch(cx.n - cx.warm_from, cx.heat.counts());
            cx.heat.finish(cx.cap)
        };
        seq.warm_keys = lists.keys;
        seq.warm_all = lists.all;
        let attn_core = super::super::attn::take_core_ms();
        if cx.profile {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
            let ple_gather = super::super::ple::gather_take();
            let ov = super::super::ffn::take_overlap_ms();
            let short = super::super::ffn::take_overlap_short();
            let n = cx.n;
            eprintln!(
                "LLMK_PROFILE prefill_batch={n} ov_short_n={} ov_short_layers={} ple_ms={:.1} ple_gather_ms={:.1} ple_rows={} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {} dense_ms={:.1} seq_ms={:.1} pcie_upload_ms={:.1} ov_cold_hold_ms={:.1} ov_cold_batch_ms={:.1} ov_hot_hold_ms={:.1} ov_mma_ms={:.1} attn_idx_ms={:.1} attn_cpu_ms={:.1} dense_stage={} dense_window={} dense_delta={} dense_attn={} {}",
                short[0],
                short[1],
                ms(cx.ple_t),
                ple_gather.0,
                ple_gather.1,
                ms(cx.hc_t),
                ms(cx.linear_t),
                ms(cx.attn_t),
                ms(cx.moe_t),
                crate::gpu::profile_note(),
                super::super::ffn::moe_note(),
                session.expert_cache_mut().take_stats().note(),
                ms(cx.ple_t + cx.hc_t),
                ms(cx.linear_t + cx.attn_t),
                super::super::ffn::take_pcie_ms(),
                ov[0],
                ov[1],
                ov[2],
                ov[3],
                attn_core.0,
                attn_core.1,
                cx.dense.stage,
                cx.dense.window,
                cx.dense_layers[0],
                cx.dense_layers[1],
                super::super::ffn::group_note()
            );
        }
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
        // Nạp sẵn chỉ có ở lịch router cố định (HostToken không trả danh sách ID cho heat).
        let fixed = self.plan.prefill == super::super::plan::Prefill::Fixed;
        let ffns: Vec<_> = weights.layers.iter().map(|w| &w.ffn).collect();
        // Lớp 1 đã cộng PLE theo đoạn trong lúc gom hàng (`ple_stream`).
        let mut ple_pre = false;
        let cold = super::super::ffn::cold_layers(session, cfg, n);
        cx.ahead = fixed && cx.keep_warm && super::super::ffn::ahead_on(cfg, n, ffns[0]);
        if cx.ahead {
            super::super::ffn::load_ahead(session, cfg, &ffns, 0, &cx.heat)?;
        }
        for layer in 0..cfg.n_layers {
            let lw = &weights.layers[layer];
            let before = pending.take_if(|_| layer == 0);
            let pre = std::mem::take(&mut ple_pre) && lw.ple.is_some();
            let mut run = |session: &mut Session| {
                let ple_done = if pre {
                    true
                } else {
                    self.chunk_ple(cx, seq, session, lw, &ples)?
                };
                let mut pass = self.chunk_pass1(cx, seq, session, layer, lw, &ples, ple_done)?;
                let mut path = if pass.block_done {
                    BlockPath::DeltaBatch
                } else if pass.d2.is_some() {
                    BlockPath::DeltaTwoPass
                } else {
                    BlockPath::Token
                };
                if self.chunk_attn_batch(cx, seq, session, layer, lw, ple_done)? {
                    pass.block_done = true;
                    path = BlockPath::AttnBatch;
                }
                self.chunk_block(cx, seq, session, layer, lw, &ples, ple_done, pass)?;
                if purpose != ChunkPurpose::Decode {
                    self.paths.block(layer, path, cx.n);
                }
                let next = weights.layers.get(layer + 1);
                self.chunk_ffn(cx, seq, session, layer, (lw, next), &ffns)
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
