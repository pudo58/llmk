//! Trạng thái một lô prefill trên card (`ChunkRun`) và các việc mọi bước theo lớp dùng chung.

use super::*;
use crate::exp::copy_plan;
use std::time::{Duration, Instant};

/// Trạng thái một lô prefill trên card: đầu vào, vùng tạm cấp lười và bộ đếm thời gian.
///
/// `dense` đứng trước `tmp`: khi thoát do lỗi, workspace dense được trả trước rồi `tmp` mới đợi
/// stream và giải phóng. `ChunkRun` sống trong `chunk_dev` sau `starts`, nên huỷ trước khi host bỏ
/// residual đầu.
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
    pub(super) ple_t: Duration,
    pub(super) hc_t: Duration,
    pub(super) linear_t: Duration,
    pub(super) attn_t: Duration,
    pub(super) moe_t: Duration,
    /// Nối K/V vào cache host (`kv_done`).
    pub(super) kv_t: Duration,
    pub(super) inject: Vec<f32>,
    pub(super) gains: Vec<f32>,
    pub(super) tok_gains: Vec<f32>,
    /// M3: ô device cho kết quả router hoãn của từng token (cấp ở lần route đầu).
    pub(super) rslots: u64,
    pub(super) rslot_bytes: usize,
    /// Bước 8: [inject | mixed] của HC theo lô, mỗi token một hàng (`mix_out`).
    pub(super) ffbuf: u64,
    pub(super) gbuf: u64,
    /// Bước A2: mixed (`[n, hidden]`) và inject (`[n, hc]`) của HC theo lô (`split_out`).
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
    pub(super) heat: copy_plan::Heat,
    pub(super) verify: bool,
    /// Lịch có đường lùi: có lớp đã lùi về từng token nên heat thiếu lớp đó.
    pub(super) heat_partial: bool,
    pub(super) hc_mma: bool,
    pub(super) cap: usize,
    pub(super) keep_warm: bool,
    /// Lô prefill bất kỳ, đủ điều kiện chép trước expert của các lớp sau (`load_ahead`).
    pub(super) steady: bool,
    pub(super) slots: &'a [u64],
    pub(super) ys: u64,
    pub(super) bytes: usize,
    pub(super) tokens: &'a [u32],
    /// PF47: expert lớp này đang được chép trước từ cuối lớp trước.
    pub(super) prefetch: Option<super::super::ffn::Prefetch>,
    /// K/V các lớp attention vừa xếp, chưa nối vào cache host, lớp cũ trước.
    pub(super) kv_late: Vec<super::super::attn::KvLate>,
    /// Expert các lớp kế nạp thẳng vào cache card (`ffn::load_ahead`) thay cho PF48.
    pub(super) ahead: bool,
    /// gpt-oss: đầu ra lõi attention của cả lô, chờ chiếu.
    pub(super) heads: u64,
    /// Vùng tạm của expert nguội tính ở CPU (`ffn/cold_host.rs`).
    pub(super) side: u64,
    /// gpt-oss: danh sách hàng và trọng số của các expert một lớp, trên card.
    pub(super) lists: u64,
    /// gpt-oss: expert được giữ lại qua các lớp của lô.
    pub(super) keep: super::super::ffn::LotKeep,
}

/// Đầu vào cố định của một lô: token, ô residual trên card và chỗ cho đầu ra của khối.
#[derive(Clone, Copy)]
pub(super) struct Lot<'a> {
    pub(super) tokens: &'a [u32],
    /// Residual của từng token, `bytes` byte mỗi ô.
    pub(super) slots: &'a [u64],
    pub(super) bytes: usize,
    /// `hidden` f32 mỗi token.
    pub(super) ys: u64,
    /// Đầu vùng residual khi mọi ô nằm liền nhau (`packed_base`).
    pub(super) packed: Option<u64>,
    pub(super) purpose: ChunkPurpose,
}

/// Thời gian từ `tick` tới giờ, 0 khi không đo.
pub(super) fn since(tick: Option<Instant>) -> Duration {
    tick.map_or(Duration::ZERO, |tick| tick.elapsed())
}

/// `gains_of` cho nhiều token: hàng `t` của `inject` dài `stride`, `hc` số đầu là inject.
pub(super) fn gains_rows(inject: &[f32], stride: usize, gains: &mut [f32], hc: usize) {
    for (inj, gain) in inject.chunks_exact(stride).zip(gains.chunks_exact_mut(hc)) {
        gains_of(&inj[..hc], gain);
    }
}

impl<'a> ChunkRun<'a> {
    /// Đặt lại bộ đếm PCIe và attention của lượt trước. Chưa cấp vùng nào trên card.
    pub(super) fn new(
        model: &ExpModel,
        session: &Session,
        lot: Lot<'a>,
        base: usize,
        ple_t: Duration,
    ) -> Self {
        let cfg = &model.cfg;
        let (n, hidden, hc) = (lot.tokens.len(), cfg.hidden, cfg.hc);
        let warm = prefill_warm_window();
        let _ = super::super::ffn::take_pcie_ms();
        let _ = super::super::attn::take_core_ms();
        let verify = super::super::ffn::MissOnCpu::active();
        let cap = crate::gpu::expert_slots();
        let steady = copy_plan::keep_warm(
            lot.purpose != ChunkPurpose::Decode,
            warm,
            cap,
            cfg.experts,
            model.plan.lot_router(),
            super::super::ffn::chunk_gpu_on,
            session.plan().file.decision.mode == llmk_core::ExpertMode::Preload,
        );
        Self {
            dense: crate::gpu::DenseBatch::new(n, model.plan.window),
            rope: None,
            tmp: DevBufs::default(),
            n,
            hidden,
            hc,
            base,
            profile: profile_enabled(),
            width: hc * hidden,
            packed: lot.packed,
            ple_t,
            hc_t: Duration::ZERO,
            linear_t: Duration::ZERO,
            attn_t: Duration::ZERO,
            moe_t: Duration::ZERO,
            kv_t: Duration::ZERO,
            inject: vec![0f32; hc],
            gains: vec![0f32; hc],
            tok_gains: vec![0f32; n * hc],
            rslots: 0,
            rslot_bytes: 0,
            ffbuf: 0,
            gbuf: 0,
            xbuf: 0,
            injbuf: 0,
            tok_inj: vec![0f32; n * hc],
            nba: cfg.n_v * 2,
            hcp: hc.next_multiple_of(4),
            d2buf: 0,
            qbuf: 0,
            qrow: super::super::deltanet::qkv_rows(cfg) * 4,
            rbuf: 0,
            ebuf: 0,
            obuf: 0,
            orow: cfg.n_v * cfg.ssm_d * 4,
            dense_layers: [0; 2],
            no_extra: vec![0; n],
            warm,
            warm_from: n.saturating_sub(warm),
            heat: Default::default(),
            verify,
            heat_partial: false,
            // `LLMK_GPU_HC_MMA` chỉ áp cho prefill theo lô; lượt kiểm/nạp lại decode giữ FP32.
            hc_mma: !verify && model.plan.hc_mma,
            cap,
            keep_warm: steady && lot.purpose == ChunkPurpose::BeforeWarm,
            steady,
            slots: lot.slots,
            ys: lot.ys,
            bytes: lot.bytes,
            tokens: lot.tokens,
            prefetch: None,
            kv_late: Vec::new(),
            ahead: false,
            heads: 0,
            side: 0,
            lists: 0,
            keep: Default::default(),
        }
    }

    pub(super) fn tick(&self) -> Option<Instant> {
        self.profile.then(Instant::now)
    }

    /// Nối K/V của các lớp attention đã xếp vào cache host, trừ `keep` lớp cuối (0 hoặc 1). Gọi sau khi
    /// card đã có việc kế tiếp.
    pub(super) fn kv_done(&mut self, state: &mut ExpState, keep: usize) -> Result<(), ExpError> {
        let tick = self.tick();
        let ready = self.kv_late.len().saturating_sub(keep);
        let mut done = Ok(());
        for (i, kv) in self.kv_late.drain(..ready).enumerate() {
            done = done.and(kv.finish(state, ready - 1 - i + keep));
        }
        self.kv_t += since(tick);
        done
    }

    /// Đầu ra HC theo lô tách rời: mixed vào `xbuf`, inject vào `injbuf`.
    pub(super) fn split_out(&mut self) -> Result<(u64, usize, u64, usize), ExpError> {
        if self.xbuf == 0 {
            self.xbuf = self.tmp.alloc(self.n * self.hidden * 4)?;
            self.injbuf = self.tmp.alloc((self.n * self.hc).next_multiple_of(4) * 4)?;
        }
        Ok((self.xbuf, self.hidden, self.injbuf, self.hc))
    }

    /// Đầu ra HC theo lô xen kẽ: hàng `t` của `ffbuf` là [inject | mixed] như HC một token, để bước
    /// từng token đọc qua `mixed_row`.
    pub(super) fn mix_out(&mut self) -> Result<(u64, usize, u64, usize), ExpError> {
        let row = self.hc + self.hidden;
        if self.ffbuf == 0 {
            self.ffbuf = self.tmp.alloc(self.n * row * 4)?;
        }
        Ok((self.ffbuf + (self.hc * 4) as u64, row, self.ffbuf, row))
    }

    /// Chép hàng `t` của `ffbuf` vào chỗ của HC một token. Trả con trỏ mixed.
    pub(super) fn mixed_row(&self, t: usize) -> Result<u64, ExpError> {
        let dst = crate::gpu::hc_inject_ptr();
        if dst == 0 {
            return Err(ExpError::Layout(
                llmk_env::tr!("thiếu chỗ HC trên card", "no room for HC on the card").into(),
            ));
        }
        let row = (self.hc + self.hidden) * 4;
        crate::gpu::dev_copy(dst, self.ffbuf + (t * row) as u64, row)?;
        Ok(dst + (self.hc * 4) as u64)
    }

    /// Bước 8: HC với trọng số `w` của cả lô trong vài launch, đọc residual từng token, ghi vào
    /// `out` (`split_out`, `mix_out`). `false` khi card không nhận, residual không đổi.
    pub(super) fn hc_lot(
        &mut self,
        session: &Session,
        cfg: &ExpConfig,
        w: &HcWeights,
        out: (u64, usize, u64, usize),
        mma: bool,
    ) -> Result<bool, ExpError> {
        let tick = self.tick();
        let ok = crate::gpu::hc_batch(&hc_job(session, cfg, w, true), self.slots, out, mma)?;
        self.hc_t += since(tick);
        Ok(ok)
    }

    /// HC với trọng số `w` của một token, residual đang dùng là của token đó. Trả con trỏ mixed.
    pub(super) fn hc_one(
        &mut self,
        session: &Session,
        cfg: &ExpConfig,
        w: &HcWeights,
        what: std::fmt::Arguments<'_>,
    ) -> Result<u64, ExpError> {
        let tick = self.tick();
        let x = hc_dev(session, cfg, w, true)?.ok_or_else(|| {
            ExpError::Layout(llmk_env::text!("{what} rời card", "{what} left the card"))
        })?;
        self.hc_t += since(tick);
        Ok(x)
    }

    /// Cổng của mọi token từ `tok_inj`.
    pub(super) fn gains_from_inject(&mut self) {
        gains_rows(&self.tok_inj, self.hc, &mut self.tok_gains, self.hc);
    }

    /// Cộng đầu ra khối của cả lô (`ys`) vào residual trong một launch.
    pub(super) fn combine_block(&self) -> Result<(), ExpError> {
        crate::gpu::combine_batch(
            self.slots,
            self.ys,
            0,
            &self.no_extra,
            &[],
            &self.tok_gains,
            self.hidden,
        )?;
        Ok(())
    }

    /// Cổng từ `inject`, rồi cộng đầu ra khối của một token vào residual đang dùng: `y` trên card
    /// hoặc `host`.
    pub(super) fn combine_one(&mut self, y: u64, host: Option<&[f32]>) -> Result<(), ExpError> {
        gains_of(&self.inject, &mut self.gains);
        crate::gpu::combine(y, host, None, &self.gains, self.hidden)?;
        Ok(())
    }

    /// Residual đang dùng là của token cuối, như sau vòng từng token.
    pub(super) fn swap_last(&self) -> Result<(), ExpError> {
        crate::gpu::res_swap(self.slots[self.n - 1], self.bytes)?;
        Ok(())
    }

    /// Danh sách expert làm nóng cache cuối lô.
    pub(super) fn warm_lists(&mut self, seq: &mut ExpSequence) {
        let lists = if self.heat_partial {
            Default::default()
        } else {
            super::super::habit::batch(self.n - self.warm_from, self.heat.counts());
            self.heat.finish(self.cap)
        };
        seq.warm_keys = lists.keys;
        seq.warm_all = lists.all;
    }

    /// `LLMK_PROFILE`: mã băm residual cuối, để so nhanh hai lượt chạy.
    pub(super) fn report_residual(&self, residual: &[f32]) {
        if self.profile && self.dense.on {
            let fingerprint = residual.iter().fold(0xcbf29ce484222325u64, |acc, x| {
                (acc ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3)
            });
            eprintln!("LLMK_PROFILE prefill_last_residual={fingerprint:016x}");
        }
    }

    /// `LLMK_PROFILE`: thời gian từng phần của lô. Lấy và đặt lại mọi bộ đếm liên quan.
    pub(super) fn report(&self, session: &mut Session) {
        let attn_core = super::super::attn::take_core_ms();
        if !self.profile {
            return;
        }
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let ple_gather = super::super::ple::gather_take();
        let ov = super::super::ffn::take_overlap_ms();
        let short = super::super::ffn::take_overlap_short();
        eprintln!(
            "LLMK_PROFILE prefill_batch={} ov_short_n={} ov_short_layers={} ple_ms={:.1} ple_gather_ms={:.1} ple_rows={} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} kv_ms={:.1} {} {} {} dense_ms={:.1} seq_ms={:.1} pcie_upload_ms={:.1} ov_cold_hold_ms={:.1} ov_cold_batch_ms={:.1} ov_hot_hold_ms={:.1} ov_mma_ms={:.1} attn_idx_ms={:.1} attn_cpu_ms={:.1} dense_window={} dense_delta={} dense_attn={} {}",
            self.n,
            short[0],
            short[1],
            ms(self.ple_t),
            ple_gather.0,
            ple_gather.1,
            ms(self.hc_t),
            ms(self.linear_t),
            ms(self.attn_t),
            ms(self.moe_t),
            ms(self.kv_t),
            crate::gpu::profile_note(),
            super::super::ffn::moe_note(),
            session.expert_cache_mut().take_stats().note(),
            ms(self.ple_t + self.hc_t),
            ms(self.linear_t + self.attn_t),
            super::super::ffn::take_pcie_ms(),
            ov[0],
            ov[1],
            ov[2],
            ov[3],
            attn_core.0,
            attn_core.1,
            self.dense.window,
            self.dense_layers[0],
            self.dense_layers[1],
            super::super::ffn::group_note()
        );
    }
}
