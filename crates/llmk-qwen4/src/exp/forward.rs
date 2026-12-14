use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::state::ExpState;
use super::weights::{BlockWeights, HcWeights, Weights};

pub struct ExpModel {
    cfg: ExpConfig,
    weights: Weights,
    ple_table: Option<llmk_core::GatherPlan>,
    plan: super::plan::ExecutionPlan,
}

pub(crate) struct ExpSequence {
    state: ExpState,
    admission: super::ffn::Admission,
    /// Bước 1: expert (lớp, ID) router chọn trong `LLMK_PREFILL_WARM` token cuối của lô prefill
    /// gần nhất, xếp từ nguội tới nóng, cắt còn số slot card. `prefill_warm` dùng rồi xoá.
    warm_keys: Vec<llmk_core::ExpertKey>,
    /// Mọi expert trong cửa sổ, nguội tới nóng: làm nóng cache RAM trước (`LLMK_PREFILL_WARM_RAM`).
    warm_all: Vec<llmk_core::ExpertKey>,
    decode_cache: Option<super::decode_cache::DecodeCache>,
}

/// D5: lô tới cỡ này tính lượt 1 của DeltaNet bằng GEMM (mỗi token giữ một hàng qkv 49 KiB
/// trên card). Lô lớn hơn đi đường dense hoặc GEMV từng token như trước.
const DELTA_PRE_MAX: usize = 64;

/// D5: điểm phục hồi trước lượt kiểm và đầu ra HC cuối của từng vị trí trong lượt.
pub(crate) type Verified = (SeqMark, Vec<Vec<f32>>);

/// D5: điểm phục hồi của một chuỗi, lấy ngay trước lượt kiểm nhiều token.
pub(crate) struct SeqMark {
    state: super::state::StateMark,
    /// Số vị trí KV trên card của từng slot attention.
    dev_kv: Vec<usize>,
}

/// Bước 1: số token cuối lô prefill dùng để đếm tần suất expert (`LLMK_PREFILL_WARM`, mặc định
/// `PREFILL_WARM_DEFAULT`). `0` tắt làm nóng cache card.
pub const PREFILL_WARM_DEFAULT: usize = 128;

pub fn prefill_warm_window() -> usize {
    use std::sync::OnceLock;
    static W: OnceLock<usize> = OnceLock::new();
    *W.get_or_init(|| {
        llmk_env::PREFILL_WARM
            .parse::<usize>()
            .unwrap_or(PREFILL_WARM_DEFAULT)
    })
}

impl BlockWeights {
    /// Cùng phép tính cho CPU và trường hợp GPU từ chối trước khi cập nhật trạng thái.
    fn host_step(
        &self,
        session: &Session,
        cfg: &ExpConfig,
        state: &mut ExpState,
        layer: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, ExpError> {
        match self {
            Self::Delta(w) => super::deltanet::step(session, cfg, state, layer, w, x),
            Self::Attn(w) => super::attn::step(session, cfg, state, layer, w, x),
        }
    }
}

impl ExpModel {
    pub fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    pub fn load(session: &Session, gpu: bool) -> Result<Self, ExpError> {
        let cfg = ExpConfig::load(session.index()).map_err(ExpError::Layout)?;
        let plan = super::plan::ExecutionPlan::load(&cfg, gpu);
        let weights = Weights::load(session, &cfg, &plan)?;
        if llmk_env::PLAN.on() {
            plan.report(&weights);
        }
        let ple_table = weights
            .layers
            .iter()
            .any(|l| l.ple.is_some())
            .then(|| session.gather_plan(&cfg.ple.table))
            .transpose()?;
        Ok(Self {
            cfg,
            weights,
            plan,
            ple_table,
        })
    }

    pub(crate) fn sequence(&self) -> ExpSequence {
        ExpSequence {
            state: ExpState::new(&self.cfg),
            warm_keys: Vec::new(),
            warm_all: Vec::new(),
            decode_cache: None,
            admission: Default::default(),
        }
    }

    pub(crate) fn gather_ple(
        &self,
        seq: &ExpSequence,
        session: &mut Session,
        token: u32,
    ) -> Result<Option<Vec<f32>>, ExpError> {
        if let Some(table) = self.ple_table {
            return super::ple::gather(session, table, &self.cfg, &seq.state.tokens, token)
                .map(Some);
        }
        Ok(None)
    }

    pub(crate) fn step_prepared(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embed: &[f32],
        token: u32,
        prepared: Option<Vec<f32>>,
    ) -> Result<Vec<f32>, ExpError> {
        if embed.len() != self.cfg.hidden {
            return Err(ExpError::Layout("embedding không khớp hidden".into()));
        }
        let cfg = &self.cfg;
        let ple = match prepared {
            Some(v) => Some(v),
            None => self.gather_ple(seq, session, token)?,
        };
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        for s in 0..hc {
            seq.state.residual[s * hidden..(s + 1) * hidden].copy_from_slice(embed);
        }
        if crate::gpu::gpu_on()
            && let Some(out) = self.step_dev(seq, session, token, ple.as_deref())?
        {
            return Ok(out);
        }
        let cfg = &self.cfg;
        let profile = profile_enabled();
        let mut ple_t = std::time::Duration::ZERO;
        let mut hc_t = std::time::Duration::ZERO;
        let mut linear_t = std::time::Duration::ZERO;
        let mut attn_t = std::time::Duration::ZERO;
        let mut moe_t = std::time::Duration::ZERO;
        for (layer, lw) in self.weights.layers.iter().enumerate() {
            if let Some(pw) = &lw.ple {
                let ple = ple
                    .as_deref()
                    .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                let tick = profile.then(std::time::Instant::now);
                super::ple::apply(session, cfg, &mut seq.state, pw, ple)?;
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
            }
            let tick = profile.then(std::time::Instant::now);
            let attn = super::hc::mix(
                session,
                &seq.state.residual,
                &lw.hc_attn,
                hc,
                hidden,
                cfg.rank,
                true,
                cfg.eps,
            )?;
            if let Some(tick) = tick {
                hc_t += tick.elapsed();
            }
            let tick = profile.then(std::time::Instant::now);
            let block = lw
                .block
                .host_step(session, cfg, &mut seq.state, layer, &attn.mixed)?;
            if let Some(tick) = tick {
                if cfg.recurrent[layer] {
                    linear_t += tick.elapsed();
                } else {
                    attn_t += tick.elapsed();
                }
            }
            super::hc::combine(&mut seq.state.residual, &block, &attn.inject, hc, hidden);
            let tick = profile.then(std::time::Instant::now);
            let ffn = super::hc::mix(
                session,
                &seq.state.residual,
                &lw.hc_ffn,
                hc,
                hidden,
                cfg.rank,
                true,
                cfg.eps,
            )?;
            if let Some(tick) = tick {
                hc_t += tick.elapsed();
            }
            let tick = profile.then(std::time::Instant::now);
            let moe = super::ffn::step(session, cfg, layer, &lw.ffn, &ffn.mixed)?;
            if let Some(tick) = tick {
                moe_t += tick.elapsed();
            }
            super::hc::combine(&mut seq.state.residual, &moe, &ffn.inject, hc, hidden);
        }
        seq.state.tokens.push(token);
        let tick = profile.then(std::time::Instant::now);
        let head = super::hc::mix(
            session,
            &seq.state.residual,
            &self.weights.head,
            hc,
            hidden,
            cfg.rank,
            false,
            cfg.eps,
        )?;
        if let Some(tick) = tick {
            hc_t += tick.elapsed();
            eprintln!(
                "LLMK_PROFILE ple_ms={:.1} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {}",
                ple_t.as_secs_f64() * 1000.0,
                hc_t.as_secs_f64() * 1000.0,
                linear_t.as_secs_f64() * 1000.0,
                attn_t.as_secs_f64() * 1000.0,
                moe_t.as_secs_f64() * 1000.0,
                crate::gpu::profile_note(),
                super::ffn::moe_note(),
                session.expert_cache_mut().take_stats().note(),
            );
        }
        Ok(head.mixed)
    }
}

impl ExpModel {
    /// Prefill theo lô (`LLMK_PREFILL_BATCH`): đưa cả `tokens` qua từng lớp rồi mới sang lớp kế.
    /// Trong một lớp, HC và DeltaNet/attention vẫn đi đúng thứ tự token (KV và trạng thái
    /// DeltaNet nhận token như chạy từng token); phần expert trượt trên CPU của cả lô gom theo
    /// expert ở cuối lớp, mỗi expert lấy từ cache RAM một lần. Residual mỗi token ở một buffer
    /// riêng trên card. Không tính đầu ra (prompt không cần logits). `false` khi đường card
    /// không dùng được: chưa đổi trạng thái nào, caller chạy từng token.
    pub fn prefill_chunk(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
    ) -> Result<bool, ExpError> {
        self.chunk_run(seq, session, embeds, tokens, None, false)
    }

    /// D5: chạy `tokens` (token hiện tại rồi các token đoán) trong một lượt theo lô và trả đầu
    /// ra HC cuối của từng vị trí cùng điểm phục hồi lấy ngay trước lượt. `None`: đường card
    /// không kiểm được, chưa đổi trạng thái nào. Caller gọi `rewind` nếu có token đoán sai.
    pub(crate) fn verify_chunk(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
    ) -> Result<Option<Verified>, ExpError> {
        if tokens.len() < 2 || !crate::gpu::gpu_on() || !self.plan.gpu_route {
            return Ok(None);
        }
        let Some(dev_kv) = crate::gpu::seq_save()? else {
            return Ok(None);
        };
        let mark = SeqMark {
            state: seq.state.mark(),
            dev_kv,
        };
        let mut heads = Vec::with_capacity(tokens.len());
        // Lỗi giữa lượt: không biết kernel nào đã ghi, trả lỗi cho caller huỷ chuỗi.
        Ok(self
            .chunk_decode(seq, session, embeds, tokens, Some(&mut heads))?
            .then_some((mark, heads)))
    }

    /// D5: nạp lại phần token đã được nhận sau `rewind`, một lượt theo lô không cần LM head.
    /// `false`: chưa đổi trạng thái nào, caller nạp từng token.
    pub(crate) fn replay_chunk(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
    ) -> Result<bool, ExpError> {
        if tokens.len() < 2 || !crate::gpu::gpu_on() || !self.plan.gpu_route {
            return Ok(false);
        }
        self.chunk_decode(seq, session, embeds, tokens, None)
    }

    /// Lô nhỏ trên cache expert đã nóng: MoE như decode (trúng trên card, trượt về CPU).
    fn chunk_decode(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
        heads: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<bool, ExpError> {
        // Danh sách làm nóng thuộc lô prefill, không phải lượt kiểm.
        let warm = (
            std::mem::take(&mut seq.warm_keys),
            std::mem::take(&mut seq.warm_all),
        );
        let _cpu = super::ffn::MissOnCpu::scope();
        let ran = self.chunk_run(seq, session, embeds, tokens, heads, true);
        (seq.warm_keys, seq.warm_all) = warm;
        ran
    }

    /// D5: bỏ mọi token nạp sau `mark` trên cả host và card.
    pub(crate) fn rewind(&self, seq: &mut ExpSequence, mark: SeqMark) -> Result<(), ExpError> {
        crate::gpu::seq_restore(&mark.dev_kv)?;
        seq.state
            .rewind(mark.state, self.cfg.n_kv * self.cfg.head_dim);
        Ok(())
    }

    /// D5: HC đầu ra của từng token trong lô, đọc từ residual riêng của token đó.
    fn chunk_heads(
        &self,
        session: &Session,
        slots: &[u64],
        bytes: usize,
        heads: &mut Vec<Vec<f32>>,
    ) -> Result<(), ExpError> {
        for &slot in slots {
            crate::gpu::res_swap(slot, bytes)?;
            hc_dev(session, &self.cfg, &self.weights.head, false)?
                .ok_or_else(|| ExpError::Layout("HC đầu ra rời card".into()))?;
            let mut mixed = vec![0f32; self.cfg.hidden];
            crate::gpu::mix_read(&mut [], Some(&mut mixed))?;
            heads.push(mixed);
        }
        Ok(())
    }

    fn chunk_run(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
        heads: Option<&mut Vec<Vec<f32>>>,
        decode: bool,
    ) -> Result<bool, ExpError> {
        let n = tokens.len();
        if n < 2 || embeds.len() != n || !crate::gpu::gpu_on() || !self.plan.gpu_route {
            return Ok(false);
        }
        if embeds.iter().any(|e| e.len() != self.cfg.hidden) {
            return Err(ExpError::Layout("embedding không khớp hidden".into()));
        }
        let weights = &self.weights;
        let bytes = self.plan.bytes.residual;
        // Đầu ra MoE của cả lô: `hidden` f32 mỗi token.
        let too_big = || ExpError::Layout("lô prefill quá lớn".into());
        let ys_bytes = n.checked_mul(self.plan.bytes.hidden).ok_or_else(too_big)?;
        let mut held = DevBufs::default();
        let (bufs, ys): (Vec<u64>, u64) = if self.plan.arena {
            // D3: một khối cho mọi residual và đầu ra MoE. Lát căn 256 byte để kernel đọc
            // theo khối 16 byte không lệch; hai lát kề nhau không chồng vì stride >= bytes.
            let stride = bytes.next_multiple_of(256);
            let rows = n.checked_mul(stride).ok_or_else(too_big)?;
            let base = held.alloc(rows.checked_add(ys_bytes).ok_or_else(too_big)?)?;
            (
                (0..n).map(|t| base + (t * stride) as u64).collect(),
                base + rows as u64,
            )
        } else {
            let mut bufs = Vec::with_capacity(n);
            for _ in 0..n {
                bufs.push(held.alloc(bytes)?);
            }
            (bufs, held.alloc(ys_bytes)?)
        };
        let report = !decode;
        if report {
            crate::gpu::mem_report("prefill_alloc");
        }
        let orig = crate::gpu::res_swap(bufs[0], bytes)?;
        let tick = (!report && profile_enabled()).then(std::time::Instant::now);
        let mut run = self.chunk_dev(seq, session, weights, embeds, tokens, &bufs, ys, bytes);
        let body = tick.map(|tick| tick.elapsed());
        if let Some(heads) = heads
            && matches!(run, Ok(true))
        {
            run = self
                .chunk_heads(session, &bufs, bytes, heads)
                .map(|()| true);
        }
        if let (Some(tick), Some(body)) = (tick, body) {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
            eprintln!(
                "LLMK_PROFILE verify_chunk={n} body_ms={:.1} heads_ms={:.1}",
                ms(body),
                ms(tick.elapsed() - body)
            );
        }
        if report {
            crate::gpu::mem_report("prefill_peak");
        }
        // Trả residual của device trước, rồi `held` đợi stream và giải phóng vùng mượn.
        let back = crate::gpu::res_swap(orig.0, orig.1);
        drop(held);
        if report {
            crate::gpu::mem_report("prefill_end");
        }
        run.and_then(|ok| back.map(|_| ok).map_err(Into::into))
    }

    /// Bước 1: sau lô prefill cuối (không chạy đuôi từng token), chép expert hay dùng nhất
    /// trong `LLMK_PREFILL_WARM` token cuối lên card, nóng nhất vào sau cùng (đầu MRU). Chỉ
    /// lấy expert đã có trong RAM. Đường CPU và GPU có thể làm tròn khác nhau.
    pub fn prefill_warm(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
    ) -> Result<(), ExpError> {
        seq.decode_cache = super::decode_cache::DecodeCache::configured(
            self.cfg.n_layers,
            !seq.warm_keys.is_empty(),
        );
        let keys = std::mem::take(&mut seq.warm_keys);
        let all = std::mem::take(&mut seq.warm_all);
        if keys.is_empty() || !crate::gpu::gpu_on() {
            return Ok(());
        }
        let weights = &self.weights;
        let tick = std::time::Instant::now();
        let ffns: Vec<&super::weights::FfnWeights> =
            weights.layers.iter().map(|l| &l.ffn).collect();
        let ram_read = if super::ffn::warm_ram_on() {
            super::ffn::warm_ram(session, &all)?
        } else {
            0
        };
        let ram_ms = tick.elapsed().as_secs_f64() * 1000.0;
        let (up, touched, skipped) = super::ffn::warm(session, &self.cfg, &ffns, &keys)?;
        if super::ffn::warm_ram_on() {
            // Decode chỉ đọc RAM khi trượt card: expert vừa lên card xuống cuối LRU RAM, phần
            // còn lại của cửa sổ (theo lần dùng gần nhất) về lại đầu MRU. Đều trúng, không đọc.
            let on_card: std::collections::HashSet<llmk_core::ExpertKey> =
                keys.iter().copied().collect();
            let rest: Vec<llmk_core::ExpertKey> = all
                .iter()
                .copied()
                .filter(|k| !on_card.contains(k) && session.expert_cache().contains(*k))
                .collect();
            let cap = session.expert_cache().capacity().saturating_sub(64);
            for chunk in rest[rest.len().saturating_sub(cap)..].chunks(256) {
                session.with_experts(chunk, |_| Ok(()))?;
            }
        }
        let ram_note = session.expert_cache_mut().take_stats().note();
        crate::gpu::mem_report("warm");
        if profile_enabled() {
            eprintln!(
                "LLMK_PROFILE prefill_warm warm_ms={:.1} warm_ram_ms={ram_ms:.1} warm_ram_read={ram_read} warm_keys={} warm_up={up} warm_touch={touched} warm_skip={skipped} {} {ram_note}",
                tick.elapsed().as_secs_f64() * 1000.0,
                keys.len(),
                crate::gpu::profile_note(),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn chunk_dev(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        weights: &Weights,
        embeds: &[Vec<f32>],
        tokens: &[u32],
        slots: &[u64],
        ys: u64,
        bytes: usize,
    ) -> Result<bool, ExpError> {
        let cfg = &self.cfg;
        let n = tokens.len();
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        let base = seq.state.tokens.len();
        let profile = profile_enabled();
        let tick = profile.then(std::time::Instant::now);
        let mut ples: Vec<Option<Vec<f32>>> = Vec::with_capacity(n);
        let mut prefix = seq.state.tokens.clone();
        for &token in tokens {
            ples.push(if let Some(table) = self.ple_table {
                Some(super::ple::gather(session, table, cfg, &prefix, token)?)
            } else {
                None
            });
            prefix.push(token);
        }
        // Residual đầu của từng token: embedding lặp cho mọi luồng HC.
        let mut starts: Vec<Vec<f32>> = Vec::with_capacity(n);
        for (t, embed) in embeds.iter().enumerate() {
            let mut start = vec![0f32; hc * hidden];
            for s in 0..hc {
                start[s * hidden..(s + 1) * hidden].copy_from_slice(embed);
            }
            crate::gpu::res_swap(slots[t], bytes)?;
            crate::gpu::res_write(&start)?;
            starts.push(start);
        }
        let mut ple_t = tick.map(|tick| tick.elapsed()).unwrap_or_default();
        let mut hc_t = std::time::Duration::ZERO;
        let mut linear_t = std::time::Duration::ZERO;
        let mut attn_t = std::time::Duration::ZERO;
        let mut moe_t = std::time::Duration::ZERO;
        let mut inject = vec![0f32; hc];
        let mut gains = vec![0f32; hc];
        let mut tok_gains = vec![0f32; n * hc];
        // D3: vùng tạm cấp lười trong lô. Khai báo sau `starts` để khi thoát, kể cả do lỗi,
        // nó đợi stream rồi giải phóng trước khi host bỏ dữ liệu đã xếp lên card.
        let mut tmp = DevBufs::default();
        // M3: ô device cho kết quả router hoãn của từng token (cấp ở lần route đầu).
        let mut rslots = 0u64;
        let mut rslot_bytes = 0usize;
        // Bước 8: [inject | mixed] của HC trước FFN theo lô, mỗi token.
        let mut ffbuf = 0u64;
        // Bước A2: mixed (`[n, hidden]`) và inject (`[n, hc]`) của HC trước FFN cho router theo lô.
        let mut xbuf = 0u64;
        let mut injbuf = 0u64;
        let mut tok_inj = vec![0f32; n * hc];
        // M4: buffer device của DeltaNet hai lượt: `x`, `ba`, `inject` mỗi token.
        let nba = cfg.n_v * 2;
        let hcp = hc.next_multiple_of(4);
        let mut d2buf = 0u64;
        // D5: hàng `qkv · x` của từng token khi lượt 1 chạy GEMM.
        let mut qbuf = 0u64;
        let qrow = super::deltanet::qkv_rows(cfg) * 4;
        // D5: kết quả router từng token (128 byte) và phần expert trượt cho combine theo lô.
        let mut rbuf = 0u64;
        let mut ebuf = 0u64;
        // D5: đầu vào `proj` của DeltaNet, một hàng mỗi token, cho GEMM sau vòng token.
        let mut obuf = 0u64;
        let orow = cfg.n_v * cfg.ssm_d * 4;
        let mut dense = self.plan.dense.batch(n);
        let mut dense_layers = [0usize; 2];
        let no_extra = vec![0; n];
        // Bước 1: tần suất (lớp, ID) trong `warm` token cuối: (số lần, vị trí gần nhất).
        let warm = prefill_warm_window();
        let warm_from = n.saturating_sub(warm);
        let mut heat: std::collections::HashMap<llmk_core::ExpertKey, (u32, usize)> =
            std::collections::HashMap::new();
        let _ = super::ffn::take_pcie_ms();
        let _ = super::attn::take_core_ms();
        let verify = super::ffn::MissOnCpu::active();
        for layer in 0..cfg.n_layers {
            let lw = &weights.layers[layer];
            let mut routed = Vec::with_capacity(n);
            // M4: DeltaNet hai lượt. Lượt 1 (mọi token): PLE, HC, `ba = beta·x`; giữ `x` và
            // `inject` trên card. Một lần đọc cho cả lớp, rồi lượt 2 chạy phần tuần tự.
            let mut d2: Option<Vec<f32>> = None;
            let mut qpre = 0u64;
            // Bước 7: GEMV key/value PLE chỉ phụ thuộc token, nên cả lô gộp thành GEMM.
            let ple_kv = if self.plan.ple_batch
                && let Some(pw) = &lw.ple
            {
                let tick = profile.then(std::time::Instant::now);
                let kv = super::ple::batch_kv(session, cfg, pw, &ples)?;
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
                kv
            } else {
                None
            };
            // Có key/value của cả lô thì PLE chạy hết các token trước vòng token (residual từng
            // token độc lập, lịch sử conv PLE vẫn theo thứ tự token), nên chỉ đợi card một lần.
            let ple_done = if let (Some((keys, values)), Some(pw)) = (&ple_kv, &lw.ple) {
                let tick = profile.then(std::time::Instant::now);
                let width = hc * hidden;
                let mut residuals = vec![0f32; n * width];
                for t in 0..n {
                    crate::gpu::res_swap(slots[t], bytes)?;
                    crate::gpu::res_read(&mut residuals[t * width..(t + 1) * width])?;
                }
                super::ple::apply_batch(cfg, &mut seq.state, pw, keys, values, &mut residuals)?;
                for t in 0..n {
                    crate::gpu::res_swap(slots[t], bytes)?;
                    crate::gpu::res_write(&residuals[t * width..(t + 1) * width])?;
                }
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
                true
            } else {
                false
            };
            let d2w = match &lw.block {
                BlockWeights::Delta(w)
                    if self.plan.delta_batch
                        && super::deltanet::chunk_ready(session, cfg, &seq.state, layer, w) =>
                {
                    Some(w)
                }
                _ => None,
            };
            let mut block_done = false;
            if let Some(w) = d2w {
                {
                    if d2buf == 0 {
                        d2buf = tmp.alloc(n * self.plan.bytes.delta)?;
                    }
                    let bab = d2buf + (n * hidden * 4) as u64;
                    let ib = bab + (n * nba * 4) as u64;
                    // Bước 8: HC attention của cả lô trong vài launch (residual các token độc lập,
                    // PLE của lớp đã chạy trước vòng token).
                    let hc_done = if self.plan.hc_batch && (ple_done || lw.ple.is_none()) {
                        let tick = profile.then(std::time::Instant::now);
                        let ok = crate::gpu::hc_batch(
                            &hc_job(session, cfg, &lw.hc_attn, true),
                            slots,
                            (d2buf, hidden, ib, hcp),
                        )?;
                        if let Some(tick) = tick {
                            hc_t += tick.elapsed();
                        }
                        ok
                    } else {
                        false
                    };
                    if w.dense && hc_done && dense.stage > 0 {
                        let tick = profile.then(std::time::Instant::now);
                        let job =
                            super::deltanet::chunk_job(session, cfg, &seq.state, layer, w, d2buf)
                                .ok_or_else(|| ExpError::Layout("thiếu trọng số DeltaNet".into()))?;
                        let mut all = vec![0.; n * (nba + hcp)];
                        if crate::gpu::delta_dense(&mut dense, &job, n, bab, &mut all, ys)? {
                            for (inj, gain) in all[n * nba..]
                                .chunks_exact(hcp)
                                .zip(tok_gains.chunks_exact_mut(hc))
                            {
                                gains_of(&inj[..hc], gain);
                            }
                            crate::gpu::combine_batch(
                                slots,
                                ys,
                                0,
                                &no_extra,
                                &[],
                                &tok_gains,
                                hidden,
                            )?;
                            dense_layers[0] += 1;
                            block_done = true;
                        }
                        if let Some(tick) = tick {
                            linear_t += tick.elapsed();
                        }
                    }
                    // D5: lô nhỏ (lượt kiểm, lô lẻ): `ba` và `qkv` của mọi token bằng hai GEMM,
                    // trọng số đọc một lần cho cả lô. Lượt 2 chỉ chép hàng qkv của token.
                    if !block_done && hc_done && n <= DELTA_PRE_MAX {
                        let tick = profile.then(std::time::Instant::now);
                        if qbuf == 0 {
                            qbuf = tmp.alloc(n * qrow)?;
                        }
                        if super::deltanet::chunk_pre(
                            session,
                            cfg,
                            &seq.state,
                            layer,
                            w,
                            (d2buf, n),
                            (bab, qbuf),
                        )? {
                            let mut all = vec![0f32; n * (nba + hcp)];
                            crate::gpu::dev_read(bab, &mut all)?;
                            d2 = Some(all);
                            qpre = qbuf;
                        }
                        if let Some(tick) = tick {
                            linear_t += tick.elapsed();
                        }
                    }
                    if !block_done && d2.is_none() {
                        for t in 0..n {
                            seq.state.tokens.truncate(base);
                            seq.state.tokens.extend_from_slice(&tokens[..t]);
                            crate::gpu::res_swap(slots[t], bytes)?;
                            let xt = d2buf + (t * hidden * 4) as u64;
                            if !hc_done {
                                if !ple_done && let Some(pw) = &lw.ple {
                                    let ple = ples[t]
                                        .as_deref()
                                        .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                                    let tick = profile.then(std::time::Instant::now);
                                    crate::gpu::res_read(&mut seq.state.residual)?;
                                    super::ple::apply(session, cfg, &mut seq.state, pw, ple)?;
                                    crate::gpu::res_write(&seq.state.residual)?;
                                    if let Some(tick) = tick {
                                        ple_t += tick.elapsed();
                                    }
                                }
                                let tick = profile.then(std::time::Instant::now);
                                let x_dev =
                                    hc_dev(session, cfg, &lw.hc_attn, true)?.ok_or_else(|| {
                                        ExpError::Layout(format!("HC lớp {layer} rời card"))
                                    })?;
                                if let Some(tick) = tick {
                                    hc_t += tick.elapsed();
                                }
                                crate::gpu::dev_copy(xt, x_dev, hidden * 4)?;
                                let inj = crate::gpu::hc_inject_ptr();
                                if inj == 0 {
                                    return Err(ExpError::Layout("thiếu inject HC".into()));
                                }
                                crate::gpu::dev_copy(ib + (t * hcp * 4) as u64, inj, hc * 4)?;
                            }
                            let tick = profile.then(std::time::Instant::now);
                            super::deltanet::chunk_ba(
                                session,
                                cfg,
                                &seq.state,
                                layer,
                                w,
                                xt,
                                bab + (t * nba * 4) as u64,
                            )?;
                            if let Some(tick) = tick {
                                linear_t += tick.elapsed();
                            }
                        }
                        let tick = profile.then(std::time::Instant::now);
                        let mut all = vec![0f32; n * (nba + hcp)];
                        crate::gpu::dev_read(bab, &mut all)?;
                        if let Some(tick) = tick {
                            linear_t += tick.elapsed();
                        }
                        d2 = Some(all);
                    }
                }
            }
            // Bước 9: lớp không đi DeltaNet hai lượt (attention): HC trước khối của cả lô theo lô;
            // attention có indexer thì q/khoá indexer của các token quá `indexer_topk` vị trí
            // cũng tính trước cả lô (một lần đợi card).
            if dense.stage >= 5
                && self.plan.idx_batch
                && (ple_done || lw.ple.is_none())
                && let BlockWeights::Attn(w) = &lw.block
                && w.plan.batch_allowed(base + n)
            {
                if xbuf == 0 {
                    xbuf = tmp.alloc(n * self.plan.bytes.hidden)?;
                    injbuf = tmp.alloc((n * hc).next_multiple_of(4) * 4)?;
                }
                let tick = profile.then(std::time::Instant::now);
                let ok = crate::gpu::hc_batch(
                    &hc_job(session, cfg, &lw.hc_attn, true),
                    slots,
                    (xbuf, hidden, injbuf, hc),
                )?;
                if let Some(tick) = tick {
                    hc_t += tick.elapsed();
                }
                if ok {
                    let tick = profile.then(std::time::Instant::now);
                    if super::attn::dense_batch(
                        session,
                        cfg,
                        &mut seq.state,
                        layer,
                        w,
                        &mut dense,
                        xbuf,
                        ys,
                        n,
                    )? {
                        crate::gpu::dev_read(injbuf, &mut tok_inj)?;
                        for (inj, gain) in
                            tok_inj.chunks_exact(hc).zip(tok_gains.chunks_exact_mut(hc))
                        {
                            gains_of(inj, gain);
                        }
                        crate::gpu::combine_batch(
                            slots,
                            ys,
                            0,
                            &no_extra,
                            &[],
                            &tok_gains,
                            hidden,
                        )?;
                        dense_layers[1] += 1;
                        block_done = true;
                    }
                    if let Some(tick) = tick {
                        attn_t += tick.elapsed();
                    }
                }
            }
            let bw = hc + hidden;
            let blk_hc = if !block_done
                && d2.is_none()
                && self.plan.hc_batch
                && (ple_done || lw.ple.is_none())
            {
                if ffbuf == 0 {
                    ffbuf = tmp.alloc(n * self.plan.bytes.hc_mix)?;
                }
                let tick = profile.then(std::time::Instant::now);
                let ok = crate::gpu::hc_batch(
                    &hc_job(session, cfg, &lw.hc_attn, true),
                    slots,
                    (ffbuf + (hc * 4) as u64, bw, ffbuf, bw),
                )?;
                if let Some(tick) = tick {
                    hc_t += tick.elapsed();
                }
                ok
            } else {
                false
            };
            let mut idx_pre: Option<(usize, super::attn::IdxPre)> = None;
            if let (true, true, BlockWeights::Attn(w)) = (blk_hc, self.plan.idx_batch, &lw.block) {
                let compress = w.plan.compress;
                let t0 = cfg.indexer_topk.saturating_sub(base);
                if compress > 1 && t0 < n {
                    let tick = profile.then(std::time::Instant::now);
                    idx_pre = super::attn::indexer_batch(
                        session,
                        cfg,
                        w,
                        ffbuf + ((t0 * bw + hc) * 4) as u64,
                        bw,
                        n - t0,
                    )?
                    .map(|kv| (t0, kv));
                    if let Some(tick) = tick {
                        attn_t += tick.elapsed();
                    }
                }
            }
            let qd = cfg.indexer_heads * cfg.indexer_dim;
            let kd = cfg.indexer_dim;
            // D5: lô nhỏ đã có qkv cả lô thì `proj` và combine của khối cũng chạy một lần cho
            // cả lô. Residual các token độc lập trong một lớp, chỉ state DeltaNet là tuần tự.
            let proj_late = match &lw.block {
                BlockWeights::Delta(w) if d2.is_some() && qpre != 0 => {
                    super::deltanet::chunk_proj_ready(session, cfg, &seq.state, layer, w)
                }
                _ => false,
            };
            if proj_late && obuf == 0 {
                obuf = tmp.alloc(n * orow)?;
            }
            // Khi `proj` hoãn, phần tuần tự của mọi token xếp trong một lần gọi runtime.
            let mut tails_done = false;
            if proj_late && let (Some(all), BlockWeights::Delta(w)) = (d2.as_deref(), &lw.block) {
                let tick = profile.then(std::time::Instant::now);
                super::deltanet::chunk_tails(
                    session,
                    cfg,
                    &seq.state,
                    layer,
                    w,
                    &all[..n * nba],
                    n,
                    (qpre, obuf),
                )?;
                for t in 0..n {
                    let io = n * nba + t * hcp;
                    gains_of(&all[io..io + hc], &mut tok_gains[t * hc..(t + 1) * hc]);
                }
                tails_done = true;
                if let Some(tick) = tick {
                    linear_t += tick.elapsed();
                }
            }
            for t in 0..if block_done || tails_done { 0 } else { n } {
                seq.state.tokens.truncate(base);
                seq.state.tokens.extend_from_slice(&tokens[..t]);
                crate::gpu::res_swap(slots[t], bytes)?;
                if let (Some(all), BlockWeights::Delta(w)) = (d2.as_deref(), &lw.block) {
                    let tick = profile.then(std::time::Instant::now);
                    let xt = d2buf + (t * hidden * 4) as u64;
                    let y = super::deltanet::chunk_tail(
                        session,
                        cfg,
                        &seq.state,
                        layer,
                        w,
                        xt,
                        &all[t * nba..(t + 1) * nba],
                        if qpre != 0 {
                            qpre + (t * qrow) as u64
                        } else {
                            0
                        },
                        if proj_late {
                            obuf + (t * orow) as u64
                        } else {
                            0
                        },
                    )?;
                    let io = n * nba + t * hcp;
                    inject.copy_from_slice(&all[io..io + hc]);
                    if proj_late {
                        gains_of(&inject, &mut tok_gains[t * hc..(t + 1) * hc]);
                    } else {
                        gains_of(&inject, &mut gains);
                        crate::gpu::combine(y, None, None, &gains, hidden)?;
                    }
                    if let Some(tick) = tick {
                        linear_t += tick.elapsed();
                    }
                } else {
                    if !ple_done && let Some(pw) = &lw.ple {
                        let ple = ples[t]
                            .as_deref()
                            .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                        let tick = profile.then(std::time::Instant::now);
                        crate::gpu::res_read(&mut seq.state.residual)?;
                        super::ple::apply(session, cfg, &mut seq.state, pw, ple)?;
                        crate::gpu::res_write(&seq.state.residual)?;
                        if let Some(tick) = tick {
                            ple_t += tick.elapsed();
                        }
                    }
                    let tick = profile.then(std::time::Instant::now);
                    let x_dev = if blk_hc {
                        let dst = crate::gpu::hc_inject_ptr();
                        if dst == 0 {
                            return Err(ExpError::Layout("thiếu chỗ HC trên card".into()));
                        }
                        crate::gpu::dev_copy(dst, ffbuf + (t * bw * 4) as u64, bw * 4)?;
                        dst + (hc * 4) as u64
                    } else {
                        hc_dev(session, cfg, &lw.hc_attn, true)?
                            .ok_or_else(|| ExpError::Layout(format!("HC lớp {layer} rời card")))?
                    };
                    if let Some(tick) = tick {
                        hc_t += tick.elapsed();
                    }
                    let pre = idx_pre.as_ref().and_then(|(t0, (q, k))| {
                        let i = t.checked_sub(*t0)?;
                        Some((&q[i * qd..(i + 1) * qd], &k[i * kd..(i + 1) * kd]))
                    });
                    let tick = profile.then(std::time::Instant::now);
                    let queued = match &lw.block {
                        BlockWeights::Delta(w) => super::deltanet::step_dev(
                            session,
                            cfg,
                            &seq.state,
                            layer,
                            w,
                            x_dev,
                            &mut inject,
                        )?,
                        BlockWeights::Attn(w) => super::attn::step_dev_pre(
                            session,
                            cfg,
                            &mut seq.state,
                            layer,
                            w,
                            x_dev,
                            &mut inject,
                            pre,
                        )?,
                    };
                    match queued {
                        Some(y) => {
                            gains_of(&inject, &mut gains);
                            crate::gpu::combine(y, None, None, &gains, hidden)?;
                        }
                        None => {
                            let mut x = vec![0f32; hidden];
                            crate::gpu::mix_read(&mut inject, Some(&mut x))?;
                            let block =
                                lw.block
                                    .host_step(session, cfg, &mut seq.state, layer, &x)?;
                            gains_of(&inject, &mut gains);
                            crate::gpu::combine(0, Some(&block), None, &gains, hidden)?;
                        }
                    }
                    if let Some(tick) = tick {
                        if cfg.recurrent[layer] {
                            linear_t += tick.elapsed();
                        } else {
                            attn_t += tick.elapsed();
                        }
                    }
                }
            }
            if proj_late && let BlockWeights::Delta(w) = &lw.block {
                let tick = profile.then(std::time::Instant::now);
                super::deltanet::chunk_proj(session, cfg, &seq.state, layer, w, n, (obuf, ys))?;
                crate::gpu::combine_batch(slots, ys, 0, &no_extra, &[], &tok_gains, hidden)?;
                if let Some(tick) = tick {
                    linear_t += tick.elapsed();
                }
            }
            // Bước 8: HC trước FFN của cả lô trong vài launch. Token `t` ghi [inject | mixed]
            // liền nhau ở `ffbuf`, chép vào chỗ của HC thường để router đọc như cũ.
            // Bước A2: router + shared expert của cả lô trên card, một lần đợi mỗi lớp.
            let mut route_b = false;
            // D5: router theo lô báo mọi expert là trượt (đúng với prefill cache nguội). Lượt
            // kiểm chạy trên cache đã nóng nên đi đường từng token: expert trúng tính trên card
            // cùng shared như decode, chỉ expert trượt về CPU.
            if self.plan.route_batch && !super::ffn::MissOnCpu::active() {
                if xbuf == 0 {
                    xbuf = tmp.alloc(n * self.plan.bytes.hidden)?;
                    injbuf = tmp.alloc((n * hc).next_multiple_of(4) * 4)?;
                }
                let tick = profile.then(std::time::Instant::now);
                let ok = crate::gpu::hc_batch(
                    &hc_job(session, cfg, &lw.hc_ffn, true),
                    slots,
                    (xbuf, hidden, injbuf, hc),
                )?;
                if let Some(tick) = tick {
                    hc_t += tick.elapsed();
                }
                if ok {
                    let tick = profile.then(std::time::Instant::now);
                    if let Some(toks) = super::ffn::chunk_route_batch(
                        session,
                        cfg,
                        layer,
                        &lw.ffn,
                        (xbuf, injbuf, ys),
                        n,
                        &mut tok_inj,
                    )? {
                        for t in 0..n {
                            gains_of(
                                &tok_inj[t * hc..(t + 1) * hc],
                                &mut tok_gains[t * hc..(t + 1) * hc],
                            );
                        }
                        routed = toks;
                        // Như vòng từng token: residual đang dùng là của token cuối.
                        crate::gpu::res_swap(slots[n - 1], bytes)?;
                        route_b = true;
                    }
                    if let Some(tick) = tick {
                        moe_t += tick.elapsed();
                    }
                }
            }
            // D5: lượt kiểm chạy router và expert trúng của cả lô trong một lượt xếp lệnh:
            // HC theo lô ghi thẳng `x` cho router, đầu ra vào thẳng `ys`.
            let mut route_m = false;
            if !route_b && verify && self.plan.hc_batch {
                if xbuf == 0 {
                    xbuf = tmp.alloc(n * self.plan.bytes.hidden)?;
                    injbuf = tmp.alloc((n * hc).next_multiple_of(4) * 4)?;
                }
                if rbuf == 0 {
                    rbuf = tmp.alloc(n * 128)?;
                    ebuf = tmp.alloc(n * self.plan.bytes.hidden)?;
                }
                let tick = profile.then(std::time::Instant::now);
                let ok = crate::gpu::hc_batch(
                    &hc_job(session, cfg, &lw.hc_ffn, true),
                    slots,
                    (xbuf, hidden, injbuf, hc),
                )?;
                if let Some(tick) = tick {
                    hc_t += tick.elapsed();
                }
                let tick = profile.then(std::time::Instant::now);
                if ok
                    && let Some(toks) = super::ffn::chunk_route_many(
                        session,
                        cfg,
                        layer,
                        &lw.ffn,
                        (xbuf, injbuf, rbuf, ys),
                        n,
                        &mut tok_inj,
                    )?
                {
                    for t in 0..n {
                        gains_of(
                            &tok_inj[t * hc..(t + 1) * hc],
                            &mut tok_gains[t * hc..(t + 1) * hc],
                        );
                    }
                    routed = toks;
                    crate::gpu::res_swap(slots[n - 1], bytes)?;
                    route_m = true;
                }
                if let Some(tick) = tick {
                    moe_t += tick.elapsed();
                }
            }
            if !route_b && !route_m {
                let ffw = hc + hidden;
                let ffn_hc = if self.plan.hc_batch {
                    if ffbuf == 0 {
                        ffbuf = tmp.alloc(n * self.plan.bytes.hc_mix)?;
                    }
                    let tick = profile.then(std::time::Instant::now);
                    let ok = crate::gpu::hc_batch(
                        &hc_job(session, cfg, &lw.hc_ffn, true),
                        slots,
                        (ffbuf + (hc * 4) as u64, ffw, ffbuf, ffw),
                    )?;
                    if let Some(tick) = tick {
                        hc_t += tick.elapsed();
                    }
                    ok
                } else {
                    false
                };
                for t in 0..n {
                    crate::gpu::res_swap(slots[t], bytes)?;
                    let tick = profile.then(std::time::Instant::now);
                    let x_dev = if ffn_hc {
                        let dst = crate::gpu::hc_inject_ptr();
                        if dst == 0 {
                            return Err(ExpError::Layout("thiếu chỗ HC trên card".into()));
                        }
                        crate::gpu::dev_copy(dst, ffbuf + (t * ffw * 4) as u64, ffw * 4)?;
                        dst + (hc * 4) as u64
                    } else {
                        hc_dev(session, cfg, &lw.hc_ffn, true)?.ok_or_else(|| {
                            ExpError::Layout(format!("HC ffn lớp {layer} rời card"))
                        })?
                    };
                    if let Some(tick) = tick {
                        hc_t += tick.elapsed();
                    }
                    let tick = profile.then(std::time::Instant::now);
                    if rslots == 0 && super::ffn::chunk_defer_on() {
                        // Kích thước ô router chỉ biết sau HC đầu tiên trên card.
                        rslot_bytes = crate::gpu::route_slot_bytes();
                        if rslot_bytes > 128 {
                            rslots = tmp.alloc(n * rslot_bytes)?;
                        }
                    }
                    let defer = if rslots != 0 {
                        rslots + (t * rslot_bytes) as u64
                    } else {
                        0
                    };
                    let tok = super::ffn::chunk_route(
                        session,
                        cfg,
                        layer,
                        &lw.ffn,
                        x_dev,
                        &mut inject,
                        defer,
                    )?;
                    // Scratch đầu ra MoE bị token kế ghi đè: giữ bản sao của token này.
                    crate::gpu::dev_copy(ys + (t * hidden * 4) as u64, tok.y, hidden * 4)?;
                    if defer == 0 {
                        gains_of(&inject, &mut tok_gains[t * hc..(t + 1) * hc]);
                    }
                    routed.push(tok);
                    if let Some(tick) = tick {
                        moe_t += tick.elapsed();
                    }
                }
                if rslots != 0 {
                    let mut injects = vec![0f32; n * hc];
                    super::ffn::chunk_collect(cfg, layer, &mut routed, rslots, &mut injects)?;
                    for t in 0..n {
                        gains_of(
                            &injects[t * hc..(t + 1) * hc],
                            &mut tok_gains[t * hc..(t + 1) * hc],
                        );
                    }
                }
            }
            let tick = profile.then(std::time::Instant::now);
            if warm > 0 {
                for (t, tok) in routed.iter().enumerate().skip(warm_from) {
                    for &id in tok.ids() {
                        let key = llmk_core::ExpertKey {
                            layer: layer as u32,
                            expert: id,
                        };
                        let e = heat.entry(key).or_insert((0, 0));
                        e.0 += 1;
                        e.1 = t * cfg.n_layers + layer;
                    }
                }
            }
            let (cpu, cbuf) = super::ffn::chunk_cpu(
                session,
                cfg,
                layer,
                &lw.ffn,
                &routed,
                self.plan.combine_batch,
                &mut seq.admission,
                // D5: lượt kiểm chạy trên cache đã nóng, giữ chính sách chèn của decode (G1).
                seq.decode_cache.as_mut().filter(|_| verify),
            )?;
            if cbuf != 0 {
                // Bước A: `Some(rỗng)` = đầu ra trượt đã ở hàng `t` của `cbuf`; `Some(v)` = tính
                // trên CPU, chép vào hàng đó; `None` = không có expert trượt.
                let mut flags = vec![0u32; n];
                let mut host: Vec<(usize, &[f32])> = Vec::new();
                for (t, extra) in cpu.iter().enumerate() {
                    if let Some(v) = extra {
                        flags[t] = 1;
                        if !v.is_empty() {
                            host.push((t, v.as_slice()));
                        }
                    }
                }
                let run =
                    crate::gpu::combine_batch(slots, ys, cbuf, &flags, &host, &tok_gains, hidden);
                crate::gpu::dev_free(cbuf);
                run?;
            } else if route_m {
                // D5: combine của cả lô trong một launch, phần expert trượt chép vào `ebuf`.
                let mut flags = vec![0u32; n];
                let mut host: Vec<(usize, &[f32])> = Vec::new();
                for (t, extra) in cpu.iter().enumerate() {
                    if let Some(v) = extra {
                        flags[t] = 1;
                        host.push((t, v.as_slice()));
                    }
                }
                crate::gpu::combine_batch(slots, ys, ebuf, &flags, &host, &tok_gains, hidden)?;
            } else {
                for (t, extra) in cpu.iter().enumerate() {
                    crate::gpu::res_swap(slots[t], bytes)?;
                    crate::gpu::combine(
                        ys + (t * hidden * 4) as u64,
                        None,
                        extra.as_deref(),
                        &tok_gains[t * hc..(t + 1) * hc],
                        hidden,
                    )?;
                }
            }
            if let Some(tick) = tick {
                moe_t += tick.elapsed();
            }
        }
        if verify && let Some(cache) = &mut seq.decode_cache {
            cache.advance(n);
        }
        // Chạy combine cuối trước khi trả buffer; host giữ `starts` tới đây.
        crate::gpu::res_read(&mut seq.state.residual)?;
        drop(tmp);
        drop(starts);
        if profile && dense.stage > 0 {
            let fingerprint = seq
                .state
                .residual
                .iter()
                .fold(0xcbf29ce484222325u64, |acc, x| {
                    (acc ^ u64::from(x.to_bits())).wrapping_mul(0x100000001b3)
                });
            eprintln!("LLMK_PROFILE prefill_last_residual={fingerprint:016x}");
        }
        seq.state.tokens.truncate(base);
        seq.state.tokens.extend_from_slice(tokens);
        let mut hot: Vec<(llmk_core::ExpertKey, (u32, usize))> = heat.into_iter().collect();
        // Nguội trước, nóng sau; hoà thì token gần cuối sau (giống thứ tự LRU).
        hot.sort_unstable_by_key(|&(k, (count, last))| (count, last, k.layer, k.expert));
        let cap = crate::gpu::expert_slots();
        let skip = hot.len().saturating_sub(cap);
        seq.warm_keys = hot[skip..].iter().map(|&(k, _)| k).collect();
        // Cache RAM: theo lần dùng gần nhất (đúng thứ tự LRU mà đuôi từng token để lại).
        hot.sort_unstable_by_key(|&(_, (_, last))| last);
        seq.warm_all = hot.into_iter().map(|(k, _)| k).collect();
        let attn_core = super::attn::take_core_ms();
        if profile {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
            eprintln!(
                "LLMK_PROFILE prefill_batch={n} ple_ms={:.1} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {} dense_ms={:.1} seq_ms={:.1} pcie_upload_ms={:.1} attn_idx_ms={:.1} attn_cpu_ms={:.1} dense_stage={} dense_window={} dense_delta={} dense_attn={}",
                ms(ple_t),
                ms(hc_t),
                ms(linear_t),
                ms(attn_t),
                ms(moe_t),
                crate::gpu::profile_note(),
                super::ffn::moe_note(),
                session.expert_cache_mut().take_stats().note(),
                ms(ple_t + hc_t),
                ms(linear_t + attn_t),
                super::ffn::take_pcie_ms(),
                attn_core.0,
                attn_core.1,
                dense.stage,
                dense.window,
                dense_layers[0],
                dense_layers[1]
            );
        }
        Ok(true)
    }

    /// L1: residual HC nằm trên card suốt token. HC mix và phép cộng residual chạy trên
    /// card; host chỉ đợi card ở lần đọc mà phần CPU thật sự cần (`ba` của DeltaNet, q/k/v
    /// của attention, logits router + `x` cho expert trượt, PLE, đầu ra). `None` khi HC
    /// lớp đầu không chạy được trên card: chưa đổi trạng thái nào, caller dùng đường host.
    fn step_dev(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        token: u32,
        ple: Option<&[f32]>,
    ) -> Result<Option<Vec<f32>>, ExpError> {
        let weights = &self.weights;
        let cfg = &self.cfg;
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        if !crate::gpu::res_write(&seq.state.residual)? {
            return Ok(None);
        }
        let profile = profile_enabled();
        let mut ple_t = std::time::Duration::ZERO;
        let mut hc_t = std::time::Duration::ZERO;
        let mut linear_t = std::time::Duration::ZERO;
        let mut attn_t = std::time::Duration::ZERO;
        let mut moe_t = std::time::Duration::ZERO;
        let mut inject = vec![0f32; hc];
        let mut gains = vec![0f32; hc];
        if let Some(cache) = seq.decode_cache.as_mut() {
            cache.begin_token();
        }
        for (layer, lw) in self.weights.layers.iter().enumerate() {
            if let Some(pw) = &lw.ple {
                let ple = ple.ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                let tick = profile.then(std::time::Instant::now);
                crate::gpu::res_read(&mut seq.state.residual)?;
                super::ple::apply(session, cfg, &mut seq.state, pw, ple)?;
                crate::gpu::res_write(&seq.state.residual)?;
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
            }
            let tick = profile.then(std::time::Instant::now);
            let Some(x_dev) = hc_dev(session, cfg, &lw.hc_attn, true)? else {
                if layer == 0 {
                    return Ok(None);
                }
                return Err(ExpError::Layout(format!("HC lớp {layer} rời card")));
            };
            if let Some(tick) = tick {
                hc_t += tick.elapsed();
            }
            let tick = profile.then(std::time::Instant::now);
            let queued = match &lw.block {
                BlockWeights::Delta(w) => super::deltanet::step_dev(
                    session,
                    cfg,
                    &seq.state,
                    layer,
                    w,
                    x_dev,
                    &mut inject,
                )?,
                BlockWeights::Attn(w) => super::attn::step_dev(
                    session,
                    cfg,
                    &mut seq.state,
                    layer,
                    w,
                    x_dev,
                    &mut inject,
                )?,
            };
            match queued {
                Some(y) => {
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(y, None, None, &gains, hidden)?;
                }
                None => {
                    let mut x = vec![0f32; hidden];
                    crate::gpu::mix_read(&mut inject, Some(&mut x))?;
                    let block = lw
                        .block
                        .host_step(session, cfg, &mut seq.state, layer, &x)?;
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(0, Some(&block), None, &gains, hidden)?;
                }
            }
            if let Some(tick) = tick {
                if cfg.recurrent[layer] {
                    linear_t += tick.elapsed();
                } else {
                    attn_t += tick.elapsed();
                }
            }
            let tick = profile.then(std::time::Instant::now);
            let x_dev = hc_dev(session, cfg, &lw.hc_ffn, true)?
                .ok_or_else(|| ExpError::Layout(format!("HC ffn lớp {layer} rời card")))?;
            if let Some(tick) = tick {
                hc_t += tick.elapsed();
            }
            let tick = profile.then(std::time::Instant::now);
            match super::ffn::step_dev(
                session,
                cfg,
                layer,
                &weights.layers,
                x_dev,
                &mut inject,
                seq.decode_cache.as_mut(),
                &mut seq.admission,
            )? {
                super::ffn::DevFfn::Queued { y, cpu } => {
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(y, None, cpu.as_deref(), &gains, hidden)?;
                }
                super::ffn::DevFfn::Host { x } => {
                    let moe = super::ffn::step(session, cfg, layer, &lw.ffn, &x)?;
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(0, Some(&moe), None, &gains, hidden)?;
                }
            }
            if let Some(tick) = tick {
                moe_t += tick.elapsed();
            }
        }
        seq.state.tokens.push(token);
        let tick = profile.then(std::time::Instant::now);
        hc_dev(session, cfg, &weights.head, false)?
            .ok_or_else(|| ExpError::Layout("HC đầu ra rời card".into()))?;
        let mut mixed = vec![0f32; hidden];
        crate::gpu::mix_read(&mut [], Some(&mut mixed))?;
        if let Some(tick) = tick {
            hc_t += tick.elapsed();
            eprintln!(
                "LLMK_PROFILE ple_ms={:.1} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {} {} g1_mode={} g1_pf={} g1_hit={}",
                ple_t.as_secs_f64() * 1000.0,
                hc_t.as_secs_f64() * 1000.0,
                linear_t.as_secs_f64() * 1000.0,
                attn_t.as_secs_f64() * 1000.0,
                moe_t.as_secs_f64() * 1000.0,
                crate::gpu::profile_note(),
                super::ffn::moe_note(),
                super::attn::attn_note(),
                session.expert_cache_mut().take_stats().note(),
                seq.decode_cache.as_ref().map_or(0, |c| c.mode()),
                seq.decode_cache.as_ref().map_or(0, |c| c.uploads),
                seq.decode_cache.as_ref().map_or(0, |c| c.hits),
            );
        }
        Ok(Some(mixed))
    }
}

/// D3: vùng device tạm của một lô prefill. Khi bỏ, kể cả trên đường lỗi, đợi stream (combine
/// đang treo và copy expert) rồi mới trả bộ nhớ, để không lệnh đã xếp nào đọc vùng đã giải phóng.
#[derive(Default)]
struct DevBufs(Vec<u64>);

impl DevBufs {
    fn alloc(&mut self, bytes: usize) -> Result<u64, ExpError> {
        let ptr = crate::gpu::dev_alloc(bytes)?;
        self.0.push(ptr);
        Ok(ptr)
    }
}

impl Drop for DevBufs {
    fn drop(&mut self) {
        if self.0.is_empty() {
            return;
        }
        crate::gpu::dev_settle();
        for ptr in self.0.drain(..) {
            crate::gpu::dev_free(ptr);
        }
    }
}

/// Job HC trên card với trọng số `w`.
fn hc_job<'a>(
    session: &'a Session,
    cfg: &ExpConfig,
    w: &HcWeights,
    with_inject: bool,
) -> crate::gpu::HcResJob<'a> {
    crate::gpu::HcResJob {
        norm_raw: session.resident(w.norm),
        down: w.down.bytes(session),
        up: w.up.bytes(session),
        hc: cfg.hc,
        hidden: cfg.hidden,
        rank: cfg.rank,
        with_inject,
        eps: cfg.eps,
    }
}

/// Xếp `HC_MIX` với trọng số `w` lên card, không đợi. `Some(con trỏ mixed)` khi đã xếp.
fn hc_dev(
    session: &Session,
    cfg: &ExpConfig,
    w: &HcWeights,
    with_inject: bool,
) -> Result<Option<u64>, ExpError> {
    Ok(crate::gpu::hc_res(&crate::gpu::HcResJob {
        norm_raw: session.resident(w.norm),
        down: w.down.bytes(session),
        up: w.up.bytes(session),
        hc: cfg.hc,
        hidden: cfg.hidden,
        rank: cfg.rank,
        with_inject,
        eps: cfg.eps,
    })?)
}

/// `gain[s] = 2·sigmoid(inject[s])`, đúng như `hc::combine` trên CPU.
fn gains_of(inject: &[f32], gains: &mut [f32]) {
    for (gain, inj) in gains.iter_mut().zip(inject) {
        *gain = 2.0 * super::math::sigmoid(*inj);
    }
}

fn profile_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PROFILE.on())
}
