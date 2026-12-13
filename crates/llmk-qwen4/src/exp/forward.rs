use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::state::ExpState;
use super::weights::{BlockWeights, HcWeights, Weights};

pub struct ExpModel {
    cfg: ExpConfig,
    state: ExpState,
    /// Trọng số theo lớp cho đường GPU, tra tên ở token đầu (L5).
    weights: Option<Weights>,
    /// Bước 1: expert (lớp, ID) router chọn trong `LLMK_PREFILL_WARM` token cuối của lô prefill
    /// gần nhất, xếp từ nguội tới nóng, cắt còn số slot card. `prefill_warm` dùng rồi xoá.
    warm_keys: Vec<llmk_core::ExpertKey>,
    /// Mọi expert trong cửa sổ, nguội tới nóng: làm nóng cache RAM trước (`LLMK_PREFILL_WARM_RAM`).
    warm_all: Vec<llmk_core::ExpertKey>,
}

/// Bước 1: số token cuối lô prefill dùng để đếm tần suất expert (`LLMK_PREFILL_WARM`, mặc định
/// `PREFILL_WARM_DEFAULT`). `0` tắt làm nóng cache card.
pub const PREFILL_WARM_DEFAULT: usize = 128;

pub fn prefill_warm_window() -> usize {
    use std::sync::OnceLock;
    static W: OnceLock<usize> = OnceLock::new();
    *W.get_or_init(|| {
        std::env::var("LLMK_PREFILL_WARM")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(PREFILL_WARM_DEFAULT)
    })
}

impl ExpModel {
    pub fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    pub fn load(index: &llmk_core::GgufIndex) -> Result<Self, ExpError> {
        let cfg = ExpConfig::load(index).map_err(ExpError::Layout)?;
        let state = ExpState::new(&cfg);
        Ok(Self {
            cfg,
            state,
            weights: None,
            warm_keys: Vec::new(),
            warm_all: Vec::new(),
        })
    }

    pub fn step(
        &mut self,
        session: &mut Session,
        embed: &[f32],
        token: u32,
    ) -> Result<Vec<f32>, ExpError> {
        if embed.len() != self.cfg.hidden {
            return Err(ExpError::Layout("embedding không khớp hidden".into()));
        }
        let cfg = &self.cfg;
        let pos_tokens = self.state.tokens.clone();
        let ple = if cfg.ple_layers.iter().any(|layer| *layer < cfg.n_layers) {
            Some(super::ple::gather(session, cfg, &pos_tokens, token)?)
        } else {
            None
        };
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        for s in 0..hc {
            self.state.residual[s * hidden..(s + 1) * hidden].copy_from_slice(embed);
        }
        if crate::gpu::gpu_on()
            && let Some(out) = self.step_dev(session, token, ple.as_deref())?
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
        for layer in 0..cfg.n_layers {
            if cfg.ple_layers.contains(&layer) {
                let ple = ple
                    .as_deref()
                    .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                let tick = profile.then(std::time::Instant::now);
                super::ple::apply(session, cfg, &mut self.state, layer, ple)?;
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
            }
            let tick = profile.then(std::time::Instant::now);
            let attn = super::hc::mix(
                session,
                &self.state.residual,
                &format!("blk.{layer}.hc_attn_norm.weight"),
                &format!("blk.{layer}.hc_attn_down_inject.weight"),
                &format!("blk.{layer}.hc_attn_up.weight"),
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
            let block = if cfg.recurrent[layer] {
                super::deltanet::step(session, cfg, &mut self.state, layer, &attn.mixed)?
            } else {
                super::attn::step(session, cfg, &mut self.state, layer, &attn.mixed)?
            };
            if let Some(tick) = tick {
                if cfg.recurrent[layer] {
                    linear_t += tick.elapsed();
                } else {
                    attn_t += tick.elapsed();
                }
            }
            super::hc::combine(&mut self.state.residual, &block, &attn.inject, hc, hidden);
            let tick = profile.then(std::time::Instant::now);
            let ffn = super::hc::mix(
                session,
                &self.state.residual,
                &format!("blk.{layer}.hc_ffn_norm.weight"),
                &format!("blk.{layer}.hc_ffn_down_inject.weight"),
                &format!("blk.{layer}.hc_ffn_up.weight"),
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
            let moe = super::ffn::step(session, cfg, layer, &ffn.mixed)?;
            if let Some(tick) = tick {
                moe_t += tick.elapsed();
            }
            super::hc::combine(&mut self.state.residual, &moe, &ffn.inject, hc, hidden);
        }
        self.state.tokens.push(token);
        let tick = profile.then(std::time::Instant::now);
        let head = super::hc::mix(
            session,
            &self.state.residual,
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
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
        &mut self,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
    ) -> Result<bool, ExpError> {
        let n = tokens.len();
        if n < 2
            || embeds.len() != n
            || !crate::gpu::gpu_on()
            || !super::ffn::chunk_ready(&self.cfg)
        {
            return Ok(false);
        }
        if embeds.iter().any(|e| e.len() != self.cfg.hidden) {
            return Err(ExpError::Layout("embedding không khớp hidden".into()));
        }
        if self.weights.is_none() {
            match Weights::load(session, &self.cfg) {
                Ok(weights) => self.weights = Some(weights),
                Err(_) => return Ok(false),
            }
        }
        let Some(weights) = self.weights.take() else {
            return Ok(false);
        };
        let hidden = self.cfg.hidden;
        let bytes = self.cfg.hc * hidden * 4;
        let mut bufs: Vec<u64> = Vec::with_capacity(n);
        let mut result = Ok(true);
        for _ in 0..n {
            match crate::gpu::dev_alloc(bytes) {
                Ok(ptr) => bufs.push(ptr),
                Err(err) => {
                    result = Err(err.into());
                    break;
                }
            }
        }
        let mut orig = None;
        if result.is_ok() {
            // Đầu ra MoE của cả lô: `hidden` f32 mỗi token.
            result = match crate::gpu::dev_alloc(n * hidden * 4) {
                Ok(ys) => {
                    let swapped = crate::gpu::res_swap(bufs[0], bytes);
                    let run = match swapped {
                        Ok(old) => {
                            orig = Some(old);
                            self.chunk_dev(session, &weights, embeds, tokens, &bufs, ys, bytes)
                        }
                        Err(err) => Err(err.into()),
                    };
                    if let Some((ptr, cap)) = orig {
                        let back = crate::gpu::res_swap(ptr, cap);
                        crate::gpu::dev_free(ys);
                        run.and_then(|ok| back.map(|_| ok).map_err(Into::into))
                    } else {
                        crate::gpu::dev_free(ys);
                        run
                    }
                }
                Err(err) => Err(err.into()),
            };
        }
        for ptr in bufs {
            crate::gpu::dev_free(ptr);
        }
        self.weights = Some(weights);
        result
    }

    /// Bước 1: sau lô prefill cuối (không chạy đuôi từng token), chép expert hay dùng nhất
    /// trong `LLMK_PREFILL_WARM` token cuối lên card, nóng nhất vào sau cùng (đầu MRU). Chỉ
    /// lấy expert đã có trong RAM. Không đổi trạng thái model, nên không đổi đầu ra.
    pub fn prefill_warm(&mut self, session: &mut Session) -> Result<(), ExpError> {
        let keys = std::mem::take(&mut self.warm_keys);
        let all = std::mem::take(&mut self.warm_all);
        if keys.is_empty() || !crate::gpu::gpu_on() {
            return Ok(());
        }
        let Some(weights) = self.weights.as_ref() else {
            return Ok(());
        };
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
        &mut self,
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
        let base = self.state.tokens.len();
        let profile = profile_enabled();
        let tick = profile.then(std::time::Instant::now);
        let has_ple = cfg.ple_layers.iter().any(|layer| *layer < cfg.n_layers);
        let mut ples: Vec<Option<Vec<f32>>> = Vec::with_capacity(n);
        let mut prefix = self.state.tokens.clone();
        for &token in tokens {
            ples.push(if has_ple {
                Some(super::ple::gather(session, cfg, &prefix, token)?)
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
        // Bước 1: tần suất (lớp, ID) trong `warm` token cuối: (số lần, vị trí gần nhất).
        let warm = prefill_warm_window();
        let warm_from = n.saturating_sub(warm);
        let mut heat: std::collections::HashMap<llmk_core::ExpertKey, (u32, usize)> =
            std::collections::HashMap::new();
        let _ = super::ffn::take_pcie_ms();
        let _ = super::attn::take_core_ms();
        for layer in 0..cfg.n_layers {
            let lw = &weights.layers[layer];
            let mut routed = Vec::with_capacity(n);
            // M4: DeltaNet hai lượt. Lượt 1 (mọi token): PLE, HC, `ba = beta·x`; giữ `x` và
            // `inject` trên card. Một lần đọc cho cả lớp, rồi lượt 2 chạy phần tuần tự.
            let mut d2: Option<Vec<f32>> = None;
            // Bước 7: GEMV key/value PLE chỉ phụ thuộc token, nên cả lô gộp thành GEMM.
            let ple_kv = if cfg.ple_layers.contains(&layer) && dense_gemm_on() {
                let tick = profile.then(std::time::Instant::now);
                let kv = super::ple::batch_kv(session, cfg, layer, &ples)?;
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
                kv
            } else {
                None
            };
            // Có key/value của cả lô thì PLE chạy hết các token trước vòng token (residual từng
            // token độc lập, lịch sử conv PLE vẫn theo thứ tự token), nên chỉ đợi card một lần.
            let ple_done = if let Some((keys, values)) = &ple_kv {
                let tick = profile.then(std::time::Instant::now);
                let width = hc * hidden;
                let mut residuals = vec![0f32; n * width];
                for t in 0..n {
                    crate::gpu::res_swap(slots[t], bytes)?;
                    crate::gpu::res_read(&mut residuals[t * width..(t + 1) * width])?;
                }
                super::ple::apply_batch(
                    session,
                    cfg,
                    &mut self.state,
                    layer,
                    keys,
                    values,
                    &mut residuals,
                )?;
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
                    if super::deltanet::chunk_on()
                        && super::deltanet::chunk_ready(session, cfg, &self.state, layer, w) =>
                {
                    Some(w)
                }
                _ => None,
            };
            if let Some(w) = d2w {
                {
                    if d2buf == 0 {
                        d2buf = crate::gpu::dev_alloc(n * (hidden + nba + hcp) * 4)?;
                    }
                    let bab = d2buf + (n * hidden * 4) as u64;
                    let ib = bab + (n * nba * 4) as u64;
                    // Bước 8: HC attention của cả lô trong vài launch (residual các token độc lập,
                    // PLE của lớp đã chạy trước vòng token).
                    let hc_done = if hc_batch_on() && (ple_done || !cfg.ple_layers.contains(&layer))
                    {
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
                    for t in 0..n {
                        self.state.tokens.truncate(base);
                        self.state.tokens.extend_from_slice(&tokens[..t]);
                        crate::gpu::res_swap(slots[t], bytes)?;
                        let xt = d2buf + (t * hidden * 4) as u64;
                        if !hc_done {
                            if !ple_done && cfg.ple_layers.contains(&layer) {
                                let ple = ples[t]
                                    .as_deref()
                                    .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                                let tick = profile.then(std::time::Instant::now);
                                crate::gpu::res_read(&mut self.state.residual)?;
                                super::ple::apply(session, cfg, &mut self.state, layer, ple)?;
                                crate::gpu::res_write(&self.state.residual)?;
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
                            &self.state,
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
            // Bước 9: lớp không đi DeltaNet hai lượt (attention): HC trước khối của cả lô theo lô;
            // attention có indexer thì q/khoá indexer của các token quá `indexer_topk` vị trí
            // cũng tính trước cả lô (một lần đợi card).
            let bw = hc + hidden;
            let blk_hc = if d2.is_none()
                && hc_batch_on()
                && (ple_done || !cfg.ple_layers.contains(&layer))
            {
                if ffbuf == 0 {
                    ffbuf = crate::gpu::dev_alloc(n * bw * 4)?;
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
            if let (true, true, BlockWeights::Attn(w)) = (blk_hc, idx_batch_on(), &lw.block) {
                let compress = cfg.compress.get(layer).copied().unwrap_or(0).max(0) as usize;
                let t0 = cfg.indexer_topk.saturating_sub(base);
                if compress > 1 && t0 < n {
                    let tick = profile.then(std::time::Instant::now);
                    idx_pre = super::attn::indexer_batch(
                        session,
                        cfg,
                        layer,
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
            for t in 0..n {
                self.state.tokens.truncate(base);
                self.state.tokens.extend_from_slice(&tokens[..t]);
                crate::gpu::res_swap(slots[t], bytes)?;
                if let (Some(all), BlockWeights::Delta(w)) = (d2.as_deref(), &lw.block) {
                    let tick = profile.then(std::time::Instant::now);
                    let xt = d2buf + (t * hidden * 4) as u64;
                    let y = super::deltanet::chunk_tail(
                        session,
                        cfg,
                        &self.state,
                        layer,
                        w,
                        xt,
                        &all[t * nba..(t + 1) * nba],
                    )?;
                    let io = n * nba + t * hcp;
                    inject.copy_from_slice(&all[io..io + hc]);
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(y, None, None, &gains, hidden)?;
                    if let Some(tick) = tick {
                        linear_t += tick.elapsed();
                    }
                } else {
                    if !ple_done && cfg.ple_layers.contains(&layer) {
                        let ple = ples[t]
                            .as_deref()
                            .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                        let tick = profile.then(std::time::Instant::now);
                        crate::gpu::res_read(&mut self.state.residual)?;
                        super::ple::apply(session, cfg, &mut self.state, layer, ple)?;
                        crate::gpu::res_write(&self.state.residual)?;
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
                            &self.state,
                            layer,
                            w,
                            x_dev,
                            &mut inject,
                        )?,
                        BlockWeights::Attn(w) => super::attn::step_dev_pre(
                            session,
                            cfg,
                            &mut self.state,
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
                            let block = if cfg.recurrent[layer] {
                                super::deltanet::step(session, cfg, &mut self.state, layer, &x)?
                            } else {
                                super::attn::step(session, cfg, &mut self.state, layer, &x)?
                            };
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
            // Bước 8: HC trước FFN của cả lô trong vài launch. Token `t` ghi [inject | mixed]
            // liền nhau ở `ffbuf`, chép vào chỗ của HC thường để router đọc như cũ.
            // Bước A2: router + shared expert của cả lô trên card, một lần đợi mỗi lớp.
            let mut route_b = false;
            if hc_batch_on() && super::ffn::route_batch_on() {
                if xbuf == 0 {
                    xbuf = crate::gpu::dev_alloc(n * hidden * 4)?;
                    injbuf = crate::gpu::dev_alloc((n * hc).next_multiple_of(4) * 4)?;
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
            if !route_b {
                let ffw = hc + hidden;
                let ffn_hc = if hc_batch_on() {
                    if ffbuf == 0 {
                        ffbuf = crate::gpu::dev_alloc(n * ffw * 4)?;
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
                            rslots = crate::gpu::dev_alloc(n * rslot_bytes)?;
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
                super::ffn::comb_batch_on(),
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
        // Chạy combine cuối trước khi trả buffer; host giữ `starts` tới đây.
        crate::gpu::res_read(&mut self.state.residual)?;
        if rslots != 0 {
            crate::gpu::dev_free(rslots);
        }
        if d2buf != 0 {
            crate::gpu::dev_free(d2buf);
        }
        if ffbuf != 0 {
            crate::gpu::dev_free(ffbuf);
        }
        if xbuf != 0 {
            crate::gpu::dev_free(xbuf);
        }
        if injbuf != 0 {
            crate::gpu::dev_free(injbuf);
        }
        drop(starts);
        self.state.tokens.truncate(base);
        self.state.tokens.extend_from_slice(tokens);
        let mut hot: Vec<(llmk_core::ExpertKey, (u32, usize))> = heat.into_iter().collect();
        // Nguội trước, nóng sau; hoà thì token gần cuối sau (giống thứ tự LRU).
        hot.sort_unstable_by_key(|&(k, (count, last))| (count, last, k.layer, k.expert));
        let cap = crate::gpu::expert_slots();
        let skip = hot.len().saturating_sub(cap);
        self.warm_keys = hot[skip..].iter().map(|&(k, _)| k).collect();
        // Cache RAM: theo lần dùng gần nhất (đúng thứ tự LRU mà đuôi từng token để lại).
        hot.sort_unstable_by_key(|&(_, (_, last))| last);
        self.warm_all = hot.into_iter().map(|(k, _)| k).collect();
        let attn_core = super::attn::take_core_ms();
        if profile {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
            eprintln!(
                "LLMK_PROFILE prefill_batch={n} ple_ms={:.1} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {} dense_ms={:.1} seq_ms={:.1} pcie_upload_ms={:.1} attn_idx_ms={:.1} attn_cpu_ms={:.1}",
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
            );
        }
        Ok(true)
    }

    /// L1: residual HC nằm trên card suốt token. HC mix và phép cộng residual chạy trên
    /// card; host chỉ đợi card ở lần đọc mà phần CPU thật sự cần (`ba` của DeltaNet, q/k/v
    /// của attention, logits router + `x` cho expert trượt, PLE, đầu ra). `None` khi HC
    /// lớp đầu không chạy được trên card: chưa đổi trạng thái nào, caller dùng đường host.
    fn step_dev(
        &mut self,
        session: &mut Session,
        token: u32,
        ple: Option<&[f32]>,
    ) -> Result<Option<Vec<f32>>, ExpError> {
        if self.weights.is_none() {
            // L5: tra tên tensor một lần. Model thiếu tensor nào thì để đường host lo.
            match Weights::load(session, &self.cfg) {
                Ok(weights) => self.weights = Some(weights),
                Err(_) => return Ok(None),
            }
        }
        let Some(weights) = self.weights.as_ref() else {
            return Ok(None);
        };
        let cfg = &self.cfg;
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        if !crate::gpu::res_write(&self.state.residual)? {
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
        for layer in 0..cfg.n_layers {
            if cfg.ple_layers.contains(&layer) {
                let ple = ple.ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                let tick = profile.then(std::time::Instant::now);
                crate::gpu::res_read(&mut self.state.residual)?;
                super::ple::apply(session, cfg, &mut self.state, layer, ple)?;
                crate::gpu::res_write(&self.state.residual)?;
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
            }
            let tick = profile.then(std::time::Instant::now);
            let lw = &weights.layers[layer];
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
                    &self.state,
                    layer,
                    w,
                    x_dev,
                    &mut inject,
                )?,
                BlockWeights::Attn(w) => super::attn::step_dev(
                    session,
                    cfg,
                    &mut self.state,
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
                    let block = if cfg.recurrent[layer] {
                        super::deltanet::step(session, cfg, &mut self.state, layer, &x)?
                    } else {
                        super::attn::step(session, cfg, &mut self.state, layer, &x)?
                    };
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
            match super::ffn::step_dev(session, cfg, layer, &lw.ffn, x_dev, &mut inject)? {
                super::ffn::DevFfn::Queued { y, cpu } => {
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(y, None, cpu.as_deref(), &gains, hidden)?;
                }
                super::ffn::DevFfn::Host { x } => {
                    let moe = super::ffn::step(session, cfg, layer, &x)?;
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(0, Some(&moe), None, &gains, hidden)?;
                }
            }
            if let Some(tick) = tick {
                moe_t += tick.elapsed();
            }
        }
        self.state.tokens.push(token);
        let tick = profile.then(std::time::Instant::now);
        hc_dev(session, cfg, &weights.head, false)?
            .ok_or_else(|| ExpError::Layout("HC đầu ra rời card".into()))?;
        let mut mixed = vec![0f32; hidden];
        crate::gpu::mix_read(&mut [], Some(&mut mixed))?;
        if let Some(tick) = tick {
            hc_t += tick.elapsed();
            eprintln!(
                "LLMK_PROFILE ple_ms={:.1} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {} {}",
                ple_t.as_secs_f64() * 1000.0,
                hc_t.as_secs_f64() * 1000.0,
                linear_t.as_secs_f64() * 1000.0,
                attn_t.as_secs_f64() * 1000.0,
                moe_t.as_secs_f64() * 1000.0,
                crate::gpu::profile_note(),
                super::ffn::moe_note(),
                super::attn::attn_note(),
                session.expert_cache_mut().take_stats().note(),
            );
        }
        Ok(Some(mixed))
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
        down: session.resident(w.down),
        up: session.resident(w.up),
        hc: cfg.hc,
        hidden: cfg.hidden,
        rank: cfg.rank,
        with_inject,
        eps: cfg.eps,
    }
}

/// Bước 9: `LLMK_GPU_IDX_BATCH=0` tắt tính trước q/khoá indexer của cả lô khi prefill.
fn idx_batch_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LLMK_GPU_IDX_BATCH").map_or(true, |v| v != "0"))
}

/// Bước 8: `LLMK_GPU_HC_BATCH=0` tắt HC theo lô khi prefill (quay về HC từng token).
fn hc_batch_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LLMK_GPU_HC_BATCH").map_or(true, |v| v != "0"))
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
        down: session.resident(w.down),
        up: session.resident(w.up),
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

/// Bước 7: `LLMK_GPU_DENSE_GEMM=0` tắt GEMM theo lô cho key/value PLE khi prefill.
fn dense_gemm_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LLMK_GPU_DENSE_GEMM").map_or(true, |v| v != "0"))
}

fn profile_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LLMK_PROFILE").is_some())
}
