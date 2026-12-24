//! Prefill và lượt kiểm theo lô của `ExpModel`, cùng bước decode trên card.

use super::super::plan::Prefill;
use super::chunk_run::Lot;
use super::*;
use llmk_consts::decoder::exp::forward::PREFILL_TEMPS;
use llmk_core::ShareRam;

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
        will_warm: bool,
    ) -> Result<bool, ExpError> {
        let purpose = if will_warm {
            ChunkPurpose::BeforeWarm
        } else {
            ChunkPurpose::Prefill
        };
        let ran = self.chunk_run(seq, session, embeds, tokens, None, purpose)?;
        if !ran {
            self.paths.fallback(tokens.len());
        }
        Ok(ran)
    }

    /// D5: chạy `tokens` (token hiện tại rồi các token đoán) trong một lượt theo lô và trả đầu
    /// ra HC cuối của từng vị trí cùng điểm phục hồi lấy ngay trước lượt. `None`: đường card
    /// không kiểm được, chưa đổi trạng thái nào. Caller chốt bằng `finish_verify`.
    pub(crate) fn verify_chunk(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
    ) -> Result<Option<Verified>, ExpError> {
        if tokens.len() < 2 || !crate::gpu::gpu_on() || !self.plan.card_router() {
            return Ok(None);
        }
        if self.lengthen(seq, tokens.len())? {
            // Chuỗi dài chỉ có đường từng token.
            return Ok(None);
        }
        if let Some(done) = self.verify_lot(seq, session, embeds, tokens)? {
            return Ok(Some(done));
        }
        let n = tokens.len();
        let host = self.weights.layers.iter().enumerate().any(|(layer, lw)| {
            matches!(&lw.block, BlockWeights::Delta(w)
                if !super::super::deltanet::chunk_ready(session, &self.cfg, &seq.state, layer, w))
        });
        // Lô dense từ 16 hàng dùng kernel khác, không có điểm dừng từng hàng.
        let save = !host && n <= llmk_consts::decoder::decode::VERIFY_MAX + 1;
        let buf = &mut seq.verify;
        let Some(prefix) = crate::gpu::seq_save(if save { n - 1 } else { 0 }, &mut buf.dev_kv)?
        else {
            return Ok(None);
        };
        if host {
            buf.s.clone_from(&seq.state.ssm_s);
            buf.conv.clone_from(&seq.state.ssm_conv);
        }
        buf.active = if prefix { n - 1 } else { 0 };
        let count = buf.active.max(1);
        if buf.rows.len() < count {
            buf.rows.resize_with(count, Default::default);
        }
        for (i, row) in buf.rows[..count].iter_mut().enumerate() {
            row.prepare(&seq.state, if prefix { i + 1 } else { 0 });
        }
        seq.admission.verify_begin(seq.decode_cache.is_some());
        if let Some(cache) = &mut seq.decode_cache {
            cache.verify_begin();
        }
        let mut heads = Vec::with_capacity(n);
        let ran = self.chunk_decode(seq, session, embeds, tokens, Some(&mut heads));
        seq.verify.active = 0;
        // Lỗi sau khi ghi trạng thái phải huỷ chuỗi.
        let mark = SeqMark {
            prefix,
            n,
            host,
            relay: false,
        };
        Ok(ran?.then_some((mark, heads)))
    }

    /// D5: nạp lại phần token đã được nhận sau khi cuộn về trước lượt, một lượt theo lô không cần LM head.
    /// `false`: chưa đổi trạng thái nào, caller nạp từng token.
    pub(crate) fn replay_chunk(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
    ) -> Result<bool, ExpError> {
        if tokens.len() < 2 || !crate::gpu::gpu_on() || !self.plan.card_router() {
            return Ok(false);
        }
        if self.lengthen(seq, tokens.len())? {
            return Ok(false);
        }
        self.chunk_decode(seq, session, embeds, tokens, None)
    }

    /// Lô nhỏ trên cache expert đã nóng: MoE như decode (trúng trên card, trượt về CPU).
    pub(super) fn chunk_decode(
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
        let _cpu = super::super::ffn::MissOnCpu::scope();
        let ran = self.chunk_run(seq, session, embeds, tokens, heads, ChunkPurpose::Decode);
        (seq.warm_keys, seq.warm_all) = warm;
        ran
    }

    /// Chốt đúng số đầu vào đã nhận. Trả false khi caller cần nạp lại từ đầu lượt.
    pub(crate) fn finish_verify(
        &self,
        seq: &mut ExpSequence,
        session: &Session,
        mark: SeqMark,
        accepted: usize,
    ) -> Result<bool, ExpError> {
        let full = accepted == mark.n;
        let keep = if full || mark.prefix { accepted } else { 0 };
        if mark.relay {
            self.lot_settle(seq, session, mark.n, keep)?;
        } else {
            seq.admission.verify_end(mark.n, keep);
            if let Some(cache) = &mut seq.decode_cache {
                cache.verify_end(mark.n, keep);
            }
        }
        if full {
            return Ok(true);
        }

        let buf = &mut seq.verify;
        let i = keep.saturating_sub(1);
        let kv_dim = self.cfg.n_kv * self.cfg.head_dim;
        if mark.prefix {
            buf.rows[i].kv_lengths(kv_dim, &mut buf.dev_kv);
            // Lô tiếp sức không đọc residual về host, như bước một token.
            if !mark.relay {
                let width = seq.state.residual.len();
                seq.state
                    .residual
                    .copy_from_slice(&buf.residuals[i * width..(i + 1) * width]);
            }
        } else if mark.host {
            seq.state.ssm_s.clone_from(&buf.s);
            seq.state.ssm_conv.clone_from(&buf.conv);
        }
        crate::gpu::seq_restore(i, &buf.dev_kv)?;
        seq.state.rewind(&buf.rows[i], kv_dim);
        Ok(mark.prefix)
    }

    /// D5: HC đầu ra của từng token trong lô, đọc từ residual riêng của token đó.
    pub(super) fn chunk_heads(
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

    pub(super) fn chunk_run(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embeds: &[Vec<f32>],
        tokens: &[u32],
        heads: Option<&mut Vec<Vec<f32>>>,
        purpose: ChunkPurpose,
    ) -> Result<bool, ExpError> {
        let n = tokens.len();
        // Lượt kiểm (Decode) chỉ có trên đường router 256/8 cố định. Lịch router CPU còn chặn lô
        // vượt cỡ lưới kernel HC/combine theo lô, trước khi đổi residual.
        let host = self.plan.prefill == Prefill::HostRows;
        let grid = n <= 65_535
            && n.checked_mul(self.cfg.hc * self.cfg.hidden)
                .is_some_and(|v| v <= u32::MAX as usize);
        let off = match purpose {
            ChunkPurpose::Decode => !self.plan.card_router(),
            _ => self.plan.prefill == Prefill::Off || (host && !grid),
        };
        if n < 2 || embeds.len() != n || !crate::gpu::gpu_on() || off {
            return Ok(false);
        }
        if embeds.iter().any(|e| e.len() != self.cfg.hidden) {
            return Err(ExpError::Layout("embedding không khớp hidden".into()));
        }
        // MoE theo lô giữ mọi expert của một lớp trong RAM cùng lúc; đi từng token chỉ giữ k ô.
        // `HostRows` tự xét ở từng lớp.
        let unique = self.cfg.experts.min(n.saturating_mul(self.cfg.top_k));
        if !host && unique > session.expert_cache().available() {
            return Ok(false);
        }
        self.lengthen(seq, n)?;
        let bytes = self.plan.bytes.residual;
        // Đầu ra MoE của cả lô: `hidden` f32 mỗi token.
        let too_big = || ExpError::Layout("lô prefill quá lớn".into());
        let ys_bytes = n.checked_mul(self.plan.bytes.hidden).ok_or_else(too_big)?;
        let mut held = DevBufs::default();
        // D3: một khối cho mọi residual và đầu ra MoE. Lát căn 256 byte để kernel đọc theo khối
        // 16 byte không lệch; hai lát kề nhau không chồng vì stride >= bytes.
        let (bufs, ys): (Vec<u64>, u64) = {
            let stride = bytes.next_multiple_of(256);
            let rows = n.checked_mul(stride).ok_or_else(too_big)?;
            let need = rows.checked_add(ys_bytes).ok_or_else(too_big)?;
            if purpose != ChunkPurpose::Decode {
                // Vùng tạm của các lớp lớn theo lô như residual, cộng một phần cố định.
                let bytes = (need as u64).saturating_mul(2) + PREFILL_TEMPS;
                crate::gpu::prefill_reserve(bytes, seq.state.tokens.len() + n, n)?;
            }
            let base = held.alloc(need)?;
            (
                (0..n).map(|t| base + (t * stride) as u64).collect(),
                base + rows as u64,
            )
        };
        let report = purpose != ChunkPurpose::Decode;
        if report {
            crate::gpu::mem_report("prefill_alloc");
        }
        let orig = crate::gpu::res_swap(bufs[0], bytes)?;
        let tick = (!report && profile_enabled()).then(std::time::Instant::now);
        let lot = Lot {
            tokens,
            slots: &bufs,
            bytes,
            ys,
            packed: packed_base(&bufs, bytes, self.cfg.hc * self.cfg.hidden),
            purpose,
        };
        let mut run = self.chunk_dev(seq, session, embeds, lot);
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
    ///
    /// Có câu hỏi cũ giống câu này thì xếp lại theo expert mà câu trả lời cũ đã dùng, và decode nhận chúng
    /// sớm hơn expert khác. `ahead`: đang rảnh (đọc trước), chép sẵn luôn cả những expert đó.
    pub fn prefill_warm(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        ahead: bool,
    ) -> Result<(), ExpError> {
        let known = (crate::gpu::gpu_on() && !self.on_card())
            .then(|| super::super::habit::rank(ahead))
            .flatten();
        if ahead {
            let Some(order) = &known else {
                return Ok(());
            };
            seq.warm_keys.clone_from(order);
        }
        // G1 chỉ hiểu router 256/8 (ID 8 bit, ngưỡng theo 8 ô): lịch router CPU không dùng.
        seq.decode_cache = if self.plan.prefill == Prefill::HostRows {
            None
        } else {
            super::super::copy_plan::DecodeCache::configured(
                self.cfg.n_layers,
                !seq.warm_keys.is_empty(),
            )
        };
        let mut keys = std::mem::take(&mut seq.warm_keys);
        let mut all = std::mem::take(&mut seq.warm_all);
        if session.giving_ram() {
            // Làm nóng cache không đáng để đọc lại vài GB từ đĩa vào RAM đang thiếu.
            keys.retain(|key| crate::gpu::expert_cached(*key) || session.in_ram(*key));
            all.retain(|key| session.in_ram(*key));
        }
        if keys.is_empty() || !crate::gpu::gpu_on() {
            return Ok(());
        }
        let weights = &self.weights;
        let tick = std::time::Instant::now();
        let ffns: Vec<&super::super::weights::FfnWeights> =
            weights.layers.iter().map(|l| &l.ffn).collect();
        // Card chỉ giữ expert nóng nhất của cửa sổ cuối, vừa sức chứa decode: decode không phụ
        // thuộc thời điểm chép của prefill.
        let fit = crate::gpu::settle_decode(&keys, self.cfg.n_layers * self.cfg.experts)?;
        // Xếp lại sau khi đã chọn: cùng những expert đó nên không phải chép thêm.
        let mut hot = super::super::copy_plan::hot_tail(&keys, fit).to_vec();
        if let Some(order) = &known {
            super::super::copy_plan::follow(&mut hot, order);
            if let Some(cache) = &mut seq.decode_cache {
                // Rộng hơn sức chứa một chút: phần đầu danh sách có thể không dùng tới.
                let likely = (fit + fit / 4).min(order.len());
                cache.expect(super::super::copy_plan::hot_tail(order, likely));
            }
        }
        let hot = &hot[..];
        let ram_read = super::super::ffn::warm_ram(session, &all)?;
        let ram_ms = tick.elapsed().as_secs_f64() * 1000.0;
        let (up, touched, skipped) = super::super::ffn::warm(session, &self.cfg, &ffns, hot)?;
        // Đợi chép xong: thời gian prefill gồm cả lượt chép làm nóng, như khi còn đẩy ra rồi chép lại.
        crate::gpu::copy_wait()?;
        {
            // Decode chỉ đọc RAM khi trượt card: expert vừa lên card xuống cuối LRU RAM, phần
            // còn lại của cửa sổ (theo lần dùng gần nhất) về lại đầu MRU. Đều trúng, không đọc.
            let on_card: std::collections::HashSet<llmk_core::ExpertKey> =
                hot.iter().copied().collect();
            let rest: Vec<llmk_core::ExpertKey> = all
                .iter()
                .copied()
                .filter(|k| !on_card.contains(k) && session.expert_cache().contains(*k))
                .collect();
            let tail = super::super::copy_plan::ram_tail(&rest, session.expert_cache().capacity());
            for chunk in tail.chunks(256) {
                session.with_experts(chunk, |_| Ok(()))?;
            }
        }
        // Vùng tạm của lô có thể đã đẩy vài expert khỏi card chứa đủ model.
        self.fill_card(session)?;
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

    /// L1: residual HC nằm trên card suốt token. HC mix và phép cộng residual chạy trên
    /// card; host chỉ đợi card ở lần đọc mà phần CPU thật sự cần (`ba` của DeltaNet, q/k/v
    /// của attention, logits router + `x` cho expert trượt, PLE, đầu ra). `None` khi HC
    /// lớp đầu không chạy được trên card: chưa đổi trạng thái nào, caller dùng đường host.
    pub(super) fn step_dev(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        token: u32,
        ple: Option<&super::super::ple::PleToken>,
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
        let mut flow = self.flow_begin(&seq.state, 1)?;
        if flow.mode.relay {
            let tick = profile.then(std::time::Instant::now);
            if self.relay_ready(session)
                && let Some(mixed) = self.step_relay(&mut flow, seq, session, ple)?
            {
                seq.state.tokens.push(token);
                if let Some(tick) = tick {
                    eprintln!(
                        "LLMK_PROFILE relay_ms={:.1} {} {}",
                        tick.elapsed().as_secs_f64() * 1000.0,
                        crate::gpu::profile_note(),
                        super::super::ffn::moe_note(),
                    );
                }
                return Ok(Some(mixed));
            }
            flow.mode.relay = false;
            flow.mode.moe = flow.mode.full;
        }
        for (layer, lw) in self.weights.layers.iter().enumerate() {
            if let Some(pw) = &lw.ple {
                let ple = ple
                    .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?
                    .get(session, cfg)?;
                let tick = profile.then(std::time::Instant::now);
                crate::gpu::res_read(&mut seq.state.residual)?;
                super::super::ple::apply(session, cfg, &mut seq.state, pw, ple)?;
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
            match self.block_dev(&flow, session, &mut seq.state, layer, x_dev, &mut inject)? {
                Some((y, true)) => crate::gpu::flow_combine(y, hidden)?,
                Some((y, false)) => {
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
            if self.ffn_flow(&mut flow, session, layer, x_dev)? {
                if let Some(tick) = tick {
                    moe_t += tick.elapsed();
                }
                continue;
            }
            match super::super::ffn::step_dev(
                session,
                cfg,
                layer,
                &weights.layers,
                x_dev,
                &mut inject,
                seq.decode_cache.as_mut(),
                &mut seq.admission,
            )? {
                super::super::ffn::DevFfn::Queued { y, cpu } => {
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(y, None, cpu.as_deref(), &gains, hidden)?;
                }
                super::super::ffn::DevFfn::Host { x } => {
                    let moe = super::super::ffn::step(session, cfg, layer, &lw.ffn, &x)?;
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
        if flow.mode.block {
            crate::gpu::flow_close()?;
        }
        crate::gpu::mix_read(&mut [], Some(&mut mixed))?;
        if flow.mode.block {
            self.flow_finish(&flow, &mut seq.state)?;
        }
        if let Some(tick) = tick {
            hc_t += tick.elapsed();
            let ple_gather = super::super::ple::gather_take();
            eprintln!(
                "LLMK_PROFILE ple_ms={:.1} ple_gather_ms={:.2} ple_rows={} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {} {} g1_mode={}",
                ple_t.as_secs_f64() * 1000.0,
                ple_gather.0,
                ple_gather.1,
                hc_t.as_secs_f64() * 1000.0,
                linear_t.as_secs_f64() * 1000.0,
                attn_t.as_secs_f64() * 1000.0,
                moe_t.as_secs_f64() * 1000.0,
                crate::gpu::profile_note(),
                super::super::ffn::moe_note(),
                super::super::attn::attn_note(),
                session.expert_cache_mut().take_stats().note(),
                u8::from(seq.decode_cache.is_some()),
            );
        }
        Ok(Some(mixed))
    }
}
