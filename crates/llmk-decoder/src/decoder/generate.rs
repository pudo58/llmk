//! Sinh token của `GreedyDecoder`: prefill theo lô, kiểm nhiều token (D5), G4.

use super::*;

impl GreedyDecoder {
    /// Prefill cả lô `token_ids` theo lớp (`ExpModel::prefill_chunk`). `false` khi model hoặc
    /// đường card không hỗ trợ: chưa nạp token nào, caller chạy từng token.
    pub fn prefill_batch(&mut self, token_ids: &[u32]) -> Result<bool, DecoderError> {
        self.prefill_batch_inner(token_ids, false)
    }

    pub(crate) fn prefill_batch_inner(
        &mut self,
        token_ids: &[u32],
        will_warm: bool,
    ) -> Result<bool, DecoderError> {
        if token_ids.len() < 2 || self.model.exp.is_none() {
            return Ok(false);
        }
        if let Some(&bad) = token_ids
            .iter()
            .find(|&&t| t as usize >= self.model.cfg.vocab)
        {
            return Err(DecoderError::Layout(format!(
                "token {bad} vượt vocab {}",
                self.model.cfg.vocab
            )));
        }
        self.run(|model, seq| {
            let embeds =
                gather_bound_many(&mut model.session, model.embed, token_ids, model.cfg.hidden)?;
            let exp = model.exp.as_ref().expect("qwen4exp");
            let done = exp
                .prefill_chunk(
                    seq.exp.as_mut().expect("qwen4exp"),
                    &mut model.session,
                    &embeds,
                    token_ids,
                    will_warm,
                )
                .map_err(|err| DecoderError::Layout(err.to_string()))?;
            if done {
                seq.tokens_seen += token_ids.len() as u32;
            }
            Ok(done)
        })
    }

    /// D5: chạy `token` cùng các token đoán `draft` trong một lượt theo lô rồi kiểm từng vị trí
    /// bằng LM head. Trả các token greedy mới, ít nhất một: `draft[i]` được nhận khi trùng token
    /// greedy thứ `i`. Gặp token đoán sai thì khôi phục chuỗi về trước lượt và nạp lại phần đúng
    /// bằng đường từng token, nên sau lệnh chuỗi đã nạp đúng `token` và mọi token trả về trừ
    /// token cuối. Không kiểm được (CPU, model khác, thiếu VRAM) thì chạy một bước thường.
    pub fn generate_verified(
        &mut self,
        token: u32,
        draft: &[u32],
    ) -> Result<Vec<u32>, DecoderError> {
        if draft.is_empty() || self.model.exp.is_none() || self.runtime.gpu.is_none() {
            return Ok(vec![self.generate_next(token)?]);
        }
        let chunk: Vec<u32> = std::iter::once(token)
            .chain(draft.iter().copied())
            .collect();
        if let Some(&bad) = chunk.iter().find(|&&t| t as usize >= self.model.cfg.vocab) {
            return Err(DecoderError::Layout(format!(
                "token {bad} vượt vocab {}",
                self.model.cfg.vocab
            )));
        }
        let tick = llmk_env::PROFILE.on().then(std::time::Instant::now);
        let mut chunk_time = std::time::Duration::ZERO;
        let mut lm_time = std::time::Duration::ZERO;
        let mut rewind = std::time::Duration::ZERO;
        let mut replay = std::time::Duration::ZERO;
        let checked = self.run(
            |model, seq| -> Result<Option<(Vec<u32>, bool)>, DecoderError> {
                let embeds =
                    gather_bound_many(&mut model.session, model.embed, &chunk, model.cfg.hidden)?;
                let layout = |err: crate::exp::ExpError| DecoderError::Layout(err.to_string());
                let exp = model.exp.as_ref().expect("qwen4exp");
                let state = seq.exp.as_mut().expect("qwen4exp");
                let Some((mark, heads)) = exp
                    .verify_chunk(state, &mut model.session, &embeds, &chunk)
                    .map_err(layout)?
                else {
                    return Ok(None);
                };
                // `heads[i]` chỉ có nghĩa khi mọi token đoán trước nó đều đúng.
                let mut out = Vec::with_capacity(chunk.len());
                let lm = tick.map(|tick| tick.elapsed());
                for (i, id) in model.select_many(&heads)?.into_iter().enumerate() {
                    out.push(id);
                    if draft.get(i).is_some_and(|&guess| guess != id) {
                        break;
                    }
                }
                if let (Some(tick), Some(lm)) = (tick, lm) {
                    chunk_time = lm;
                    lm_time = tick.elapsed() - lm;
                }
                if out.len() == chunk.len() {
                    seq.tokens_seen += chunk.len() as u32;
                    return Ok(Some((out, true)));
                }
                let before = tick.map(|_| std::time::Instant::now());
                exp.rewind(state, mark).map_err(layout)?;
                if let Some(before) = before {
                    rewind = before.elapsed();
                }
                Ok(Some((out, false)))
            },
        )?;
        let Some((out, full)) = checked else {
            return Ok(vec![self.generate_next(token)?]);
        };
        if !full {
            let before = tick.map(|_| std::time::Instant::now());
            // Phần đúng đã kiểm xong: nạp lại một lượt theo lô, không cần LM head.
            let keep = &chunk[..out.len()];
            let replayed = self.run(|model, seq| -> Result<bool, DecoderError> {
                let embeds =
                    gather_bound_many(&mut model.session, model.embed, keep, model.cfg.hidden)?;
                let exp = model.exp.as_ref().expect("qwen4exp");
                let state = seq.exp.as_mut().expect("qwen4exp");
                let ran = exp
                    .replay_chunk(state, &mut model.session, &embeds, keep)
                    .map_err(|err| DecoderError::Layout(err.to_string()))?;
                if ran {
                    seq.tokens_seen += keep.len() as u32;
                }
                Ok(ran)
            })?;
            if !replayed {
                for &id in keep {
                    self.step_token(id, false)?;
                }
            }
            if let Some(before) = before {
                replay = before.elapsed();
            }
        }
        if tick.is_some() {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
            eprintln!(
                "LLMK_PROFILE verify_pass={} accepted={} chunk_ms={:.1} lm_ms={:.1} replay_ms={:.3} rewind_ms={:.3}",
                chunk.len(),
                out.len(),
                ms(chunk_time),
                ms(lm_time),
                ms(replay),
                ms(rewind)
            );
        }
        Ok(out)
    }

    /// Bước 1: làm nóng cache expert trên card sau lô prefill cuối (`ExpModel::prefill_warm`).
    pub fn prefill_warm(&mut self) -> Result<(), DecoderError> {
        self.run(|model, seq| {
            if let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) {
                exp.prefill_warm(state, &mut model.session)
                    .map_err(|err| DecoderError::Layout(err.to_string()))?;
            }
            Ok(())
        })
    }

    pub fn prefill(&mut self, token_id: u32) -> Result<(), DecoderError> {
        self.step_token(token_id, false).map(|_| ())
    }

    pub fn generate_next(&mut self, token_id: u32) -> Result<u32, DecoderError> {
        Ok(self.step_token(token_id, true)?.expect("generate"))
    }

    #[cfg(any(windows, target_os = "linux"))]
    pub(crate) fn generate_g4(
        &mut self,
        token: u32,
        prepared: &mut Option<Prepared>,
        draft: Option<u32>,
    ) -> Result<u32, DecoderError> {
        self.run(|model, seq| {
            let hidden = model.forward_prepared(seq, token, prepared.take())?;
            let x = model.normalize_output(&hidden)?;
            let cfg = &model.cfg;
            let mut candidate = None;
            let best = crate::gpu::try_greedy(
                &mut model.session,
                model.output,
                model.output_rows,
                &x,
                |session| {
                    let (Some(id), Some(exp)) = (draft, model.exp.as_ref()) else {
                        return;
                    };
                    let mut embed = vec![0.; cfg.hidden];
                    if gather_bound(session, model.embed, id, cfg.hidden, &mut embed).is_ok()
                        && let Ok(ple) =
                            exp.gather_ple(seq.exp.as_ref().expect("qwen4exp"), session, id)
                    {
                        candidate = Some(Prepared { embed, ple });
                    }
                },
            )?;
            let Some(best) = best else {
                return model.select(&hidden, None);
            };
            if Some(best) == draft {
                *prepared = candidate;
            }
            Ok(best)
        })
    }
}
