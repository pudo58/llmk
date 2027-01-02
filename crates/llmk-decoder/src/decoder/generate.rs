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
            return Err(DecoderError::Layout(llmk_env::text!(
                "token {bad} vượt vocab {}",
                "token {bad} exceeds vocab {}",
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
    /// greedy thứ `i`. Chuỗi giữ `token` và mọi token trả về trừ token cuối. Khi thiếu
    /// mốc giữa lô thì nạp lại tiền tố. Không kiểm được thì chạy một bước thường.
    pub fn generate_verified(
        &mut self,
        token: u32,
        draft: &[u32],
    ) -> Result<Vec<u32>, DecoderError> {
        self.verify_draft(token, draft, None, None)
    }

    /// Bước 1: làm nóng cache expert trên card sau lô prefill cuối (`ExpModel::prefill_warm`).
    pub fn prefill_warm(&mut self) -> Result<(), DecoderError> {
        self.run(|model, seq| {
            if let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) {
                exp.prefill_warm(state, &mut model.session, false)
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
    pub(crate) fn generate_g4(&mut self, token: u32) -> Result<u32, DecoderError> {
        self.run_token(|model, seq| {
            // Model còn norm riêng trước LM head thì đầu ra lớp cuối chưa phải đầu vào của nó.
            let head = (model.session.resident(model.output), model.output_rows);
            crate::gpu::lm_plan(model.norm_weight.is_none().then_some(head), 0);
            let hidden = model.forward_token(seq, token)?;
            let x = model.normalize_output(&hidden)?;
            let best = crate::gpu::try_greedy(&model.session, model.output, model.output_rows, &x)?;
            match best {
                Some(best) => Ok(best),
                None => model.select(&hidden, None),
            }
        })
    }
}

/// Sinh token theo `Dice`, hoặc lấy token điểm cao nhất khi không có.
pub(crate) trait Draw {
    /// Xem `GreedyDecoder::generate_verified`. Có `dice` thì `draft[i]` được nhận khi trùng token vừa
    /// bốc ở vị trí đó, nên phân bố của chuỗi ra không đổi so với sinh từng token.
    fn verify_draft(
        &mut self,
        token: u32,
        draft: &[u32],
        dice: Option<Dice>,
        mold: Option<&mut dyn Mold>,
    ) -> Result<Vec<u32>, DecoderError>;

    /// `mold` được báo token vừa chọn, như trong `verify_draft`.
    fn draw_next(
        &mut self,
        token: u32,
        dice: Option<Dice>,
        mold: Option<&mut dyn Mold>,
    ) -> Result<u32, DecoderError>;

    fn draw(&mut self, token: u32, dice: Dice) -> Result<u32, DecoderError>;

    /// Chọn trong các token `mold` cho phép.
    fn draw_in(
        &mut self,
        token: u32,
        dice: Option<Dice>,
        mold: &dyn Mold,
    ) -> Result<u32, DecoderError>;
}

impl Draw for GreedyDecoder {
    fn verify_draft(
        &mut self,
        token: u32,
        draft: &[u32],
        dice: Option<Dice>,
        mut mold: Option<&mut dyn Mold>,
    ) -> Result<Vec<u32>, DecoderError> {
        if draft.is_empty() || self.model.exp.is_none() || self.runtime.gpu.is_none() {
            return Ok(vec![self.draw_next(token, dice, mold)?]);
        }
        let chunk: Vec<u32> = std::iter::once(token)
            .chain(draft.iter().copied())
            .collect();
        if let Some(&bad) = chunk.iter().find(|&&t| t as usize >= self.model.cfg.vocab) {
            return Err(DecoderError::Layout(llmk_env::text!(
                "token {bad} vượt vocab {}",
                "token {bad} exceeds vocab {}",
                self.model.cfg.vocab
            )));
        }
        let tick = llmk_env::PROFILE.on().then(std::time::Instant::now);
        let mut chunk_time = std::time::Duration::ZERO;
        let mut lm_time = std::time::Duration::ZERO;
        let mut rewind = std::time::Duration::ZERO;
        let mut replay = std::time::Duration::ZERO;
        let checked = self.run_token(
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
                // Chọn ngẫu nhiên thì tính từng vị trí, khỏi chạy LM head cho phần sau chỗ sai.
                let mut greedy = match dice {
                    Some(_) => Vec::new(),
                    None => model.select_many(&heads)?,
                }
                .into_iter();
                for (i, head) in heads.iter().enumerate() {
                    let best = greedy.next();
                    let id = match (&mut mold, dice) {
                        (Some(mold), _) if mold.binds() => {
                            model.choose_in(head, dice, i, best, &**mold)?
                        }
                        (_, Some(dice)) => model.sample(head, dice, i)?,
                        (_, None) => best.expect("mỗi vị trí một token"),
                    };
                    if let Some(mold) = &mut mold {
                        mold.take(id);
                    }
                    out.push(id);
                    if draft.get(i).is_some_and(|&guess| guess != id)
                        || mold.as_ref().is_some_and(|mold| mold.end().is_some())
                    {
                        break;
                    }
                }
                if let (Some(tick), Some(lm)) = (tick, lm) {
                    chunk_time = lm;
                    lm_time = tick.elapsed() - lm;
                }
                let before = tick
                    .filter(|_| out.len() < chunk.len())
                    .map(|_| std::time::Instant::now());
                let ready = exp
                    .finish_verify(state, &model.session, mark, out.len())
                    .map_err(layout)?;
                if ready {
                    seq.tokens_seen += out.len() as u32;
                }
                if let Some(before) = before {
                    rewind = before.elapsed();
                }
                Ok(Some((out, ready)))
            },
        )?;
        let Some((out, ready)) = checked else {
            return Ok(vec![self.draw_next(token, dice, mold)?]);
        };
        if !ready {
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

    fn draw_next(
        &mut self,
        token: u32,
        dice: Option<Dice>,
        mold: Option<&mut dyn Mold>,
    ) -> Result<u32, DecoderError> {
        let bound = mold.as_ref().is_some_and(|mold| mold.binds());
        let id = match (&mold, dice) {
            (Some(mold), _) if bound => self.draw_in(token, dice, &**mold)?,
            (_, Some(dice)) => self.draw(token, dice)?,
            (_, None) => self.generate_next(token)?,
        };
        if let Some(mold) = mold {
            mold.take(id);
        }
        Ok(id)
    }

    fn draw(&mut self, token: u32, dice: Dice) -> Result<u32, DecoderError> {
        self.run_token(|model, seq| {
            #[cfg(any(windows, target_os = "linux"))]
            {
                // Như `generate_g4`. Không lọc trên card được thì cũng đừng chọn sớm.
                let top = dice.how.card_top().filter(|_| model.norm_weight.is_none());
                let head = (model.session.resident(model.output), model.output_rows);
                crate::gpu::lm_plan(top.map(|_| head), top.unwrap_or(0));
            }
            let hidden = model.forward_token(seq, token)?;
            model.sample(&hidden, dice, 0)
        })
    }

    fn draw_in(
        &mut self,
        token: u32,
        dice: Option<Dice>,
        mold: &dyn Mold,
    ) -> Result<u32, DecoderError> {
        self.run_token(|model, seq| {
            #[cfg(any(windows, target_os = "linux"))]
            {
                let head = (model.session.resident(model.output), model.output_rows);
                let head = model.norm_weight.is_none().then_some(head);
                crate::gpu::lm_plan(head, mold::mold_top(dice));
            }
            let hidden = model.forward_token(seq, token)?;
            model.choose_in(&hidden, dice, 0, None, mold)
        })
    }
}
