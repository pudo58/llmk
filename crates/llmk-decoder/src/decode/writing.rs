//! Một câu trả lời: đọc prompt, rồi sinh token theo từng nhịp.

use super::*;

/// Trạng thái ở host của lượt sinh. Chuỗi (K/V, DeltaNet) nằm trong decoder, nên giữa hai nhịp bên gọi
/// được phép cất chuỗi đi và chạy chuỗi khác.
pub(super) struct Writing {
    pub(super) out: Vec<u32>,
    pub(super) timing: DecodeTiming,
    cur: u32,
    spec: Speculation,
    routes: Option<crate::exp::RouteTrace>,
    /// Thời gian sinh đã dùng ở các nhịp trước.
    spent: std::time::Duration,
    steps: Vec<f64>,
    g4: u8,
    /// Đã dừng, `timing.finish` cho biết vì sao.
    pub(super) done: bool,
    /// Bị dừng khi còn đang đọc prompt.
    unread: bool,
}

impl Writing {
    /// Đọc phần `request.ids` mà chuỗi chưa có.
    pub(super) fn begin(
        dec: &mut GreedyDecoder,
        request: &Turn<'_>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Self, DecodeError> {
        let ctx = usize::try_from(request.ctx).unwrap_or(usize::MAX);
        let mut timing = DecodeTiming {
            loading: dec.runtime.loading(),
            kept_tokens: dec.tokens_seen(),
            ..DecodeTiming::default()
        };
        let out = request.ids.to_vec();
        if llmk_env::PROFILE.on() {
            dec.begin_prefill_profile();
        }
        let tick = std::time::Instant::now();
        let mut fed = true;
        if out.len() > 1 {
            let prompt = &out[..out.len() - 1];
            let start = timing.kept_tokens as usize;
            for (at, asked) in [
                (request.marks.prefix, false),
                (request.marks.question, true),
            ] {
                if fed && at > start && at <= prompt.len() {
                    fed = feed(dec, &prompt[..at], ctx, false, stop, &mut timing)?;
                    if fed {
                        dec.mark_turn(asked)?;
                    }
                }
            }
            // Sau mốc cuối câu hỏi chỉ còn vài token mở lượt trả lời.
            let opener = request.marks.question > start && request.marks.question <= prompt.len();
            fed = fed && feed(dec, prompt, ctx, opener, stop, &mut timing)?;
            if fed {
                dec.gpu_memory_report("prefill_done");
            }
        }
        if fed {
            crate::exp::habit::ask();
            // D4: bộ đếm MoE theo lớp chỉ tính phần decode.
            let _ = crate::exp::moe_layers_take(dec.config().block_count as usize);
        } else {
            timing.finish = Finish::Stopped;
        }
        timing.prefill_secs = tick.elapsed().as_secs_f64();
        let auto = if fed && dec.runtime.prefers_drafts(&dec.model) {
            VERIFY_AUTO
        } else {
            0
        };
        let spec = Speculation::for_turn(request, auto);
        let routes = if fed {
            crate::exp::RouteTrace::open(request.use_gpu)?
        } else {
            None
        };
        #[cfg(any(windows, target_os = "linux"))]
        let g4 = if request.forced.is_none()
            && request.sampling.is_none()
            && request.use_gpu
            && !llmk_env::LOGITS_DUMP.is_set()
            && !llmk_env::PROFILE.on()
        {
            u8::from(llmk_env::GPU_G4.parse::<u64>().unwrap_or(1) != 0)
        } else {
            0
        };
        #[cfg(not(any(windows, target_os = "linux")))]
        let g4 = 0;
        Ok(Self {
            cur: *out.last().expect("ids không rỗng"),
            out,
            timing,
            spec,
            routes,
            spent: std::time::Duration::ZERO,
            steps: Vec::new(),
            g4,
            done: !fed,
            unread: !fed,
        })
    }

    /// Sinh tiếp, nhiều nhất khoảng `quota` token (một lượt kiểm D5 có thể vượt vài token). Trả `true`
    /// khi câu trả lời đã xong.
    pub(super) fn run(
        &mut self,
        dec: &mut GreedyDecoder,
        request: &Turn<'_>,
        watch: &mut Watch<'_>,
        quota: u32,
    ) -> Result<bool, DecodeError> {
        if self.done {
            return Ok(true);
        }
        let tick = std::time::Instant::now();
        let until = self.timing.gen_tokens.saturating_add(quota);
        let mut run = || -> Result<bool, DecodeError> {
            while self.timing.gen_tokens < until {
                if self.step(dec, request, watch, &tick)? {
                    return Ok(true);
                }
            }
            Ok(self.timing.gen_tokens >= request.max_new)
        };
        self.done = run()?;
        self.spent += tick.elapsed();
        Ok(self.done)
    }

    /// Một bước thường, hoặc một lượt kiểm nhiều token. Trả `true` khi câu trả lời xong ở đây.
    fn step(
        &mut self,
        dec: &mut GreedyDecoder,
        request: &Turn<'_>,
        watch: &mut Watch<'_>,
        tick: &std::time::Instant,
    ) -> Result<bool, DecodeError> {
        let ctx = usize::try_from(request.ctx).unwrap_or(usize::MAX);
        if self.timing.gen_tokens >= request.max_new {
            return Ok(true);
        }
        let seen = dec.tokens_seen() as usize;
        if seen >= ctx {
            self.timing.finish = Finish::Ctx;
            return Ok(true);
        }
        if (watch.stop)() {
            self.timing.finish = Finish::Stopped;
            return Ok(true);
        }
        dec.make_way()?;
        let trace = llmk_env::TIMING.on();
        // D5: một lượt nạp `1 + draft` token và sinh từng ấy token, nên phải vừa cả phần
        // context còn lại lẫn số token còn được sinh.
        let room = (ctx - seen).min((request.max_new - self.timing.gen_tokens) as usize);
        let bound = watch.mold.as_ref().is_some_and(|mold| mold.binds());
        let must = match &watch.mold {
            Some(mold) if bound && room > 1 => mold.must(MUST_MAX.min(room - 1)),
            _ => Vec::new(),
        };
        let draft = if must.is_empty() {
            self.spec.draft(&self.out, room - 1)
        } else {
            Vec::new()
        };
        let dice = request.sampling.map(|how| Dice {
            how,
            at: self.out.len(),
        });
        if !draft.is_empty() || !must.is_empty() {
            let ids = match &mut watch.mold {
                Some(mold) if !must.is_empty() => {
                    dec.write_sure(self.cur, &must, dice, &mut **mold)?
                }
                mold => dec.verify_draft(self.cur, &draft, dice, again(mold))?,
            };
            if let Some(log) = &mut self.routes {
                log.commit(self.timing.gen_tokens, ids.len())?;
            }
            if must.is_empty() {
                self.spec.note(draft.len(), ids.len() - 1);
            }
            let spare = ids.len() < room;
            for id in ids {
                self.out.push(id);
                self.cur = id;
                self.timing.gen_tokens += 1;
                if trace {
                    self.steps.push((self.spent + tick.elapsed()).as_secs_f64());
                }
                if !(watch.token)(id) {
                    self.timing.finish = Finish::End;
                    return Ok(true);
                }
            }
            return Ok(self.settle(watch, spare));
        }
        #[cfg(any(windows, target_os = "linux"))]
        let fast = if self.g4 > 0 && !bound {
            Some(dec.generate_g4(self.cur)?)
        } else {
            None
        };
        #[cfg(not(any(windows, target_os = "linux")))]
        let fast: Option<u32> = None;
        let told = fast.is_none() && (dice.is_some() || bound);
        let next = match fast {
            Some(id) => id,
            None if dice.is_some() || bound => {
                dec.draw_next(self.cur, dice, again(&mut watch.mold))?
            }
            None => dec
                .step_with_dump(self.cur, true, request.dump)?
                .expect("generate phải trả token"),
        };
        let next = select_next(request.forced, self.timing.gen_tokens, next);
        if let Some(mold) = &mut watch.mold
            && !told
        {
            mold.take(next);
        }
        if let Some(log) = &mut self.routes {
            log.commit(self.timing.gen_tokens, 1)?;
        }
        self.spec.observe(&self.out, next);
        self.out.push(next);
        self.cur = next;
        self.timing.gen_tokens += 1;
        if trace {
            self.steps.push((self.spent + tick.elapsed()).as_secs_f64());
        }
        if !(watch.token)(next) {
            self.timing.finish = Finish::End;
            return Ok(true);
        }
        Ok(self.settle(watch, room > 1))
    }

    /// Khuôn báo câu trả lời đã trọn thì tự viết token kết thúc. Token cuối của `out` không bao giờ cần nạp,
    /// nên chuỗi trong decoder vẫn khớp.
    fn settle(&mut self, watch: &mut Watch<'_>, spare: bool) -> bool {
        let Some(end) = watch.mold.as_ref().and_then(|mold| mold.end()) else {
            return false;
        };
        if spare {
            self.out.push(end);
            self.cur = end;
            self.timing.gen_tokens += 1;
            (watch.token)(end);
        }
        self.timing.finish = Finish::End;
        true
    }

    /// In số đo khi được bật, rồi trả prompt nối câu trả lời.
    pub(super) fn end(
        mut self,
        dec: &mut GreedyDecoder,
        load_secs: f64,
    ) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
        if self.unread {
            return Ok((self.out, self.timing));
        }
        self.timing.gen_secs = self.spent.as_secs_f64();
        if let Some(log) = self.routes.take() {
            log.finish()?;
        }
        dec.gpu_memory_report("decode_done");
        self.report(dec.config().block_count as usize, load_secs);
        Ok((self.out, self.timing))
    }

    fn report(&self, layers: usize, load_secs: f64) {
        let (timing, steps, spec) = (&self.timing, &self.steps, &self.spec);
        if llmk_env::PROFILE.on() && timing.gen_tokens > 0 {
            // D4: trung bình mỗi token của từng lớp. `cpu` là expert trượt thật (tính trên CPU),
            // `copy` là expert chép lên card để dùng về sau; hai số độc lập.
            let per = f64::from(timing.gen_tokens);
            for (layer, row) in crate::exp::moe_layers_take(layers).iter().enumerate() {
                if row.iter().all(|&v| v == 0) {
                    continue;
                }
                eprintln!(
                    "LLMK_PROFILE moe_layer={layer} gpu_hit={:.2} cpu={:.2} copy={:.2} cpu_ms={:.3} copy_ms={:.3}",
                    row[0] as f64 / per,
                    row[1] as f64 / per,
                    row[2] as f64 / per,
                    row[3] as f64 / per / 1000.0,
                    row[4] as f64 / per / 1000.0
                );
            }
        }
        if let Some(&first) = steps.first() {
            // TTFT includes model open and prefill. Percentiles exclude the first token.
            eprintln!(
                "LLMK_TIMING load_ms={:.3} prefill_ms={:.3} first_ms={:.3} ttft_ms={:.3}",
                load_secs * 1000.,
                timing.prefill_secs * 1000.,
                first * 1000.,
                (load_secs + timing.prefill_secs + first) * 1000.
            );
            if steps.len() > 1 {
                let mut ms: Vec<_> = steps.windows(2).map(|p| (p[1] - p[0]) * 1000.).collect();
                ms.sort_unstable_by(f64::total_cmp);
                let percentile = |p: usize| ms[(p * ms.len()).div_ceil(100) - 1];
                eprintln!(
                    "LLMK_TIMING rest={} p50_ms={:.3} p95_ms={:.3}",
                    ms.len(),
                    percentile(50),
                    percentile(95)
                );
            }
        }
        if spec.width > 0 && (llmk_env::TIMING.on() || llmk_env::VERIFY.is_set()) {
            eprintln!(
                "LLMK_VERIFY={} passes={} drafted={} accepted={} partial_passes={}",
                spec.width, spec.passes, spec.drafted, spec.accepted, spec.rejected
            );
        }
    }
}
