//! `DecodeSession`: một model đã mở phục vụ nhiều yêu cầu.

use super::*;
use llmk_consts::decoder::exp::habit::GUESS_MIN;

/// D7: một model đã mở phục vụ lần lượt nhiều yêu cầu. Mỗi yêu cầu bắt đầu từ chuỗi rỗng:
/// `reset` trả KV, trạng thái DeltaNet và các bộ đếm theo chuỗi, còn trọng số và cache expert
/// được giữ cho yêu cầu sau. Chỉ một chuỗi chạy tại một thời điểm.
pub struct DecodeSession {
    pub(super) dec: GreedyDecoder,
    pub(super) use_gpu: bool,
    pub(super) used: bool,
    /// Chuỗi đang giữ là của một lượt `run_next` chạy xong không lỗi.
    pub(super) whole: bool,
    pub(super) habit: Option<habit::HabitFile>,
    pub(super) books: Option<crate::decoder::Books>,
    /// Câu trả lời dở mà chuỗi của nó đang nằm trong decoder.
    pub(super) active: Option<u64>,
    /// Số `Talk` đã mở.
    pub(super) talks: u64,
}

impl DecodeSession {
    pub fn open(
        model: &Path,
        ram_bytes: u64,
        state_bytes: u64,
        use_gpu: bool,
    ) -> Result<Self, DecodeError> {
        Ok(Self {
            dec: GreedyDecoder::open_mode(model, ram_bytes, state_bytes, use_gpu)?,
            use_gpu,
            used: false,
            whole: false,
            habit: None,
            books: None,
            active: None,
            talks: 0,
        })
    }

    /// Prefill `ids` rồi sinh tối đa `max_new` token, `timing.finish` cho biết vì sao dừng.
    /// Lỗi hay dừng giữa chừng không ảnh hưởng yêu cầu sau, trừ khi `needs_reopen`.
    pub fn run(
        &mut self,
        ids: &[u32],
        ctx: u32,
        max_new: u32,
        watch: Watch<'_>,
    ) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
        if ids.is_empty() {
            return Ok((Vec::new(), DecodeTiming::default()));
        }
        check_ctx(ids, ctx)?;
        self.begin(true)?;
        let turn = Turn {
            forced: None,
            dump: None,
            ids,
            ctx,
            max_new,
            use_gpu: self.use_gpu,
            marks: Marks::default(),
            sampling: None,
        };
        run_on(&mut self.dec, &turn, 0.0, watch)
    }

    /// Như `run`, nhưng nối tiếp cuộc chat trước (`open_talk`) và viết một mạch tới xong. `mark` là số token
    /// của `ids` tới hết câu hỏi.
    pub fn run_next(
        &mut self,
        ids: &[u32],
        mark: usize,
        ctx: u32,
        max_new: u32,
        sampling: Option<Sampling>,
        watch: Watch<'_>,
    ) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
        let marks = Marks {
            question: mark,
            ..Marks::default()
        };
        let mut talk = self.open_talk(ids, marks, ctx, max_new, sampling, watch.stop)?;
        self.write(&mut talk, watch, u32::MAX)?;
        self.close(talk)
    }

    /// Đọc trước `ids`, phần đầu của một prompt sẽ tới sau, để `run_next` chỉ còn đọc phần cuối. `turn`
    /// là số token của `ids` tới trước câu đang gõ: sửa câu đó thì lùi về đây. Dừng giữa chừng vẫn giữ
    /// phần đã đọc. Chế độ tất định không giữ gì giữa hai yêu cầu nên không đọc.
    pub fn read_ahead(
        &mut self,
        ids: &[u32],
        turn: usize,
        ctx: u32,
        stop: &dyn Fn() -> bool,
    ) -> Result<DecodeTiming, DecodeError> {
        let mut timing = DecodeTiming::default();
        if ids.is_empty() || llmk_env::DETERMINISTIC.on() {
            return Ok(timing);
        }
        check_ctx(ids, ctx)?;
        self.follow(ids)?;
        timing.kept_tokens = self.dec.tokens_seen();
        let tick = std::time::Instant::now();
        let ctx = ctx as usize;
        let mut whole = true;
        for part in [&ids[..turn.min(ids.len())], ids] {
            whole = whole && feed(&mut self.dec, part, ctx, false, stop, &mut timing)?;
            let at = self.dec.tokens_seen() as usize;
            if at == turn || at >= self.dec.last_mark() + MARK_GAP {
                self.dec.mark_turn(false)?;
            }
        }
        if !whole {
            timing.finish = Finish::Stopped;
        } else if timing.prefill_tokens > 0 && ids.len() >= turn + GUESS_MIN {
            self.dec.warm_ahead()?;
        }
        timing.prefill_secs = tick.elapsed().as_secs_f64();
        self.whole = true;
        Ok(timing)
    }

    /// Đưa chuỗi về phần đầu của `prompt` còn giữ được, hoặc về rỗng.
    pub(super) fn follow(&mut self, prompt: &[u32]) -> Result<(), DecodeError> {
        if self.active.is_some() {
            talk::set_aside(self)?;
        }
        let whole = std::mem::take(&mut self.whole);
        if whole || !self.dec.shelf.is_empty() {
            self.dec.resume(prompt, whole)?;
        } else {
            self.begin(true)?;
        }
        self.fetch_book(prompt)
    }

    /// Đợi model nạp hết vào RAM rồi ghim. Không gọi thì mỗi yêu cầu tự đợi phần nó cần.
    pub fn finish_load(&mut self) -> Result<(), DecodeError> {
        Ok(self.dec.runtime.finish_load(&self.dec.model)?)
    }

    /// Gọi lúc rảnh giữa hai yêu cầu: model đã nạp xong thì ghim RAM cho các yêu cầu sau, còn đang
    /// nạp thì không làm gì và trả `false`.
    pub fn settle(&mut self) -> Result<bool, DecodeError> {
        if self.dec.runtime.loading() {
            return Ok(false);
        }
        self.finish_load()?;
        Ok(true)
    }

    /// Thông số chọn token ngẫu nhiên mà file model khuyên dùng.
    pub fn sampling(&self) -> Sampling {
        let index = self.dec.session().index();
        let number = |key: &str| index.meta_f64(key).filter(|v| *v >= 0.0);
        Sampling {
            temperature: number("general.sampling.temp").unwrap_or(1.0) as f32,
            top_p: number("general.sampling.top_p").unwrap_or(0.95).min(1.0) as f32,
            top_k: index.meta_u64("general.sampling.top_k").unwrap_or(20) as usize,
            seed: 0,
            lock: 0,
        }
    }

    /// Nhóm chữ viết của từng token, mỗi nhóm một bit. `Sampling::lock` cần bảng này.
    pub fn set_scripts(&mut self, scripts: Vec<u8>) {
        self.dec.model.scripts = scripts;
    }

    /// Từ đây nhường VRAM khi ứng dụng khác thiếu và RAM khi máy sắp hết, rồi lấy lại khi dư. Bên gọi gọi `make_way` lúc rảnh;
    /// trong lượt chạy thì phiên tự làm giữa các token. `false` khi máy không đo được.
    pub fn share_machine(&mut self) -> bool {
        self.dec.runtime.share_machine()
    }

    pub fn shares(&self) -> bool {
        self.dec.runtime.shares()
    }

    /// Đang nhường nhiều VRAM hoặc RAM cho ứng dụng khác.
    pub fn lending(&self) -> bool {
        self.dec.runtime.lending()
    }

    pub fn make_way(&mut self) -> Result<(), DecodeError> {
        Ok(self.dec.make_way()?)
    }

    /// Tên card đang dùng, `None` khi chạy CPU.
    pub fn card_name(&mut self) -> Option<String> {
        self.dec.runtime.card_name()
    }

    /// Runtime GPU đã hỏng: mọi lượt chạy sau đều lỗi, phải mở lại model.
    pub fn needs_reopen(&mut self) -> bool {
        self.dec.runtime.needs_reopen()
    }

    fn begin(&mut self, keep_experts: bool) -> Result<(), DecodeError> {
        self.whole = false;
        self.active = None;
        if self.used {
            self.dec.reset_with_cache(keep_experts)?;
        }
        self.used = true;
        Ok(())
    }

    /// Một mục cổng KL. Ghi đúng một hàng logits trước mỗi ID ép vào tệp mới.
    /// Mặc định phía CLI bỏ cache expert động, giữ nguyên trọng số đã preload.
    pub fn run_gate(
        &mut self,
        ids: &[u32],
        ctx: u32,
        max_new: u32,
        forced: &[u32],
        path: &Path,
        keep_experts: bool,
    ) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
        check_forced(ids.len(), ctx, max_new, forced)?;
        let vocab = self.dec.config().vocab;
        check_vocab(ids, vocab, "prompt")?;
        check_vocab(forced, vocab, llmk_env::tr!("ép", "forced"))?;
        self.begin(keep_experts)?;
        with_new_dump(path, |file| {
            let turn = Turn {
                ids,
                ctx,
                max_new,
                forced: Some(forced),
                dump: Some(file),
                marks: Marks::default(),
                sampling: None,
                use_gpu: self.use_gpu,
            };
            let watch = Watch {
                stop: &|| false,
                token: &mut |_| true,
                mold: None,
            };
            run_on(&mut self.dec, &turn, 0.0, watch)
        })
    }

    /// Bộ nhớ GPU của decoder, `None` khi chạy CPU.
    pub fn gpu_memory(&mut self) -> Option<crate::gpu::GpuMemory> {
        self.dec.gpu_memory()
    }
}
