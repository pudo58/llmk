//! `DecodeSession`: một model đã mở phục vụ nhiều yêu cầu.

use super::*;

/// D7: một model đã mở phục vụ lần lượt nhiều yêu cầu. Mỗi yêu cầu bắt đầu từ chuỗi rỗng:
/// `reset` trả KV, trạng thái DeltaNet và các bộ đếm theo chuỗi, còn trọng số và cache expert
/// được giữ cho yêu cầu sau. Chỉ một chuỗi chạy tại một thời điểm.
pub struct DecodeSession {
    pub(super) dec: GreedyDecoder,
    use_gpu: bool,
    pub(super) used: bool,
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
        };
        run_on(&mut self.dec, &turn, 0.0, watch)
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

    /// Runtime GPU đã hỏng: mọi lượt chạy sau đều lỗi, phải mở lại model.
    pub fn needs_reopen(&mut self) -> bool {
        self.dec.runtime.needs_reopen()
    }

    fn begin(&mut self, keep_experts: bool) -> Result<(), DecodeError> {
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
        check_vocab(forced, vocab, "ép")?;
        self.begin(keep_experts)?;
        with_new_dump(path, |file| {
            let turn = Turn {
                ids,
                ctx,
                max_new,
                forced: Some(forced),
                dump: Some(file),
                use_gpu: self.use_gpu,
            };
            let watch = Watch {
                stop: &|| false,
                token: &mut |_| true,
            };
            run_on(&mut self.dec, &turn, 0.0, watch)
        })
    }

    /// Bộ nhớ GPU của decoder, `None` khi chạy CPU.
    pub fn gpu_memory(&mut self) -> Option<crate::gpu::GpuMemory> {
        self.dec.gpu_memory()
    }
}
