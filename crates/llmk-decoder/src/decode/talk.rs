//! Nhiều câu trả lời cùng viết: mỗi cái là một `Talk`, chạy xen kẽ từng nhịp trên cùng một decoder.

use super::*;

/// Các vị trí của prompt nên quay về được về sau, 0 là không có.
#[derive(Clone, Copy, Debug, Default)]
pub struct Marks {
    /// Hết phần đầu dùng chung cho nhiều cuộc chat.
    pub prefix: usize,
    /// Hết câu hỏi, trước các token mở câu trả lời.
    pub question: usize,
}

/// Một câu trả lời đang viết. Phải trả lại bằng `DecodeSession::close`.
pub struct Talk {
    id: u64,
    ctx: u32,
    max_new: u32,
    sampling: Option<Sampling>,
    writing: Writing,
}

impl Talk {
    /// Prompt nối phần đã viết.
    pub fn ids(&self) -> &[u32] {
        &self.writing.out
    }

    /// Số đo tới giờ, chưa có thời gian sinh.
    pub fn timing(&self) -> &DecodeTiming {
        &self.writing.timing
    }
}

/// Viết nhiều câu trả lời xen kẽ trên một phiên.
pub trait Talks {
    /// Đọc `ids`, giữ lại phần đầu đã có trong một cuộc chat trước. Các câu trả lời khác đang viết thì đứng
    /// đợi tới khi đọc xong. `sampling` là `None` thì luôn lấy token điểm cao nhất.
    ///
    /// Phần giữ lại có thể do lượt sinh tính ra thay vì prefill, hai đường làm tròn khác nhau, nên kết quả
    /// có thể lệch chút ít so với `run`.
    fn open_talk(
        &mut self,
        ids: &[u32],
        marks: Marks,
        ctx: u32,
        max_new: u32,
        sampling: Option<Sampling>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Talk, DecodeError>;

    /// Viết tiếp khoảng `quota` token. Trả `true` khi câu trả lời đã xong. Lỗi thì chuỗi của `talk` đã mất,
    /// các câu trả lời khác không sao.
    fn write(&mut self, talk: &mut Talk, watch: Watch<'_>, quota: u32)
    -> Result<bool, DecodeError>;

    /// Viết tiếp `talk` sau `ids`, là phần đã viết nối thêm vài token của bên gọi. Trả số đo của phần trước.
    fn carry_on(
        &mut self,
        talk: &mut Talk,
        ids: &[u32],
        marks: Marks,
        max_new: u32,
        sampling: Option<Sampling>,
    ) -> Result<DecodeTiming, DecodeError>;

    /// Kết thúc `talk`, xong hay chưa đều được. Trả prompt nối câu trả lời. Cuộc chat được giữ lại cho câu
    /// hỏi sau.
    fn close(&mut self, talk: Talk) -> Result<(Vec<u32>, DecodeTiming), DecodeError>;

    /// Cất được một câu trả lời dở để viết câu khác.
    fn can_alternate(&self) -> bool;
}

impl Talks for DecodeSession {
    fn open_talk(
        &mut self,
        ids: &[u32],
        marks: Marks,
        ctx: u32,
        max_new: u32,
        sampling: Option<Sampling>,
        stop: &dyn Fn() -> bool,
    ) -> Result<Talk, DecodeError> {
        let Some((_, prompt)) = ids.split_last() else {
            return Err(
                DecoderError::Layout(llmk_env::tr!("prompt rỗng", "empty prompt").into()).into(),
            );
        };
        check_ctx(ids, ctx)?;
        self.follow(prompt)?;
        let marks = Marks {
            prefix: if marks.prefix < PREFIX_MIN {
                0
            } else {
                marks.prefix
            },
            // Token cuối của `ids` được đọc cùng câu trả lời, nên mốc sớm nhất một token trước đó.
            question: marks.question.min(prompt.len()),
        };
        let turn = Turn {
            forced: None,
            dump: None,
            ids,
            ctx,
            max_new,
            use_gpu: self.use_gpu,
            marks,
            sampling,
        };
        let writing = Writing::begin(&mut self.dec, &turn, stop)?;
        self.talks += 1;
        self.active = Some(self.talks);
        Ok(Talk {
            id: self.talks,
            ctx,
            max_new,
            sampling,
            writing,
        })
    }

    fn write(
        &mut self,
        talk: &mut Talk,
        mut watch: Watch<'_>,
        quota: u32,
    ) -> Result<bool, DecodeError> {
        if talk.writing.done {
            return Ok(true);
        }
        bring(self, talk.id)?;
        let turn = Turn {
            forced: None,
            dump: None,
            ids: &[],
            ctx: talk.ctx,
            max_new: talk.max_new,
            use_gpu: self.use_gpu,
            marks: Marks::default(),
            sampling: talk.sampling,
        };
        let done = talk.writing.run(&mut self.dec, &turn, &mut watch, quota);
        if done.is_err() {
            self.active = None;
        }
        done
    }

    fn carry_on(
        &mut self,
        talk: &mut Talk,
        ids: &[u32],
        marks: Marks,
        max_new: u32,
        sampling: Option<Sampling>,
    ) -> Result<DecodeTiming, DecodeError> {
        bring(self, talk.id)?;
        self.active = None;
        self.whole = true;
        let next = self.open_talk(ids, marks, talk.ctx, max_new, sampling, &|| false)?;
        let old = std::mem::replace(talk, next);
        Ok(old.writing.end(&mut self.dec, 0.0)?.1)
    }

    fn close(&mut self, talk: Talk) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
        let tokens = talk.writing.timing.gen_tokens;
        if self.active == Some(talk.id) {
            self.active = None;
            self.whole = true;
            self.note_answer(tokens);
            self.store_book();
        } else if let Some(parked) = self.dec.shelf.pick_up(talk.id) {
            self.dec.shelf.keep(parked);
        }
        talk.writing.end(&mut self.dec, 0.0)
    }

    fn can_alternate(&self) -> bool {
        !llmk_env::DETERMINISTIC.on() && self.dec.model.moe_shape().is_some()
    }
}

/// Đưa chuỗi của câu trả lời `id` vào decoder.
fn bring(session: &mut DecodeSession, id: u64) -> Result<(), DecodeError> {
    if session.active == Some(id) {
        return Ok(());
    }
    set_aside(session)?;
    let lost = || {
        DecodeError::from(DecoderError::Layout(
            llmk_env::tr!(
                "câu trả lời dở đã mất trạng thái",
                "the unfinished answer has lost its state"
            )
            .into(),
        ))
    };
    let parked = session.dec.shelf.pick_up(id).ok_or_else(lost)?;
    if !session.dec.take(parked)? {
        return Err(lost());
    }
    session.active = Some(id);
    Ok(())
}

/// Cất chuỗi trong decoder: câu trả lời dở thì đợi lượt sau, cuộc chat đã xong thì lên kệ.
pub(super) fn set_aside(session: &mut DecodeSession) -> Result<(), DecodeError> {
    let whole = std::mem::take(&mut session.whole);
    let active = session.active.take();
    if active.is_none() && !whole {
        return Ok(());
    }
    let Some(parked) = session.dec.park()? else {
        return Ok(());
    };
    match active {
        Some(id) => session.dec.shelf.hold(id, parked),
        None => session.dec.shelf.keep(parked),
    }
    Ok(())
}
