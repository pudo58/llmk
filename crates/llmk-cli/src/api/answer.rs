//! Sinh câu trả lời cho một yêu cầu và gửi dần cho luồng kết nối.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

use llmk_decoder::{
    DecodeSession, DecodeTiming, Finish, Marks, Mold, Sampling, Talk, Talks, Watch,
};
use llmk_tok::{CallShape, Role, Thinking, TokError, Tokenizer, TurnFormat};

use super::form::Form;
use super::history::History;
use super::http::Refusal;
use super::json::quote;
use super::reply::{StopText, Usage};
use super::request::ChatRequest;
use super::tools::{CallReader, Pick, Piece, Tools};
use super::{Event, fits};
use crate::text::{self, Answer};

/// Đổi token thành tin cho bên gọi: chữ, phần suy nghĩ, và lời gọi tool.
struct Writer<'a> {
    words: Answer<'a>,
    stops: StopText,
    out: Sender<Event>,
    tools: Arc<Tools>,
    /// Cách model viết lời gọi. `None` khi yêu cầu không có tool.
    shape: Option<CallShape>,
    /// Được gọi nhiều tool trong câu này.
    many: bool,
    /// Câu trả lời đã có chữ, nên `{` không còn là đầu của một lời gọi.
    begun: bool,
    /// Dừng ngay sau token này: lời gọi bắt buộc sẽ được mở ở đó.
    pause: Option<u32>,
    call: Option<CallReader>,
    calls: usize,
    broken: Option<TokError>,
}

impl Writer<'_> {
    fn text(&mut self, content: String) {
        let reasoning = std::mem::take(&mut self.words.thinking);
        if !content.is_empty() || !reasoning.is_empty() {
            let _ = self.out.send(Event::Text { content, reasoning });
        }
    }

    /// Nhận một token. `false`: câu trả lời xong ở đây.
    fn token(&mut self, id: u32) -> bool {
        let mut fresh = String::new();
        // Thẻ nằm trong phần suy nghĩ thì không phải lời gọi.
        let shape = self.shape.filter(|_| !self.words.thinks());
        let called = self.call.as_ref().is_some_and(|call| call.done() > 0);
        let more = match self.words.push(id, &mut fresh) {
            Ok(more) => more && self.pause != Some(id),
            Err(err) => {
                self.broken = Some(err);
                return false;
            }
        };
        if let Some(name) = self.words.take_call() {
            // Cùng cách đọc với lời gọi viết trọn bằng JSON.
            let head = format!("{{\"name\": {}, \"arguments\": ", quote(&name));
            self.close();
            self.open(&head, false);
            return more;
        }
        self.route(&fresh);
        match shape {
            Some(shape) if shape.turns => {
                if !more {
                    self.close();
                }
            }
            Some(shape) if id == shape.open => {
                self.close();
                self.open("", false);
            }
            Some(shape) if shape.close == Some(id) && self.call.is_some() => {
                self.close();
                return more && self.many;
            }
            // Không có thẻ đóng: để model tự kết câu, viết tiếp sau lời gọi duy nhất thì dừng.
            Some(shape) if shape.close.is_none() && called && !self.many => return false,
            _ => {}
        }
        more && !self.stops.hit
    }

    /// Chữ mới thuộc về lời gọi đang mở, hoặc là câu trả lời.
    fn route(&mut self, fresh: &str) {
        if self.shape.is_some_and(|shape| shape.bare) && !self.begun && !fresh.trim().is_empty() {
            self.begun = true;
            if self.call.is_none() && fresh.trim_start().starts_with('{') {
                self.open("", true);
            }
        }
        if let Some(call) = &mut self.call {
            let mut pieces = Vec::new();
            let text = call.push(fresh, &mut pieces);
            self.send(pieces);
            self.text(String::new());
            if let Some(text) = text {
                self.call = None;
                self.route(&text);
            }
        } else {
            // Xuống dòng giữa hai lời gọi không phải câu trả lời.
            let fresh = if self.calls > 0 && fresh.trim().is_empty() {
                ""
            } else {
                fresh
            };
            let content = self.stops.push(fresh);
            self.text(content);
        }
    }

    /// Mở một lời gọi, `head` là phần đã viết sẵn trong prompt.
    /// `bare`: model không viết thẻ mở.
    fn open(&mut self, head: &str, bare: bool) {
        let Some(shape) = self.shape else {
            return;
        };
        let content = self.stops.finish();
        self.text(content);
        self.call = Some(CallReader::new(self.tools.clone(), shape, bare));
        self.route(head);
    }

    /// Phần mở lời gọi đã viết sẵn vào prompt: `ids`, và chữ của nó sau thẻ mở.
    fn follow(&mut self, ids: &[u32], text: &str) {
        if self.shape.is_some_and(|shape| shape.turns) {
            for &id in ids {
                self.token(id);
            }
        } else {
            self.open(text, false);
        }
    }

    fn send(&self, pieces: Vec<(usize, Piece)>) {
        for (at, piece) in pieces {
            let _ = self.out.send(Event::Call(self.calls + at, piece));
        }
    }

    fn close(&mut self) {
        let Some(call) = self.call.take() else {
            return;
        };
        let mut pieces = Vec::new();
        match call.finish(&mut pieces) {
            // Không đọc ra tên tool: đưa nguyên văn cho người dùng còn hơn làm mất.
            Err(text) => self.text(text),
            Ok(calls) => {
                self.send(pieces);
                self.calls += calls;
            }
        }
    }

    fn finish(&mut self, finish: Finish) -> Result<(), TokError> {
        let mut fresh = String::new();
        self.words.finish(&mut fresh)?;
        self.route(&fresh);
        if finish == Finish::End || self.call.as_ref().is_some_and(CallReader::doubtful) {
            self.close();
        }
        let content = self.stops.finish();
        self.text(content);
        Ok(())
    }
}

/// Một câu trả lời đang viết.
pub(super) struct Live<'a> {
    chat: ChatRequest,
    gone: Arc<AtomicBool>,
    writer: Writer<'a>,
    /// Khuôn câu trả lời phải theo.
    form: Option<Form<'a>>,
    /// Phần mở lời gọi tool bắt buộc, còn đợi model nghĩ xong.
    head: Option<(Vec<u32>, String)>,
    talk: Talk,
    ctx: u32,
    prompt: usize,
    sampling: Option<Sampling>,
    /// Số đo của phần suy nghĩ khi `head` được viết sau nó.
    before: Option<DecodeTiming>,
    /// Giới hạn đã chạm ngay lúc dừng để mở lời gọi.
    limit: Option<Finish>,
}

fn server(err: impl ToString) -> Refusal {
    Refusal::new(500, err.to_string())
}

impl<'a> Live<'a> {
    /// Đọc prompt. Câu trả lời khác đang viết thì đứng đợi.
    pub fn open(
        session: &mut DecodeSession,
        tok: &'a Tokenizer,
        history: &History,
        (ctx, thinking): (u32, Thinking),
        chat: ChatRequest,
        out: Sender<Event>,
        gone: Arc<AtomicBool>,
    ) -> Result<Self, Refusal> {
        let thinking = chat.thinking.unwrap_or(thinking);
        let messages: Vec<_> = chat.messages.iter().map(|m| m.view()).collect();
        let bad = |err: TokError| Refusal::new(400, err.to_string());
        let tools = &chat.tools;
        let lines = tools.lines(tok);
        let ids = tok.chat_messages(&messages, thinking, lines).map_err(bad)?;
        let mut ids = history.adopt(tok, ids);
        let prompt = ids.len();
        let marks = Marks {
            prefix: tok.first_question(&ids).map_err(bad)?,
            question: tok.answer_start(&ids).map_err(bad)?,
        };
        let shape = match lines.is_empty() {
            true => None,
            false => Some(tok.call_shape().map_err(bad)?),
        };
        let mut head = match &tools.pick {
            Pick::Auto => None,
            Pick::Any => Some(tok.open_call(None).map_err(bad)?),
            Pick::Named(name) => Some(tok.open_call(Some(name)).map_err(bad)?),
        };
        fits(prompt, ctx)?;
        let _ = out.send(Event::Started);
        let mut writer = Writer {
            words: text::chat_answer(tok, thinking, shape.is_some()).map_err(bad)?,
            stops: StopText::new(chat.stop.clone()),
            out,
            tools: tools.clone(),
            many: tools.many && shape.is_none_or(|shape| shape.many),
            shape,
            begun: false,
            pause: None,
            call: None,
            calls: 0,
            broken: None,
        };
        let boundary = tok.thinking_boundary().map_err(bad)?;
        let thinks = boundary.filter(|_| thinking != Thinking::Off);
        let mut form = Form::new(
            tok,
            chat.format.as_ref(),
            tools,
            shape,
            thinks.map(|b| (b.end_id, b.separator)),
        )?;
        if thinks.is_none() {
            if let Some((more, text)) = head.take() {
                follow(&mut form, &more);
                writer.follow(&more, &text);
                ids.extend(more);
            }
        } else if head.is_some() {
            // Để model nghĩ xong rồi mới mở lời gọi, sau phần ngăn mà template đặt giữa hai bên.
            writer.pause = boundary.map(|b| b.end_id);
            let gap = tok.call_gap().map_err(bad)?;
            head = head.map(|(more, text)| ([gap, more].concat(), text));
        }
        // Câu trả lời cũ không tính: chữ lẫn vào một lần rồi thì không được mở khoá cho lần sau.
        let asked = chat.messages.iter().filter(|m| m.role != Role::Assistant);
        let used = asked.fold(0, |all, m| all | llmk_tok::scripts(&m.content));
        let sampling = chat.choice.sampling(session.sampling(), used);
        let max_new = room(ids.len(), ctx, chat.max_new, 0)?;
        let stop = || gone.load(Ordering::Relaxed);
        let talk = session
            .open_talk(&ids, marks, ctx, max_new, sampling, &stop)
            .map_err(server)?;
        Ok(Self {
            chat,
            gone,
            writer,
            form,
            head,
            talk,
            ctx,
            prompt,
            sampling,
            before: None,
            limit: None,
        })
    }

    /// Nơi gửi tin cuối.
    pub fn out(&self) -> Sender<Event> {
        self.writer.out.clone()
    }

    pub fn gone(&self) -> bool {
        self.gone.load(Ordering::Relaxed)
    }

    /// Viết tiếp khoảng `quota` token. Trả `true` khi xong.
    pub fn beat(&mut self, session: &mut DecodeSession, quota: u32) -> Result<bool, Refusal> {
        let (writer, gone) = (&mut self.writer, &self.gone);
        let watch = Watch {
            stop: &|| gone.load(Ordering::Relaxed),
            token: &mut |id| writer.token(id),
            mold: self.form.as_mut().map(|form| form as &mut dyn Mold),
        };
        let done = session
            .write(&mut self.talk, watch, quota)
            .map_err(server)?;
        if !done || self.writer.pause.is_none() {
            return Ok(done);
        }
        let ids = self.talk.ids();
        if ids.last().copied() != self.writer.pause.take() {
            return Ok(true);
        }
        let Some((more, text)) = self.head.take() else {
            return Ok(true);
        };
        // Nghĩ xong: mở lời gọi rồi viết tiếp ngay sau đó.
        let spent = self.talk.timing().gen_tokens;
        let len = ids.len().saturating_add(more.len());
        let max_new = match room(len, self.ctx, self.chat.max_new, spent) {
            Ok(0) => {
                self.limit = Some(Finish::MaxNew);
                return Ok(true);
            }
            Err(_) => {
                self.limit = Some(Finish::Ctx);
                return Ok(true);
            }
            Ok(n) => n,
        };
        follow(&mut self.form, &more);
        let ids = [ids, &more].concat();
        let marks = Marks::default();
        let next = session
            .carry_on(&mut self.talk, &ids, marks, max_new, self.sampling)
            .map_err(server)?;
        self.before = Some(next);
        self.writer.follow(&more, &text);
        Ok(false)
    }

    /// Bỏ câu trả lời sau một lỗi, không để chuỗi của nó lại trong RAM.
    pub fn drop_talk(self, session: &mut DecodeSession) {
        let _ = session.close(self.talk);
    }

    /// Kết câu trả lời, xong hay bên gọi đã đi.
    pub fn close(
        mut self,
        session: &mut DecodeSession,
        history: &mut History,
    ) -> Result<Event, Refusal> {
        let (all, mut last) = session.close(self.talk).map_err(server)?;
        if let Some(limit) = self.limit {
            last.finish = limit;
        }
        let timing = self.before.map_or(last, |old| DecodeTiming {
            gen_tokens: old.gen_tokens + last.gen_tokens,
            gen_secs: old.gen_secs + last.gen_secs,
            finish: last.finish,
            ..old
        });
        history.keep(all, self.prompt);
        if let Some(err) = self.writer.broken {
            return Err(server(err));
        }
        self.writer.finish(timing.finish).map_err(server)?;
        // Lời khuyên tăng `--max-new` không dùng ở đây.
        let speed = DecodeTiming {
            finish: Finish::End,
            ..timing
        };
        eprintln!("llmk: {}", crate::auto::speed_line(&speed));
        let finish = if self.writer.stops.hit {
            Finish::End
        } else {
            timing.finish
        };
        let usage = Usage {
            prompt: self.prompt,
            kept: timing.kept_tokens as usize,
            generated: timing.gen_tokens as usize,
        };
        Ok(Event::Done(finish, self.writer.calls > 0, usage))
    }
}

/// Báo cho khuôn phần câu trả lời viết sẵn trong prompt.
fn follow(form: &mut Option<Form<'_>>, ids: &[u32]) {
    for &id in ids {
        form.iter_mut().for_each(|form| form.take(id));
    }
}

/// Số token còn được viết khi câu trả lời đã có `spent` token.
fn room(len: usize, ctx: u32, asked: Option<u32>, spent: u32) -> Result<u32, Refusal> {
    // Token cuối sinh ra không cần chỗ trong ngữ cảnh.
    let room = u32::try_from(fits(len, ctx)? + 1).unwrap_or(u32::MAX);
    Ok(asked.map_or(room, |n| n.saturating_sub(spent).min(room)))
}

#[test]
fn thinking_can_spend_the_last_token() {
    assert_eq!(room(20, 30, Some(16), 16), Ok(0));
    assert_eq!(room(20, 30, Some(16), 15), Ok(1));
    assert_eq!(room(29, 30, None, 16), Ok(2));
    assert!(room(30, 30, None, 16).is_err());
}
