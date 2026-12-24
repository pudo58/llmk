//! Sinh câu trả lời cho một yêu cầu và gửi dần cho luồng kết nối.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

use llmk_decoder::{DecodeSession, DecodeTiming, Finish, Watch};
use llmk_tok::{Role, Thinking, TokError, Tokenizer};

use super::history::History;
use super::http::Refusal;
use super::reply::{StopText, Usage};
use super::request::ChatRequest;
use super::tools::{CallReader, Pick, Tools};
use super::{Event, fits};
use crate::text::{self, Answer};

/// Đổi token thành tin cho bên gọi: chữ, phần suy nghĩ, và lời gọi tool.
struct Writer<'a> {
    words: Answer<'a>,
    stops: StopText,
    out: &'a Sender<Event>,
    tools: &'a Tools,
    /// Thẻ mở và đóng lời gọi. `None` khi yêu cầu không có tool.
    tags: Option<[u32; 2]>,
    /// Dừng ngay sau token này: lời gọi bắt buộc sẽ được mở ở đó.
    pause: Option<u32>,
    call: Option<CallReader<'a>>,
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
        let tag = self.tags.filter(|_| !self.words.thinks());
        let more = match self.words.push(id, &mut fresh) {
            Ok(more) => more && self.pause != Some(id),
            Err(err) => {
                self.broken = Some(err);
                return false;
            }
        };
        self.route(&fresh);
        match tag {
            Some([open, _]) if id == open => {
                self.close();
                self.open("");
            }
            Some([_, close]) if id == close && self.call.is_some() => {
                self.close();
                return more && self.tools.many;
            }
            _ => {}
        }
        more && !self.stops.hit
    }

    /// Chữ mới thuộc về lời gọi đang mở, hoặc là câu trả lời.
    fn route(&mut self, fresh: &str) {
        if let Some(call) = &mut self.call {
            let mut pieces = Vec::new();
            call.push(fresh, &mut pieces);
            for piece in pieces {
                let _ = self.out.send(Event::Call(self.calls, piece));
            }
            self.text(String::new());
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
    fn open(&mut self, head: &str) {
        let content = self.stops.finish();
        self.text(content);
        self.call = Some(CallReader::new(self.tools));
        self.route(head);
    }

    fn close(&mut self) {
        let Some(call) = self.call.take() else {
            return;
        };
        let mut pieces = Vec::new();
        match call.finish(&mut pieces) {
            // Không đọc ra tên tool: đưa nguyên văn cho người dùng còn hơn làm mất.
            Some(text) => self.text(text),
            None => {
                for piece in pieces {
                    let _ = self.out.send(Event::Call(self.calls, piece));
                }
                self.calls += 1;
            }
        }
    }

    fn finish(&mut self, finish: Finish) -> Result<(), TokError> {
        let mut fresh = String::new();
        self.words.finish(&mut fresh)?;
        self.route(&fresh);
        if finish == Finish::End {
            self.close();
        }
        let content = self.stops.finish();
        self.text(content);
        Ok(())
    }
}

pub(super) fn generate(
    session: &mut DecodeSession,
    tok: &Tokenizer,
    history: &mut History,
    (ctx, thinking): (u32, Thinking),
    chat: &ChatRequest,
    out: &Sender<Event>,
    gone: &AtomicBool,
) -> Result<Event, Refusal> {
    let thinking = chat.thinking.unwrap_or(thinking);
    let messages: Vec<_> = chat.messages.iter().map(|m| m.view()).collect();
    let bad = |err: TokError| Refusal::new(400, err.to_string());
    let server = |err: String| Refusal::new(500, err);
    let tools = &chat.tools;
    let ids = tok
        .chat_messages(&messages, thinking, &tools.lines)
        .map_err(bad)?;
    let mut ids = history.adopt(tok, ids);
    let prompt = ids.len();
    let mark = tok.answer_start(&ids).map_err(bad)?;
    let mut head = match &tools.pick {
        Pick::Auto => None,
        Pick::Any => Some(tok.open_call(None).map_err(bad)?),
        Pick::Named(name) => Some(tok.open_call(Some(name)).map_err(bad)?),
    };
    let room = |len: usize| -> Result<u32, Refusal> {
        // Token cuối sinh ra không cần chỗ trong ngữ cảnh.
        let room = u32::try_from(fits(len, ctx)? + 1).unwrap_or(u32::MAX);
        Ok(chat.max_new.map_or(room, |n| n.min(room)))
    };
    room(prompt)?;
    let _ = out.send(Event::Started);
    let mut writer = Writer {
        words: text::chat_answer(tok, thinking).map_err(bad)?,
        stops: StopText::new(chat.stop.clone()),
        out,
        tools,
        tags: match tools.lines.is_empty() {
            true => None,
            false => Some(tok.tool_tags().map_err(bad)?),
        },
        pause: None,
        call: None,
        calls: 0,
        broken: None,
    };
    if head.is_some() && thinking != Thinking::Off {
        // Để model nghĩ xong rồi mới mở lời gọi.
        writer.pause = Some(tok.thinking_boundary().map_err(bad)?.end_id);
    }
    // Câu trả lời cũ không tính: chữ lẫn vào một lần rồi thì không được mở khoá cho lần sau.
    let asked = chat.messages.iter().filter(|m| m.role != Role::Assistant);
    let used = asked.fold(0, |all, m| all | llmk_tok::scripts(&m.content));
    let sampling = chat.choice.sampling(session.sampling(), used);
    let mut total: Option<DecodeTiming> = None;
    let timing = loop {
        if writer.pause.is_none()
            && let Some((more, text)) = head.take()
        {
            ids.extend(more);
            writer.open(&text);
        }
        let spent = total.map_or(0, |t| t.gen_tokens);
        let max_new = room(ids.len())?.saturating_sub(spent).max(1);
        let watch = Watch {
            stop: &|| gone.load(Ordering::Relaxed),
            token: &mut |id| writer.token(id),
        };
        let (all, timing) = session
            .run_next(&ids, mark, ctx, max_new, sampling, watch)
            .map_err(|err| server(err.to_string()))?;
        let paused = writer
            .pause
            .take()
            .is_some_and(|id| all.last() == Some(&id));
        ids = all;
        let sum = total.map_or(timing, |old| DecodeTiming {
            gen_tokens: old.gen_tokens + timing.gen_tokens,
            gen_secs: old.gen_secs + timing.gen_secs,
            finish: timing.finish,
            ..old
        });
        total = Some(sum);
        if !paused {
            break sum;
        }
    };
    history.keep(ids, prompt);
    if let Some(err) = writer.broken {
        return Err(server(err.to_string()));
    }
    writer
        .finish(timing.finish)
        .map_err(|err| server(err.to_string()))?;
    // Lời khuyên tăng `--max-new` không dùng ở đây.
    let speed = DecodeTiming {
        finish: Finish::End,
        ..timing
    };
    eprintln!("llmk: {}", crate::auto::speed_line(&speed));
    let finish = if writer.stops.hit {
        Finish::End
    } else {
        timing.finish
    };
    let usage = Usage {
        prompt,
        kept: timing.kept_tokens as usize,
        generated: timing.gen_tokens as usize,
    };
    Ok(Event::Done(finish, writer.calls > 0, usage))
}
