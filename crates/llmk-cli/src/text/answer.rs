//! Dựng câu trả lời theo từng token. In dần, JSON và serve dùng chung nên luôn cho cùng văn bản.

use std::io::Write as _;

use super::turns::Turns;
use super::*;

pub(crate) struct Answer<'a> {
    tok: &'a Tokenizer,
    options: DecodeOptions,
    stream: StreamDecoder<'a>,
    /// `Some` khi còn trong phần thinking.
    boundary: Option<ThinkingBoundary>,
    /// `Some`: câu trả lời chia lượt, các trường trên không dùng.
    turns: Option<Turns<'a>>,
    /// Phần phân cách sau thẻ đóng còn phải bỏ, có thể nằm trong một hoặc nhiều token.
    separator: &'static str,
    held: String,
    pub thinking: String,
    count: usize,
    ended: bool,
}

impl<'a> Answer<'a> {
    pub(super) fn new(tok: &'a Tokenizer, display: DisplayPolicy, view: View) -> Self {
        let options = DecodeOptions {
            display,
            utf8: Utf8Policy::Replace,
        };
        Self {
            tok,
            options,
            stream: tok.stream(options),
            boundary: match &view {
                View::Split(boundary) => Some(*boundary),
                View::Raw | View::Chat | View::Turns(..) => None,
            },
            turns: match view {
                View::Turns(marks, start) => Some(Turns::new(tok, options, marks, start)),
                _ => None,
            },
            separator: match view {
                View::Chat => llmk_tok::answer_lead(tok),
                View::Raw | View::Split(_) | View::Turns(..) => "",
            },
            held: String::new(),
            thinking: String::new(),
            count: 0,
            ended: false,
        }
    }

    /// Còn trong phần thinking.
    pub fn thinks(&self) -> bool {
        match &self.turns {
            Some(turns) => turns.thinks(),
            None => self.boundary.is_some(),
        }
    }

    /// Tên tool mà lượt vừa mở gọi. Chữ sau đó là tham số của nó.
    pub fn take_call(&mut self) -> Option<String> {
        self.turns.as_mut()?.take_call()
    }

    /// Nối phần chữ mới vào `out`. Trả `false` từ ID kết thúc trở đi, các ID đó bị bỏ qua.
    pub fn push(&mut self, id: u32, out: &mut String) -> Result<bool, TokError> {
        self.ended |= self.tok.is_end(id);
        if self.ended {
            return Ok(false);
        }
        self.count += 1;
        if let Some(turns) = &mut self.turns {
            return turns.push(id, &mut self.thinking, out);
        }
        match self.boundary {
            Some(boundary) if id == boundary.end_id => {
                self.stream.finish(&mut self.thinking)?;
                self.stream = self.tok.stream(self.options);
                self.separator = boundary.separator;
                self.boundary = None;
            }
            Some(_) => self.stream.push(id, &mut self.thinking)?,
            None if self.separator.is_empty() => self.stream.push(id, out)?,
            None => {
                self.stream.push(id, &mut self.held)?;
                if self.held.len() >= self.separator.len()
                    || !self.separator.starts_with(&self.held)
                {
                    self.release(out);
                }
            }
        }
        Ok(true)
    }

    fn release(&mut self, out: &mut String) {
        let held = std::mem::take(&mut self.held);
        out.push_str(held.strip_prefix(self.separator).unwrap_or(&held));
        self.separator = "";
    }

    /// Xuất phần còn giữ. Trả số token đã nhận nếu chưa gặp thẻ đóng thinking.
    pub fn finish(&mut self, out: &mut String) -> Result<Option<usize>, TokError> {
        if let Some(turns) = &mut self.turns {
            let silent = turns.silent();
            turns.finish(&mut self.thinking, out)?;
            return Ok(silent.then_some(self.count));
        }
        if self.boundary.is_some() {
            self.stream.finish(&mut self.thinking)?;
            return Ok(Some(self.count));
        }
        self.stream.finish(&mut self.held)?;
        self.release(out);
        Ok(None)
    }
}

/// In dần câu trả lời của `run` ra stdout.
pub(crate) struct Live<'a> {
    answer: Answer<'a>,
    buf: String,
    failed: Option<Stop>,
    closed: bool,
}

impl<'a> Live<'a> {
    pub fn new(
        tok: &'a Tokenizer,
        display: DisplayPolicy,
        chat: Option<&ChatArgs>,
    ) -> Result<Self, Stop> {
        Ok(Self {
            answer: Answer::new(tok, display, view(tok, chat, false)?),
            buf: String::new(),
            failed: None,
            closed: false,
        })
    }

    /// Trả `false` khi không cần token nào nữa: đã gặp EOS, lỗi giải mã hoặc stdout đã đóng.
    pub fn token(&mut self, id: u32) -> bool {
        if self.closed || self.failed.is_some() {
            return false;
        }
        match self.answer.push(id, &mut self.buf) {
            Ok(more) => {
                self.flush();
                more && !self.closed && self.failed.is_none()
            }
            Err(err) => {
                self.failed = Some(err.into());
                false
            }
        }
    }

    fn flush(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        let mut stdout = io::stdout().lock();
        let sent = stdout
            .write_all(self.buf.as_bytes())
            .and_then(|()| stdout.flush());
        self.buf.clear();
        match sent {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::BrokenPipe => self.closed = true,
            Err(err) => self.failed = Some(Stop::Data(format!("stdout: {err}"))),
        }
    }

    /// Xuất phần còn lại. Lỗi khi model chưa viết xong phần thinking, vì chưa có câu trả lời.
    pub fn finish(mut self, finish: Finish) -> Result<(), Stop> {
        if self.closed {
            return Ok(());
        }
        if self.failed.is_none() {
            let unfinished = self.answer.finish(&mut self.buf)?;
            if unfinished.is_none() && io::stdout().is_terminal() {
                self.buf.push('\n');
            }
            self.flush();
            if let Some(n) = unfinished {
                return Err(Stop::Data(no_answer(n, finish, "--max-new", "--ctx")));
            }
        }
        self.failed.map_or(Ok(()), Err)
    }
}
