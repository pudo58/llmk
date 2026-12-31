//! Câu trả lời chia lượt của gpt-oss: chữ thuộc phần suy nghĩ, câu trả lời hay lời gọi tool tuỳ kênh và người
//! nhận viết ở đầu lượt.

use llmk_tok::{Turn, TurnMarks};

use super::*;

/// Chữ đang viết thuộc về đâu.
#[derive(Debug, PartialEq, Eq)]
enum At {
    /// Đầu lượt, từ `<|start|>` hay `<|channel|>` tới `<|message|>`.
    Head(String),
    Think,
    Answer,
    Call,
    /// Giữa hai lượt.
    Between,
}

pub(super) struct Turns<'a> {
    tok: &'a Tokenizer,
    options: DecodeOptions,
    stream: StreamDecoder<'a>,
    marks: TurnMarks,
    at: At,
    /// Tên tool vừa được gọi, chờ bên dùng lấy.
    called: Option<String>,
    /// Câu trả lời đã có chữ.
    said: bool,
}

impl<'a> Turns<'a> {
    pub fn new(
        tok: &'a Tokenizer,
        options: DecodeOptions,
        marks: TurnMarks,
        start: TurnStart,
    ) -> Self {
        Self {
            tok,
            options,
            stream: tok.stream(options),
            marks,
            at: match start {
                TurnStart::Think => At::Think,
                TurnStart::Answer => At::Answer,
                TurnStart::Head => At::Head(String::new()),
            },
            called: None,
            said: false,
        }
    }

    pub fn thinks(&self) -> bool {
        self.at == At::Think
    }

    /// Chưa có câu trả lời hay lời gọi nào.
    pub fn silent(&self) -> bool {
        !self.said && !matches!(self.at, At::Answer | At::Call)
    }

    pub fn take_call(&mut self) -> Option<String> {
        self.called.take()
    }

    /// Nhận một token chưa phải token kết thúc. Trả `false` khi lời gọi vừa đóng.
    pub fn push(
        &mut self,
        id: u32,
        think: &mut String,
        out: &mut String,
    ) -> Result<bool, TokError> {
        let marks = self.marks;
        if id == marks.message {
            let mut head = match std::mem::replace(&mut self.at, At::Between) {
                At::Head(head) => head,
                _ => String::new(),
            };
            self.turn_off(&mut head)?;
            self.at = match Turn::of(&head) {
                Turn::Think => At::Think,
                Turn::Answer => {
                    if self.said {
                        out.push_str("\n\n");
                    }
                    At::Answer
                }
                Turn::Call(name) => {
                    self.called = Some(name.into());
                    At::Call
                }
            };
            return Ok(true);
        }
        if id == marks.end || id == marks.start {
            let open = std::mem::replace(&mut self.at, At::Between);
            let call = open == At::Call;
            self.close(open, think, out)?;
            if id == marks.start {
                self.at = At::Head(String::new());
            }
            return Ok(!call);
        }
        if id == marks.channel && !matches!(self.at, At::Head(_)) {
            let open = std::mem::replace(&mut self.at, At::Head(String::new()));
            self.close(open, think, out)?;
            return Ok(true);
        }
        match &mut self.at {
            At::Head(head) if self.tok.is_control(id) => {
                self.stream.finish(head)?;
                self.stream = self.tok.stream(self.options);
                head.push(' ');
            }
            At::Head(head) => self.stream.push(id, head)?,
            At::Think => self.stream.push(id, think)?,
            At::Answer | At::Call => {
                self.stream.push(id, out)?;
                self.said |= !out.is_empty();
            }
            At::Between => {}
        }
        Ok(true)
    }

    fn turn_off(&mut self, to: &mut String) -> Result<(), TokError> {
        self.stream.finish(to)?;
        self.stream = self.tok.stream(self.options);
        Ok(())
    }

    /// Xuất phần chữ còn giữ của lượt `open`.
    fn close(&mut self, open: At, think: &mut String, out: &mut String) -> Result<(), TokError> {
        match open {
            At::Think => self.turn_off(think),
            At::Answer | At::Call => self.turn_off(out),
            At::Head(_) | At::Between => self.turn_off(&mut String::new()),
        }
    }

    pub fn finish(&mut self, think: &mut String, out: &mut String) -> Result<(), TokError> {
        let open = std::mem::replace(&mut self.at, At::Between);
        self.close(open, think, out)
    }
}
