//! Mẫu chat Harmony của gpt-oss. Mỗi lượt là `<|start|>vai<|channel|>kênh<|message|>nội dung<|end|>`; phần suy
//! nghĩ nằm ở kênh `analysis`, câu trả lời ở kênh `final`.
//!
//! Lời gọi tool là một lượt có người nhận, kết thúc bằng `<|call|>`. Template viết
//! `<|start|>assistant to=functions.tên<|channel|>commentary json<|message|>{...}<|call|>`, còn model hay viết
//! `<|start|>assistant<|channel|>commentary to=functions.tên <|constrain|>json<|message|>{...}<|call|>`.

use super::*;

/// Hôm nay, dạng `2026-12-31`: ngày trong lượt system của gpt-oss.
pub fn iso_today() -> String {
    let (year, month, day) = llama::date();
    format!("{year}-{month:02}-{day:02}")
}

struct Turns<'a> {
    tok: &'a Tokenizer,
    ids: Vec<u32>,
}

impl Turns<'_> {
    fn tag(&mut self, name: &'static str) -> Result<(), TokError> {
        self.ids.push(special_id(self.tok, name)?);
        Ok(())
    }

    fn text(&mut self, text: &str) -> Result<(), TokError> {
        let literal = EncodeOptions {
            special: SpecialPolicy::Literal,
            max_ids: None,
        };
        self.ids.extend(self.tok.encode(text, literal)?);
        Ok(())
    }

    /// Phần đầu của một lượt, tới hết `<|message|>`.
    fn open(&mut self, role: &str, channel: Option<&str>) -> Result<(), TokError> {
        self.tag(START)?;
        self.text(role)?;
        self.channel(channel)
    }

    fn channel(&mut self, channel: Option<&str>) -> Result<(), TokError> {
        if let Some(channel) = channel {
            self.tag(CHANNEL)?;
            self.text(channel)?;
        }
        self.tag(MESSAGE)
    }

    fn turn(&mut self, role: &str, channel: Option<&str>, text: &str) -> Result<(), TokError> {
        self.open(role, channel)?;
        self.text(text)?;
        self.tag(END)
    }
}

/// Các token chia lượt, để bên đọc câu trả lời biết chữ nào thuộc kênh nào.
#[derive(Clone, Copy, Debug)]
pub struct TurnMarks {
    pub start: u32,
    pub channel: u32,
    pub message: u32,
    pub end: u32,
    pub call: u32,
}

/// Một lượt của model nói với ai.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn<'a> {
    Think,
    Answer,
    /// Gọi tool này.
    Call(&'a str),
}

impl<'a> Turn<'a> {
    /// `head`: chữ giữa `<|start|>` và `<|message|>`, mỗi token điều khiển thay bằng một dấu cách.
    pub fn of(head: &'a str) -> Self {
        let mut words = head.split_whitespace();
        if let Some(to) = words.clone().find_map(|word| word.strip_prefix(TO)) {
            return Self::Call(to.strip_prefix(FUNCTIONS).unwrap_or(to));
        }
        if words.any(|word| word == ANALYSIS) {
            Self::Think
        } else {
            Self::Answer
        }
    }
}

/// Những gì bên đọc và ép câu trả lời cần biết về cách model chia lượt.
pub trait TurnFormat {
    /// `None`: câu trả lời không chia lượt.
    fn turn_marks(&self) -> Result<Option<TurnMarks>, TokError>;

    /// Token điều khiển, không phải chữ.
    fn is_control(&self, id: u32) -> bool;

    /// Template viết khai báo tool bằng TypeScript thay vì JSON.
    fn typed_tools(&self) -> bool;

    /// Phần đứng giữa phần suy nghĩ và lời gọi mở sẵn bằng `Tokenizer::open_call`.
    fn call_gap(&self) -> Result<Vec<u32>, TokError>;
}

impl TurnFormat for Tokenizer {
    fn turn_marks(&self) -> Result<Option<TurnMarks>, TokError> {
        if self.chat_kind != Some(ChatKind::Oss) {
            return Ok(None);
        }
        Ok(Some(TurnMarks {
            start: special_id(self, START)?,
            channel: special_id(self, CHANNEL)?,
            message: special_id(self, MESSAGE)?,
            end: special_id(self, END)?,
            call: special_id(self, CALL)?,
        }))
    }

    fn is_control(&self, id: u32) -> bool {
        self.token_type(id)
            .is_ok_and(|kind| !matches!(kind, NORMAL | BYTE))
    }

    fn typed_tools(&self) -> bool {
        self.chat_kind == Some(ChatKind::Oss)
    }

    fn call_gap(&self) -> Result<Vec<u32>, TokError> {
        if self.call_shape()?.turns {
            return turn_head(self);
        }
        let gap = self.thinking_boundary()?.map_or("", |b| b.separator);
        self.encode(gap, EncodeOptions::default())
    }
}

/// Phần của lượt assistant buộc model gọi tool, sau `<|start|>assistant`. Không có `name` thì dừng ngay trước
/// dấu `=`, vì nó dính với tên thành một token.
pub(super) fn call_head(tok: &Tokenizer, name: Option<&str>) -> Result<Vec<u32>, TokError> {
    let mut out = Turns {
        tok,
        ids: Vec::new(),
    };
    out.tag(CHANNEL)?;
    match name {
        Some(name) => {
            out.text(&format!("{COMMENTARY} {TO}{FUNCTIONS}{name} "))?;
            out.tag(CONSTRAIN)?;
            out.text("json")?;
            out.tag(MESSAGE)?;
        }
        None => out.text(&format!("{COMMENTARY} {}", TO.trim_end_matches('=')))?,
    }
    Ok(out.ids)
}

/// `<|start|>assistant`: phần đứng trước `call_head` khi model vừa nghĩ xong.
fn turn_head(tok: &Tokenizer) -> Result<Vec<u32>, TokError> {
    let mut out = Turns {
        tok,
        ids: Vec::new(),
    };
    out.tag(START)?;
    out.text(ASSISTANT)?;
    Ok(out.ids)
}

pub(super) fn build(
    tok: &Tokenizer,
    messages: &[ChatMessage<'_>],
    thinking: Thinking,
    tools: &[String],
) -> Result<Vec<u32>, TokError> {
    let effort = match thinking {
        Thinking::Off | Thinking::On(Effort::Low) => "low",
        Thinking::On(Effort::High) => "medium",
        Thinking::On(Effort::XHigh) => "high",
    };
    let mut out = Turns {
        tok,
        ids: Vec::new(),
    };
    let head = format!(
        "{OSS_HEAD}{}\n\nReasoning: {effort}\n\n{OSS_CHANNELS}{}",
        iso_today(),
        if tools.is_empty() { "" } else { OSS_TOOLS }
    );
    out.turn(SYSTEM, None, &head)?;
    let (rules, rest) = match messages {
        [first, more @ ..] if first.role == Role::System => (first.content, more),
        _ => ("", messages),
    };
    let mut developer = String::new();
    if !rules.is_empty() {
        developer = format!("{OSS_RULES}{rules}\n\n");
    }
    if !tools.is_empty() {
        developer.push_str(OSS_SPACE);
        developer.extend(tools.iter().map(String::as_str));
        developer.push_str(OSS_SPACE_END);
    }
    if !developer.is_empty() {
        out.turn(DEVELOPER, None, &developer)?;
    }
    let mut asked: &[ToolCall] = &[];
    for (at, message) in rest.iter().enumerate() {
        match message.role {
            Role::User => out.turn(USER, None, message.content)?,
            // Template bỏ phần suy nghĩ của các lượt đã xong.
            Role::Assistant if message.calls.is_empty() => {
                out.turn(ASSISTANT, Some(FINAL), message.content)?;
            }
            Role::Assistant => {
                asked = message.calls;
                let plain = |m: &ChatMessage<'_>| m.role == Role::Assistant && m.calls.is_empty();
                calls(&mut out, message, rest[at + 1..].iter().any(plain))?;
            }
            Role::Tool => {
                let call = asked
                    .iter()
                    .find(|call| call.id == message.id)
                    .or(asked.last())
                    .ok_or(TokError::Chat(llmk_env::tr!(
                        "kết quả tool phải đứng sau lời gọi của nó",
                        "a tool result must come after its call"
                    )))?;
                let from = format!("{FUNCTIONS}{} {TO}{ASSISTANT}", call.name);
                out.turn(&from, Some(COMMENTARY), &quote(message.content))?;
            }
            Role::System => {
                return Err(TokError::Chat(llmk_env::tr!(
                    "gpt-oss chỉ nhận system ở đầu hội thoại",
                    "gpt-oss accepts system only at the start of the conversation"
                )));
            }
        }
    }
    match (thinking, tools) {
        // Mở sẵn kênh: model luôn bắt đầu bằng `analysis`, còn khi tắt suy nghĩ thì vào thẳng `final`.
        (Thinking::On(_), _) => out.open(ASSISTANT, Some(ANALYSIS))?,
        (Thinking::Off, []) => out.open(ASSISTANT, Some(FINAL))?,
        // Có tool thì model phải tự chọn kênh. Phần suy nghĩ viết sẵn cho nó biết đã nghĩ xong. Ngay sau kết quả
        // tool thì để trống: model hay thôi gọi các tool còn lại nếu đọc `OSS_DECIDE` ở đó.
        (Thinking::Off, _) => {
            let after = rest.last().is_some_and(|m| m.role == Role::Tool);
            out.turn(
                ASSISTANT,
                Some(ANALYSIS),
                if after { "" } else { OSS_DECIDE },
            )?;
            out.ids.extend(turn_head(tok)?);
        }
    }
    Ok(out.ids)
}

/// Lượt gọi tool. Phần suy nghĩ trước lời gọi chỉ còn khi chưa có câu trả lời nào sau nó (`answered`).
fn calls(out: &mut Turns<'_>, message: &ChatMessage<'_>, answered: bool) -> Result<(), TokError> {
    if !answered {
        // Template đưa chữ đi kèm vào `analysis`, và không nhận cả hai; model viết chữ đó ở `commentary`.
        let (think, say) = match (message.reasoning, message.content) {
            ("", content) => (content, ""),
            both => both,
        };
        for (channel, text) in [(ANALYSIS, think), (COMMENTARY, say)] {
            if !text.is_empty() {
                out.turn(ASSISTANT, Some(channel), text)?;
            }
        }
    }
    for call in message.calls {
        out.tag(START)?;
        out.text(&format!("{ASSISTANT} {TO}{FUNCTIONS}{}", call.name))?;
        out.tag(CHANNEL)?;
        out.text(&format!("{COMMENTARY} json"))?;
        out.tag(MESSAGE)?;
        out.text(&call.json)?;
        out.tag(CALL)?;
    }
    Ok(())
}
