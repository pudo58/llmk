//! Ghép hội thoại theo template của model: ChatML (Qwen), `<|start_header_id|>` (Llama 3) hoặc `[INST]` (Mistral). Chỉ nhận
//! đúng các template đã kiểm trên GGUF. Tool mới có cho Qwen4, ảnh chưa có.

use super::*;
use llmk_consts::tok::chat::*;

mod llama;
mod mistral;

#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effort {
    XHigh,
    High,
    Low,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thinking {
    Off,
    On(Effort),
}

impl Default for Thinking {
    fn default() -> Self {
        Self::On(Effort::High)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChatOptions<'a> {
    pub thinking: Thinking,
    pub system: Option<&'a str>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    /// Kết quả của một lần gọi tool.
    Tool,
}

/// Một lần assistant gọi tool. Giá trị tham số viết sẵn như template cần: chuỗi để nguyên, kiểu khác là JSON.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub args: Vec<(String, String)>,
}

/// Một lượt của hội thoại. `reasoning` là phần thinking đã sinh của assistant, rỗng khi không có. `calls` là
/// các tool nó gọi sau `content`.
#[derive(Clone, Copy, Debug)]
pub struct ChatMessage<'a> {
    pub role: Role,
    pub content: &'a str,
    pub reasoning: &'a str,
    pub calls: &'a [ToolCall],
}

impl<'a> ChatMessage<'a> {
    pub fn new(role: Role, content: &'a str) -> Self {
        Self {
            role,
            content,
            reasoning: "",
            calls: &[],
        }
    }
}

/// Chỉ áp dụng cho phần mới sinh khi prompt đã mở thinking.
#[derive(Clone, Copy, Debug)]
pub struct ThinkingBoundary {
    pub end_id: u32,
    pub separator: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ChatKind {
    Qwen4,
    Qwen36,
    Qwen3,
    // Từ đây trở đi không có thinking: mức thinking được yêu cầu không có tác dụng.
    Qwen25,
    Llama3,
    /// Llama 3.1: như `Llama3`, ngày trong lượt system cố định.
    Llama31,
    Mistral,
}

impl ChatKind {
    fn thinks(self) -> bool {
        matches!(self, Self::Qwen4 | Self::Qwen36 | Self::Qwen3)
    }
}

fn fingerprint(text: &str) -> (usize, u64) {
    let hash = text.bytes().fold(FNV_OFFSET, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(FNV_PRIME)
    });
    (text.len(), hash)
}

pub(super) fn identify(index: &GgufIndex) -> Option<ChatKind> {
    let text = index.meta_str(TEMPLATE)?;
    if index.metadata.iter().filter(|(k, _)| k == TEMPLATE).count() != 1 {
        return None;
    }
    match fingerprint(text) {
        QWEN4 => Some(ChatKind::Qwen4),
        QWEN36 => Some(ChatKind::Qwen36),
        QWEN3 => Some(ChatKind::Qwen3),
        QWEN25 => Some(ChatKind::Qwen25),
        LLAMA3 => Some(ChatKind::Llama3),
        LLAMA31 => Some(ChatKind::Llama31),
        MISTRAL => Some(ChatKind::Mistral),
        _ => None,
    }
}

impl Tokenizer {
    fn chat_kind(&self) -> Result<ChatKind, TokError> {
        self.chat_kind.ok_or(TokError::Chat(
            "thiếu template chat hoặc template chat chưa hỗ trợ; có thể tự viết ChatML rồi dùng --special all thay cho --chat",
        ))
    }

    /// Dựng một lượt user và mở lượt assistant. Không nhận thẻ trong nội dung.
    pub fn chat(&self, user: &str, options: ChatOptions<'_>) -> Result<Vec<u32>, TokError> {
        let mut messages = Vec::with_capacity(2);
        messages.extend(options.system.map(|s| ChatMessage::new(Role::System, s)));
        messages.push(ChatMessage::new(Role::User, user));
        self.chat_messages(&messages, options.thinking, &[])
    }

    /// Dựng cả hội thoại rồi mở lượt assistant kế. Không nhận thẻ trong nội dung. `tools` là khai báo của
    /// từng tool, mỗi cái một dòng JSON.
    pub fn chat_messages(
        &self,
        messages: &[ChatMessage<'_>],
        thinking: Thinking,
        tools: &[String],
    ) -> Result<Vec<u32>, TokError> {
        build(self, self.chat_kind()?, messages, thinking, tools)
    }

    /// Token mở và đóng một lần gọi tool.
    pub fn tool_tags(&self) -> Result<[u32; 2], TokError> {
        Ok([
            special_id(self, TOOL_CALL)?,
            special_id(self, TOOL_CALL_END)?,
        ])
    }

    /// Phần nối vào prompt để câu trả lời chắc chắn là một lần gọi tool, và chữ của phần đó sau thẻ mở.
    /// Không có `name` thì model tự chọn tool.
    pub fn open_call(&self, name: Option<&str>) -> Result<(Vec<u32>, String), TokError> {
        // Dấu `=` hay dính với tên thành một token, nên để model tự viết.
        let text = match name {
            Some(name) => format!("{FUNCTION}={name}>\n"),
            None => FUNCTION.into(),
        };
        let mut ids = vec![special_id(self, TOOL_CALL)?];
        ids.extend(self.encode(&text, EncodeOptions::default())?);
        Ok((ids, text))
    }

    /// Số token của `ids` (từ `chat_messages`) tới hết phần không phụ thuộc câu trả lời kế: ngay trước
    /// thẻ mở thinking của lượt assistant vừa mở. Yêu cầu sau của cùng hội thoại bắt đầu bằng đúng
    /// phần này. Model không có thinking: cả `ids`.
    pub fn answer_start(&self, ids: &[u32]) -> Result<usize, TokError> {
        if self.chat_kind.is_some_and(|kind| !kind.thinks()) {
            return Ok(ids.len());
        }
        let think = special_id(self, THINK_START)?;
        Ok(ids.iter().rposition(|&id| id == think).unwrap_or(ids.len()))
    }

    /// Số token của `ids` (từ `chat_messages`) tới trước câu hỏi đầu tiên: phần `system` và khai báo tool,
    /// thường giống nhau giữa các cuộc chat.
    pub fn first_question(&self, ids: &[u32]) -> Result<usize, TokError> {
        if self.chat_kind == Some(ChatKind::Mistral) {
            let open = turn_id(self)?;
            return Ok(ids.iter().position(|&id| id == open).unwrap_or(0));
        }
        let open = [turn_id(self)?, normal_id(self, USER)?];
        Ok(ids.windows(2).position(|pair| pair == open).unwrap_or(0))
    }

    /// Số token của `ids` (từ `chat_messages`) tới trước lượt cuối cùng được mở.
    pub fn last_turn(&self, ids: &[u32]) -> Result<usize, TokError> {
        let start = turn_id(self)?;
        Ok(ids.iter().rposition(|&id| id == start).unwrap_or(0))
    }

    /// `None` khi model không có thinking: mọi chữ sinh ra là câu trả lời.
    pub fn thinking_boundary(&self) -> Result<Option<ThinkingBoundary>, TokError> {
        let kind = self.chat_kind()?;
        if !kind.thinks() {
            return Ok(None);
        }
        Ok(Some(ThinkingBoundary {
            end_id: special_id(self, THINK_END)?,
            separator: match kind {
                ChatKind::Qwen4 => "",
                _ => DOUBLE_LF,
            },
        }))
    }
}

/// Token mở một lượt.
fn turn_id(tok: &Tokenizer) -> Result<u32, TokError> {
    let name = match tok.chat_kind {
        Some(ChatKind::Llama3 | ChatKind::Llama31) => HEADER,
        Some(ChatKind::Mistral) => INST,
        _ => IM_START,
    };
    special_id(tok, name)
}

fn special_id(tok: &Tokenizer, name: &'static str) -> Result<u32, TokError> {
    tok.specials[name.as_bytes()[0] as usize]
        .iter()
        .copied()
        .find(|&id| tok.bytes(id) == name.as_bytes())
        .ok_or(TokError::MissingChatToken(name))
}

// Jinja trim dùng str.strip của Python, gồm cả bốn dấu phân cách ASCII.
fn trim(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\x1c'..='\x1f'))
}

/// ID của các mảnh ChatML.
struct Frame<'a> {
    tok: &'a Tokenizer,
    start: u32,
    end: u32,
    /// Hai thẻ thinking; 0 ở Qwen2.5, là model không có hai thẻ này.
    think: u32,
    close: u32,
    lf: u32,
    ids: Vec<u32>,
}

impl<'a> Frame<'a> {
    fn new(tok: &'a Tokenizer, kind: ChatKind) -> Result<Self, TokError> {
        let tag = |name| {
            if kind.thinks() {
                special_id(tok, name)
            } else {
                Ok(0)
            }
        };
        Ok(Self {
            tok,
            start: special_id(tok, IM_START)?,
            end: special_id(tok, IM_END)?,
            think: tag(THINK_START)?,
            close: tag(THINK_END)?,
            lf: normal_id(tok, LF)?,
            ids: Vec::new(),
        })
    }

    fn put(&mut self, ids: &[u32]) -> Result<(), TokError> {
        self.ids.try_reserve(ids.len())?;
        self.ids.extend_from_slice(ids);
        Ok(())
    }

    fn text(&mut self, text: &str) -> Result<(), TokError> {
        let literal = EncodeOptions {
            special: SpecialPolicy::Literal,
            max_ids: None,
        };
        let body = self.tok.encode(text, literal)?;
        self.put(&body)
    }

    /// Một lượt chỉ có nội dung.
    fn message(&mut self, role: &'static str, mut content: &str) -> Result<(), TokError> {
        self.put(&[self.start, normal_id(self.tok, role)?])?;
        // LF sau tên vai có thể ghép với đoạn trắng đầu của Qwen4.
        // Ví dụ user bắt đầu bằng LF thì hai LF dùng chung một ID.
        if content.starts_with(char::is_whitespace)
            && let Some(head) = self.tok.profile.pre.split(content).next()
            && head.ends_with(['\r', '\n'])
        {
            let mut prefix = String::new();
            prefix.try_reserve(LF.len() + head.len())?;
            prefix.push_str(LF);
            prefix.push_str(head);
            self.text(&prefix)?;
            content = &content[head.len()..];
        } else {
            self.put(&[self.lf])?;
        }
        self.text(content)?;
        self.put(&[self.end, self.lf])
    }

    /// Lượt assistant đã sinh. Template Qwen4 giữ thinking của mọi lượt và luôn có cặp thẻ, kể cả khi
    /// lượt đó không có thinking.
    fn assistant(&mut self, message: &ChatMessage<'_>) -> Result<(), TokError> {
        let role = normal_id(self.tok, ASSISTANT)?;
        self.put(&[self.start, role, self.lf, self.think])?;
        self.text(trim(message.reasoning))?;
        self.put(&[self.close])?;
        self.text(trim(message.content))?;
        for call in message.calls {
            self.call(call)?;
        }
        self.put(&[self.end, self.lf])
    }

    fn call(&mut self, call: &ToolCall) -> Result<(), TokError> {
        let [open, close] = self.tok.tool_tags()?;
        let mut text = format!("{FUNCTION}={}>\n", call.name);
        for (name, value) in &call.args {
            text.push_str(&format!("{PARAMETER}{name}>\n{value}\n{PARAMETER_END}\n"));
        }
        text.push_str(FUNCTION_END);
        text.push('\n');
        self.put(&[open])?;
        self.text(&text)?;
        self.put(&[close])
    }

    /// Lượt system đầu của Qwen4: mức suy nghĩ và khai báo tool.
    fn preamble(&mut self, effort: &'static str, tools: &[String]) -> Result<(), TokError> {
        if tools.is_empty() {
            return self.message(SYSTEM, effort);
        }
        let [open, close] = self.tok.tool_tags()?;
        self.put(&[self.start, normal_id(self.tok, SYSTEM)?, self.lf])?;
        let mut text = format!("{effort}{TOOLS_HEAD}");
        for tool in tools {
            text.push_str(tool);
            text.push('\n');
        }
        text.push_str(TOOLS_TAIL);
        self.text(&text)?;
        self.put(&[open])?;
        self.text(TOOLS_FORMAT)?;
        self.put(&[close, self.end, self.lf])
    }
}

/// Luật của template Qwen3.6: mọi nội dung bị cắt khoảng trắng hai đầu, system chỉ đứng đầu, và chỉ các
/// lượt assistant sau câu hỏi cuối giữ thinking.
fn qwen36_turns(frame: &mut Frame<'_>, messages: &[ChatMessage<'_>]) -> Result<(), TokError> {
    let asks = |message: &ChatMessage<'_>| {
        let text = trim(message.content);
        message.role == Role::User
            && !(text.starts_with(TOOL_RESPONSE) && text.ends_with(TOOL_RESPONSE_END))
    };
    let last_query = messages.iter().rposition(asks).ok_or(TokError::Chat(
        "Qwen3.6 không có câu hỏi user ngoài tool_response",
    ))?;
    for (at, message) in messages.iter().enumerate() {
        let mut content = trim(message.content);
        match message.role {
            Role::System if at > 0 => {
                return Err(TokError::Chat("Qwen3.6 chỉ nhận system ở đầu hội thoại"));
            }
            Role::System => frame.message(SYSTEM, content)?,
            Role::User => frame.message(USER, content)?,
            Role::Assistant => {
                let mut reasoning = message.reasoning;
                if reasoning.is_empty()
                    && let Some((head, _)) = content.split_once(THINK_END)
                {
                    let head = head.trim_end_matches('\n');
                    reasoning = head.rsplit(THINK_START).next().unwrap_or(head);
                    let tail = content.rsplit(THINK_END).next().unwrap_or(content);
                    content = tail.trim_start_matches('\n');
                }
                let role = normal_id(frame.tok, ASSISTANT)?;
                frame.put(&[frame.start, role, frame.lf])?;
                if at > last_query {
                    frame.put(&[frame.think])?;
                    frame.text(&format!("\n{}\n", trim(reasoning)))?;
                    frame.put(&[frame.close])?;
                    frame.text(&format!("\n\n{content}"))?;
                } else {
                    frame.text(content)?;
                }
                frame.put(&[frame.end, frame.lf])?;
            }
            Role::Tool => return Err(TokError::Chat(NO_TOOLS)),
        }
    }
    Ok(())
}

/// Luật của template Qwen3: nội dung giữ nguyên khoảng trắng, và chỉ các lượt assistant sau câu hỏi
/// cuối giữ thinking.
fn qwen3_turns(frame: &mut Frame<'_>, messages: &[ChatMessage<'_>]) -> Result<(), TokError> {
    let asks = |message: &ChatMessage<'_>| {
        let text = message.content;
        message.role == Role::User
            && !(text.contains(TOOL_RESPONSE) && text.contains(TOOL_RESPONSE_END))
    };
    let last = messages.len() - 1;
    let last_query = messages.iter().rposition(asks).unwrap_or(last);
    for (at, message) in messages.iter().enumerate() {
        let mut content = message.content;
        match message.role {
            Role::System => frame.message(SYSTEM, content)?,
            Role::User => frame.message(USER, content)?,
            Role::Assistant => {
                let mut reasoning = message.reasoning;
                if reasoning.is_empty()
                    && let Some((head, _)) = content.split_once(THINK_END)
                {
                    let head = head.trim_end_matches('\n');
                    reasoning = head.rsplit(THINK_START).next().unwrap_or(head);
                    let tail = content.rsplit(THINK_END).next().unwrap_or(content);
                    content = tail.trim_start_matches('\n');
                }
                let reasoning = reasoning.trim_matches('\n');
                if at <= last_query || (at < last && reasoning.is_empty()) {
                    frame.message(ASSISTANT, content)?;
                    continue;
                }
                let role = normal_id(frame.tok, ASSISTANT)?;
                frame.put(&[frame.start, role, frame.lf, frame.think])?;
                frame.text(&format!("\n{reasoning}\n"))?;
                frame.put(&[frame.close])?;
                frame.text(&format!("\n\n{}", content.trim_start_matches('\n')))?;
                frame.put(&[frame.end, frame.lf])?;
            }
            Role::Tool => return Err(TokError::Chat(NO_TOOLS)),
        }
    }
    Ok(())
}

/// Luật của template Qwen2.5: nội dung giữ nguyên, thiếu system thì dùng câu mặc định, và mở lượt assistant
/// không kèm thẻ nào.
fn qwen25_turns(frame: &mut Frame<'_>, messages: &[ChatMessage<'_>]) -> Result<(), TokError> {
    if messages[0].role != Role::System {
        frame.message(SYSTEM, QWEN25_SYSTEM)?;
    }
    for message in messages {
        let role = match message.role {
            Role::System => SYSTEM,
            Role::User => USER,
            Role::Assistant => ASSISTANT,
            Role::Tool => return Err(TokError::Chat(NO_TOOLS)),
        };
        frame.message(role, message.content)?;
    }
    let role = normal_id(frame.tok, ASSISTANT)?;
    frame.put(&[frame.start, role, frame.lf])
}

fn normal_id(tok: &Tokenizer, name: &'static str) -> Result<u32, TokError> {
    tok.whole(name.as_bytes())
        .ok_or(TokError::MissingChatToken(name))
}

fn build(
    tok: &Tokenizer,
    kind: ChatKind,
    messages: &[ChatMessage<'_>],
    thinking: Thinking,
    tools: &[String],
) -> Result<Vec<u32>, TokError> {
    if messages.is_empty() {
        return Err(TokError::Chat("hội thoại rỗng"));
    }
    match kind {
        ChatKind::Llama3 => return llama::build(tok, messages, tools, &llama::today()),
        ChatKind::Llama31 => return llama::build(tok, messages, tools, LLAMA31_DATE),
        ChatKind::Mistral => return mistral::build(tok, messages, tools),
        _ => {}
    }
    let mut frame = Frame::new(tok, kind)?;
    match kind {
        ChatKind::Qwen4 => {
            let effort = match thinking {
                Thinking::Off => SYSTEM_OFF,
                Thinking::On(Effort::XHigh) => SYSTEM_XHIGH,
                Thinking::On(Effort::High) => SYSTEM_HIGH,
                Thinking::On(Effort::Low) => SYSTEM_LOW,
            };
            frame.preamble(effort, tools)?;
            for message in messages {
                match message.role {
                    Role::System => frame.message(SYSTEM, message.content)?,
                    Role::User => frame.message(USER, message.content)?,
                    Role::Assistant => frame.assistant(message)?,
                    Role::Tool => frame.message(TOOL, &format!("{}\n", message.content))?,
                }
            }
        }
        _ => {
            if kind.thinks() && matches!(thinking, Thinking::On(Effort::XHigh | Effort::Low)) {
                return Err(TokError::Chat("chỉ Qwen4 hỗ trợ --effort khác high"));
            }
            if !tools.is_empty() || messages.iter().any(|m| !m.calls.is_empty()) {
                return Err(TokError::Chat(NO_TOOLS));
            }
            if kind == ChatKind::Qwen25 {
                qwen25_turns(&mut frame, messages)?;
                return Ok(frame.ids);
            }
            if kind == ChatKind::Qwen3 {
                qwen3_turns(&mut frame, messages)?;
            } else {
                qwen36_turns(&mut frame, messages)?;
            }
        }
    }
    // Template Qwen3 để model tự viết `<think>` khi bật thinking. Mở sẵn thẻ đó cho ra cùng dãy ID mà
    // mọi nơi đọc câu trả lời dùng chung một quy ước.
    let role = normal_id(tok, ASSISTANT)?;
    frame.put(&[frame.start, role, frame.lf, frame.think])?;
    match (kind, thinking) {
        (ChatKind::Qwen4, Thinking::On(_)) => {}
        (ChatKind::Qwen4, Thinking::Off) => frame.put(&[frame.close])?,
        (_, Thinking::On(_)) => frame.put(&[frame.lf])?,
        (_, Thinking::Off) => {
            let pair = normal_id(tok, DOUBLE_LF)?;
            frame.put(&[pair, frame.close, pair])?;
        }
    }
    Ok(frame.ids)
}
