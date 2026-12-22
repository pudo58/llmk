//! ChatML một lượt. Chỉ nhận đúng hai template đã kiểm trên GGUF.

use super::*;
use llmk_consts::tok::chat::*;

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
        build(self, self.chat_kind()?, user, options)
    }

    pub fn thinking_boundary(&self) -> Result<ThinkingBoundary, TokError> {
        let kind = self.chat_kind()?;
        Ok(ThinkingBoundary {
            end_id: special_id(self, THINK_END)?,
            separator: match kind {
                ChatKind::Qwen4 => "",
                ChatKind::Qwen36 => DOUBLE_LF,
            },
        })
    }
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

fn build(
    tok: &Tokenizer,
    kind: ChatKind,
    user: &str,
    options: ChatOptions<'_>,
) -> Result<Vec<u32>, TokError> {
    let normal = |name: &'static str| {
        tok.whole(name.as_bytes())
            .ok_or(TokError::MissingChatToken(name))
    };
    let start = special_id(tok, IM_START)?;
    let end = special_id(tok, IM_END)?;
    let think = special_id(tok, THINK_START)?;
    let close = special_id(tok, THINK_END)?;
    let lf = normal(LF)?;
    let mut ids = Vec::new();
    let literal = EncodeOptions {
        special: SpecialPolicy::Literal,
        max_ids: None,
    };
    let mut message = |role, mut content: &str| -> Result<(), TokError> {
        ids.try_reserve(3)?;
        ids.extend([start, normal(role)?]);
        // LF sau tên vai có thể ghép với đoạn trắng đầu của Qwen4.
        // Ví dụ user bắt đầu bằng LF thì hai LF dùng chung một ID.
        if content.starts_with(char::is_whitespace)
            && let Some(head) = split::split(content).next()
            && head.ends_with(['\r', '\n'])
        {
            let mut prefix = String::new();
            prefix.try_reserve(LF.len() + head.len())?;
            prefix.push_str(LF);
            prefix.push_str(head);
            let leading = tok.encode(&prefix, literal)?;
            ids.try_reserve(leading.len())?;
            ids.extend(leading);
            content = &content[head.len()..];
        } else {
            ids.push(lf);
        }
        let body = tok.encode(content, literal)?;
        ids.try_reserve(body.len() + 2)?;
        ids.extend(body);
        ids.extend([end, lf]);
        Ok(())
    };

    let (system, user) = match kind {
        ChatKind::Qwen4 => {
            let effort = match options.thinking {
                Thinking::Off => SYSTEM_OFF,
                Thinking::On(Effort::XHigh) => SYSTEM_XHIGH,
                Thinking::On(Effort::High) => SYSTEM_HIGH,
                Thinking::On(Effort::Low) => SYSTEM_LOW,
            };
            message(SYSTEM, effort)?;
            (options.system, user)
        }
        ChatKind::Qwen36 => {
            if matches!(options.thinking, Thinking::On(Effort::XHigh | Effort::Low)) {
                return Err(TokError::Chat("Qwen3.6 không hỗ trợ --effort khác high"));
            }
            let user = trim(user);
            if user.starts_with(TOOL_RESPONSE) && user.ends_with(TOOL_RESPONSE_END) {
                return Err(TokError::Chat(
                    "Qwen3.6 không có câu hỏi user ngoài tool_response",
                ));
            }
            (options.system.map(trim), user)
        }
    };
    if let Some(text) = system {
        message(SYSTEM, text)?;
    }
    message(USER, user)?;
    ids.try_reserve(7)?;
    ids.extend([start, normal(ASSISTANT)?, lf, think]);
    match (kind, options.thinking) {
        (ChatKind::Qwen4, Thinking::On(_)) => {}
        (ChatKind::Qwen4, Thinking::Off) => ids.push(close),
        (ChatKind::Qwen36, Thinking::On(_)) => ids.push(lf),
        (ChatKind::Qwen36, Thinking::Off) => {
            let pair = normal(DOUBLE_LF)?;
            ids.extend([pair, close, pair]);
        }
    }
    Ok(ids)
}
