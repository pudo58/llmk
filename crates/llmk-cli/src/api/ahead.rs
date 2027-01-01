//! `POST /v1/chat/read_ahead`: đọc trước câu người dùng còn đang gõ.
//!
//! Nội dung gửi lên giống một yêu cầu chat, câu cuối là phần đã gõ. Máy chủ đọc phần chắc chắn không đổi
//! khi gõ tiếp, để yêu cầu chat thật sau đó chỉ còn vài token. Đoán sai chỉ tốn công đọc: yêu cầu thật luôn
//! so lại từng token với phần đã đọc.

use llmk_consts::cli::api::{AHEAD_LOOSE, AHEAD_REPORT, AHEAD_WORD};
use llmk_decoder::DecodeSession;
use llmk_tok::{ChatMessage, Role, Thinking, TokError, Tokenizer};

use super::history::History;
use super::http::Refusal;
use super::reply::Usage;
use super::request::ChatRequest;
use super::{Event, fits};

/// Số byte đầu của `text` không đổi khi gõ thêm vào cuối: tới trước khoảng trắng cuối cùng, vì từ sau nó còn
/// đang gõ dở.
fn settled(text: &str) -> usize {
    let back = |chars: usize| text.char_indices().rev().nth(chars - 1).map(|(at, _)| at);
    let near = back(AHEAD_WORD).unwrap_or(0);
    match text[near..].rfind(char::is_whitespace) {
        Some(at) => text[..near + at].trim_end().len(),
        None if near == 0 => 0,
        None => back(AHEAD_LOOSE).unwrap_or(0),
    }
}

/// Token của cả hội thoại nếu gửi ngay, và số token đầu sẽ còn nguyên khi câu cuối được gõ tiếp.
pub(super) fn draft(
    tok: &Tokenizer,
    mut messages: Vec<ChatMessage<'_>>,
    thinking: Thinking,
    tools: &[String],
) -> Result<(Vec<u32>, usize), TokError> {
    let text = match messages.last() {
        Some(last) if last.role == Role::User => last.content,
        _ => {
            return Err(TokError::Chat(llmk_env::tr!(
                "đọc trước cần câu cuối là của user",
                "read-ahead needs the last message to be from the user"
            )));
        }
    };
    let now = tok.chat_messages(&messages, thinking, tools)?;
    // Hai bản chỉ khác nhau từ chỗ còn đổi được, nên phần đầu giống nhau là phần giữ được.
    let mut other = |content| {
        if let Some(last) = messages.last_mut() {
            last.content = content;
        }
        tok.chat_messages(&messages, thinking, tools)
    };
    let other = other(if text.is_empty() {
        "x"
    } else {
        &text[..settled(text)]
    })?;
    let same = now.iter().zip(&other).take_while(|(a, b)| a == b).count();
    Ok((now, same))
}

/// Đọc trước trên luồng chính. `stop` bật khi có yêu cầu khác đang đợi hoặc bên gọi đã đi.
pub(super) fn read(
    session: &mut DecodeSession,
    tok: &Tokenizer,
    history: &History,
    (ctx, thinking): (u32, Thinking),
    chat: &ChatRequest,
    stop: &dyn Fn() -> bool,
) -> Result<Event, Refusal> {
    let bad = |err: TokError| Refusal::new(400, err.to_string());
    let messages = chat.messages.iter().map(|m| m.view()).collect();
    let thinking = chat.thinking.unwrap_or(thinking);
    let (now, same) = draft(tok, messages, thinking, chat.tools.lines(tok)).map_err(bad)?;
    fits(now.len(), ctx)?;
    let mut usage = Usage {
        prompt: now.len(),
        kept: 0,
        generated: 0,
    };
    // Đang nhường máy thì không làm việc chưa ai cần.
    if session.lending() || stop() {
        return Ok(Event::Read(usage, 0));
    }
    let ids = history.adopt(tok, now[..same].to_vec());
    let turn = tok.last_turn(&ids).map_err(bad)?;
    let timing = session
        .read_ahead(&ids, turn, ctx, stop)
        .map_err(|err| Refusal::new(500, err.to_string()))?;
    usage.kept = timing.kept_tokens as usize;
    if timing.prefill_tokens >= AHEAD_REPORT {
        llmk_env::say!(
            "llmk: đọc trước {} token trong {:.1} giây",
            "llmk: read {} tokens ahead in {:.1} seconds",
            timing.prefill_tokens,
            timing.prefill_secs
        );
    }
    Ok(Event::Read(usage, timing.prefill_tokens as usize))
}

#[cfg(test)]
mod tests;
