//! Hội thoại Mistral v3: `[INST] câu hỏi[/INST] trả lời</s>`. Hai lượt liền nhau cùng vai gộp làm một.
//! System đứng trước câu hỏi đầu như llama.cpp, để lượt sau dùng lại phần đã đọc (`mistral-common` đặt trước
//! câu hỏi cuối). Template trong GGUF thêm một dấu cách trước `[/INST]`; bản sau của Mistral đã bỏ.

use super::*;

pub(super) fn build(
    tok: &Tokenizer,
    messages: &[ChatMessage<'_>],
    tools: &[String],
) -> Result<Vec<u32>, TokError> {
    let odd = |m: &ChatMessage<'_>| m.role == Role::Tool || !m.calls.is_empty();
    if !tools.is_empty() || messages.iter().any(odd) {
        return Err(TokError::Chat(NO_TOOLS));
    }
    let mut system: Vec<&str> = Vec::new();
    let mut turns: Vec<(Role, String)> = Vec::new();
    for message in messages {
        match (message.role, turns.last_mut()) {
            (Role::System, _) => system.push(trim(message.content)),
            (role, Some((last, text))) if *last == role => {
                text.push_str(DOUBLE_LF);
                text.push_str(trim(message.content));
            }
            (role, _) => turns.push((role, trim(message.content).into())),
        }
    }
    if turns.first().is_none_or(|(role, _)| *role != Role::User) {
        return Err(TokError::Chat("Mistral cần câu hỏi user đứng đầu"));
    }
    if !system.is_empty()
        && let Some((_, text)) = turns.first_mut()
    {
        *text = format!("{}{DOUBLE_LF}{text}", system.join(DOUBLE_LF));
    }
    let [open, close] = [INST, INST_END].map(|name| special_id(tok, name));
    let (open, close) = (open?, close?);
    let mut ids = vec![tok.bos.ok_or(TokError::Missing(BOS))?];
    for (role, text) in &turns {
        // Tokenizer tự thêm dấu cách ở đầu mỗi đoạn.
        let body = tok.encode(text, EncodeOptions::default())?;
        if *role == Role::User {
            ids.push(open);
            ids.extend(body);
            ids.push(close);
        } else {
            ids.extend(body);
            ids.push(tok.eos);
        }
    }
    Ok(ids)
}
