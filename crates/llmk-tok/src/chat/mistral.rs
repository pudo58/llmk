//! Hội thoại Mistral v3: `[INST] câu hỏi[/INST] trả lời</s>`. Hai lượt liền nhau cùng vai gộp làm một.
//! System đứng trước câu hỏi đầu như llama.cpp, để lượt sau dùng lại phần đã đọc (`mistral-common` đặt trước
//! câu hỏi cuối). Template trong GGUF thêm một dấu cách trước `[/INST]`; bản sau của Mistral đã bỏ.
//!
//! Template trong GGUF không có tool, nên phần tool theo `mistral-common`: khai báo đứng ngay trước câu hỏi
//! cuối, mỗi kết quả một khối riêng.

use super::*;

struct Turn<'a> {
    role: Role,
    text: String,
    calls: &'a [ToolCall],
}

pub(super) fn build(
    tok: &Tokenizer,
    messages: &[ChatMessage<'_>],
    tools: &[String],
) -> Result<Vec<u32>, TokError> {
    let mut system: Vec<&str> = Vec::new();
    let mut turns: Vec<Turn<'_>> = Vec::new();
    for message in messages {
        let content = trim(message.content);
        match (message.role, turns.last_mut()) {
            (Role::System, _) => system.push(content),
            (Role::Tool, _) => turns.push(Turn {
                role: Role::Tool,
                text: format!(
                    r#"{{"content": {}, "call_id": "{}"}}"#,
                    message.json,
                    short_id(message.id)
                ),
                calls: &[],
            }),
            (role, Some(last)) if last.role == role && last.calls.is_empty() => {
                last.text.push_str(DOUBLE_LF);
                last.text.push_str(content);
                last.calls = message.calls;
            }
            (role, _) => turns.push(Turn {
                role,
                text: content.into(),
                calls: message.calls,
            }),
        }
    }
    if turns.first().is_none_or(|turn| turn.role != Role::User) {
        return Err(TokError::Chat(llmk_env::tr!(
            "Mistral cần câu hỏi user đứng đầu",
            "Mistral needs a user question first"
        )));
    }
    if !system.is_empty()
        && let Some(first) = turns.first_mut()
    {
        first.text = format!("{}{DOUBLE_LF}{}", system.join(DOUBLE_LF), first.text);
    }
    let last_question = turns.iter().rposition(|turn| turn.role == Role::User);
    let mut ids = vec![tok.bos.ok_or(TokError::Missing(BOS))?];
    // Tokenizer tự thêm dấu cách ở đầu mỗi đoạn.
    let block = |ids: &mut Vec<u32>, tag, text: &str, end| -> Result<(), TokError> {
        ids.push(special_id(tok, tag)?);
        ids.extend(tok.encode(text, EncodeOptions::default())?);
        ids.push(special_id(tok, end)?);
        Ok(())
    };
    for (at, turn) in turns.iter().enumerate() {
        match turn.role {
            Role::Tool => block(&mut ids, TOOL_RESULTS, &turn.text, TOOL_RESULTS_END)?,
            Role::User => {
                if !tools.is_empty() && Some(at) == last_question {
                    let list = format!("[{}]", tools.join(", "));
                    block(&mut ids, TOOLS_LIST, &list, TOOLS_LIST_END)?;
                }
                block(&mut ids, INST, &turn.text, INST_END)?;
            }
            _ => {
                ids.extend(tok.encode(&turn.text, EncodeOptions::default())?);
                if !turn.calls.is_empty() {
                    ids.push(special_id(tok, TOOL_CALLS)?);
                    let calls: Vec<_> = turn.calls.iter().map(written).collect();
                    let text = format!("[{}]", calls.join(", "));
                    ids.extend(tok.encode(&text, EncodeOptions::default())?);
                }
                ids.push(tok.eos);
            }
        }
    }
    Ok(ids)
}

fn written(call: &ToolCall) -> String {
    format!(
        r#"{{"name": {}, "arguments": {}, "id": "{}"}}"#,
        quote(&call.name),
        call.json,
        short_id(&call.id)
    )
}

/// Mã 9 chữ và số như Mistral cần. Mã khác dạng được băm, nên lời gọi và kết quả của nó vẫn khớp nhau.
fn short_id(id: &str) -> String {
    if id.len() == CALL_ID && id.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return id.into();
    }
    let (_, mut hash) = fingerprint(id);
    let mut digit = || {
        let digit = char::from_digit((hash % 36) as u32, 36);
        hash /= 36;
        digit
    };
    (0..CALL_ID).filter_map(|_| digit()).collect()
}
