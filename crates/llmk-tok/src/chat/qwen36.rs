//! Lượt của Qwen3.5 và Qwen3.6. Lời gọi viết bằng thẻ như Qwen4, kết quả tool gom vào một lượt user như Qwen3.
//! Template của Qwen3.5 chỉ khác ở chỗ viết `true` và `null` kiểu Python trong tham số.

use super::hermes::{Run, results, run_of_results};
use super::*;

/// Luật của template: mọi nội dung bị cắt khoảng trắng hai đầu, system chỉ đứng đầu, và chỉ các lượt assistant
/// sau câu hỏi cuối giữ thinking. Có tool thì khai báo đứng trước chữ của system.
pub(super) fn turns(
    frame: &mut Frame<'_>,
    messages: &[ChatMessage<'_>],
    tools: &[String],
    python: bool,
) -> Result<(), TokError> {
    let asks = |message: &ChatMessage<'_>| {
        let text = trim(message.content);
        message.role == Role::User
            && !(text.starts_with(TOOL_RESPONSE) && text.ends_with(TOOL_RESPONSE_END))
    };
    let last_query = messages
        .iter()
        .rposition(asks)
        .ok_or(TokError::Chat(llmk_env::tr!(
            "Qwen3.6 không có câu hỏi user ngoài tool_response",
            "Qwen3.6 has no user question other than tool_response"
        )))?;
    if !tools.is_empty() {
        let system = match messages[0].role {
            Role::System => trim(messages[0].content),
            _ => "",
        };
        declare(frame, system, tools)?;
    }
    for (at, message) in messages.iter().enumerate() {
        let content = trim(message.content);
        match message.role {
            Role::System if at > 0 => {
                return Err(TokError::Chat(llmk_env::tr!(
                    "Qwen3.6 chỉ nhận system ở đầu hội thoại",
                    "Qwen3.6 accepts system only at the start of the conversation"
                )));
            }
            // Đã nằm trong lượt khai báo tool.
            Role::System if !tools.is_empty() => {}
            Role::System => frame.message(SYSTEM, content)?,
            Role::User => frame.message(USER, content)?,
            Role::Assistant => assistant(frame, message, at > last_query, python)?,
            Role::Tool => match run_of_results(messages, at) {
                0 => {}
                n => {
                    let texts = messages[at..at + n].iter().map(|m| trim(m.content));
                    results(frame, texts)?;
                }
            },
        }
    }
    Ok(())
}

fn declare(frame: &mut Frame<'_>, system: &str, tools: &[String]) -> Result<(), TokError> {
    let mut run = Run::open(frame, SYSTEM)?;
    run.push(QWEN36_HEAD);
    for tool in tools {
        run.push("\n");
        run.push(tool);
    }
    for (at, part) in QWEN36_RULES.iter().enumerate() {
        if at > 0 {
            run.tag([TOOL_CALL, TOOL_CALL_END][(at - 1) % 2])?;
        }
        run.push(part);
    }
    if !system.is_empty() {
        run.push(DOUBLE_LF);
        run.push(system);
    }
    run.close()
}

fn assistant(
    frame: &mut Frame<'_>,
    message: &ChatMessage<'_>,
    thinks: bool,
    python: bool,
) -> Result<(), TokError> {
    let (mut reasoning, mut content) = (message.reasoning, trim(message.content));
    if reasoning.is_empty()
        && let Some((head, _)) = content.split_once(THINK_END)
    {
        let head = head.trim_end_matches('\n');
        reasoning = head.rsplit(THINK_START).next().unwrap_or(head);
        let tail = content.rsplit(THINK_END).next().unwrap_or(content);
        content = tail.trim_start_matches('\n');
    }
    let mut run = Run::open(frame, ASSISTANT)?;
    run.push(LF);
    if thinks {
        run.tag(THINK_START)?;
        run.push(&format!("\n{}\n", trim(reasoning)));
        run.tag(THINK_END)?;
        run.push(DOUBLE_LF);
    }
    run.push(content);
    for (at, call) in message.calls.iter().enumerate() {
        run.push(match at {
            0 if trim(content).is_empty() => "",
            0 => DOUBLE_LF,
            _ => LF,
        });
        run.tag(TOOL_CALL)?;
        run.push(&call.tagged(python));
        run.tag(TOOL_CALL_END)?;
    }
    run.close()
}
