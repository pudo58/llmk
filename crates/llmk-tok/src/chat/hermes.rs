//! Lượt của Qwen2.5 và Qwen3. Hai họ viết tool giống nhau: mỗi lời gọi là một dòng JSON giữa hai thẻ
//! `<tool_call>`, các kết quả liền nhau nằm chung một lượt user.

use super::*;

/// Ghép chữ và thẻ. Thẻ có trong từ vựng là một token, không có thì là chữ (`<tool_response>` ở Qwen2.5).
/// Chữ liền nhau được mã hoá chung một chuỗi, như khi mã hoá cả prompt.
pub(super) struct Run<'f, 'a> {
    frame: &'f mut Frame<'a>,
    text: String,
}

impl<'f, 'a> Run<'f, 'a> {
    pub(super) fn open(frame: &'f mut Frame<'a>, role: &'static str) -> Result<Self, TokError> {
        let role = normal_id(frame.tok, role)?;
        frame.put(&[frame.start, role])?;
        Ok(Self {
            frame,
            text: String::new(),
        })
    }

    pub(super) fn push(&mut self, text: &str) {
        self.text.push_str(text);
    }

    fn flush(&mut self) -> Result<(), TokError> {
        self.frame.text(&std::mem::take(&mut self.text))
    }

    fn put(&mut self, id: u32) -> Result<(), TokError> {
        self.flush()?;
        self.frame.put(&[id])
    }

    pub(super) fn tag(&mut self, name: &'static str) -> Result<(), TokError> {
        match special_id(self.frame.tok, name) {
            Ok(id) => self.put(id),
            Err(_) => {
                self.text.push_str(name);
                Ok(())
            }
        }
    }

    fn calls(&mut self, calls: &[ToolCall]) -> Result<(), TokError> {
        for (at, call) in calls.iter().enumerate() {
            if at > 0 {
                self.text.push('\n');
            }
            self.tag(TOOL_CALL)?;
            self.text.push_str(&format!(
                "\n{{\"name\": {}, \"arguments\": {}}}\n",
                quote(&call.name),
                call.json
            ));
            self.tag(TOOL_CALL_END)?;
        }
        Ok(())
    }

    pub(super) fn close(mut self) -> Result<(), TokError> {
        self.put(self.frame.end)?;
        self.frame.put(&[self.frame.lf])
    }
}

/// Lượt system có khai báo tool. `system` gồm cả hai xuống dòng ngăn nó với phần sau.
fn declare(frame: &mut Frame<'_>, system: &str, tools: &[String]) -> Result<(), TokError> {
    let mut run = Run::open(frame, SYSTEM)?;
    run.text = format!("\n{system}{HERMES_HEAD}");
    for tool in tools {
        run.text.push('\n');
        run.text.push_str(tool);
    }
    run.text.push_str(HERMES_TAIL);
    run.tag(TOOL_CALL)?;
    run.tag(TOOL_CALL_END)?;
    run.text.push_str(HERMES_TAGS);
    run.tag(TOOL_CALL)?;
    run.text.push_str(HERMES_FORMAT);
    run.tag(TOOL_CALL_END)?;
    run.close()
}

/// Một cụm kết quả tool liền nhau.
pub(super) fn results<'t>(
    frame: &mut Frame<'_>,
    texts: impl Iterator<Item = &'t str>,
) -> Result<(), TokError> {
    let mut run = Run::open(frame, USER)?;
    for text in texts {
        run.text.push('\n');
        run.tag(TOOL_RESPONSE)?;
        run.text.push_str(&format!("\n{text}\n"));
        run.tag(TOOL_RESPONSE_END)?;
    }
    run.close()
}

/// Số kết quả tool từ `at`. 0 khi `at` nằm giữa một cụm, tức là đã viết rồi.
pub(super) fn run_of_results(messages: &[ChatMessage<'_>], at: usize) -> usize {
    if at > 0 && messages[at - 1].role == Role::Tool {
        return 0;
    }
    let tools = messages[at..].iter().take_while(|m| m.role == Role::Tool);
    tools.count()
}

/// Luật của template Qwen2.5: nội dung giữ nguyên, thiếu system thì dùng câu mặc định, và mở lượt assistant
/// không kèm thẻ nào.
pub(super) fn qwen25_turns(
    frame: &mut Frame<'_>,
    messages: &[ChatMessage<'_>],
    tools: &[String],
) -> Result<(), TokError> {
    let (system, rest) = match messages[0].role {
        Role::System => (messages[0].content, &messages[1..]),
        _ => (QWEN25_SYSTEM, messages),
    };
    if tools.is_empty() {
        frame.message(SYSTEM, system)?;
    } else {
        declare(frame, &format!("{system}{DOUBLE_LF}"), tools)?;
    }
    for (at, message) in rest.iter().enumerate() {
        match message.role {
            Role::System => frame.message(SYSTEM, message.content)?,
            Role::User => frame.message(USER, message.content)?,
            Role::Assistant if !message.calls.is_empty() => {
                let mut run = Run::open(frame, ASSISTANT)?;
                run.text.push('\n');
                if !message.content.is_empty() {
                    run.text.push_str(&format!("{}\n", message.content));
                }
                run.calls(message.calls)?;
                run.close()?;
            }
            Role::Assistant => frame.message(ASSISTANT, message.content)?,
            Role::Tool => match run_of_results(rest, at) {
                0 => {}
                n => results(frame, rest[at..at + n].iter().map(|m| m.content))?,
            },
        }
    }
    let role = normal_id(frame.tok, ASSISTANT)?;
    frame.put(&[frame.start, role, frame.lf])
}

/// Luật của template Qwen3: nội dung giữ nguyên khoảng trắng, và chỉ các lượt assistant sau câu hỏi
/// cuối giữ thinking.
pub(super) fn qwen3_turns(
    frame: &mut Frame<'_>,
    messages: &[ChatMessage<'_>],
    tools: &[String],
) -> Result<(), TokError> {
    let asks = |message: &ChatMessage<'_>| {
        let text = message.content;
        message.role == Role::User
            && !(text.contains(TOOL_RESPONSE) && text.contains(TOOL_RESPONSE_END))
    };
    let last = messages.len() - 1;
    let last_query = messages.iter().rposition(asks).unwrap_or(last);
    if !tools.is_empty() {
        let system = match messages[0].role {
            Role::System => format!("{}{DOUBLE_LF}", messages[0].content),
            _ => String::new(),
        };
        declare(frame, &system, tools)?;
    }
    for (at, message) in messages.iter().enumerate() {
        let mut content = message.content;
        match message.role {
            // Đã nằm trong lượt khai báo tool.
            Role::System if at == 0 && !tools.is_empty() => {}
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
                let plain = at <= last_query || (at < last && reasoning.is_empty());
                let mut run = Run::open(frame, ASSISTANT)?;
                run.text.push('\n');
                if plain {
                    run.text.push_str(content);
                } else {
                    run.put(run.frame.think)?;
                    run.text.push_str(&format!("\n{reasoning}\n"));
                    run.put(run.frame.close)?;
                    run.text.push_str(DOUBLE_LF);
                    run.text.push_str(content.trim_start_matches('\n'));
                }
                if !message.calls.is_empty() && !content.is_empty() {
                    run.text.push('\n');
                }
                run.calls(message.calls)?;
                run.close()?;
            }
            Role::Tool => match run_of_results(messages, at) {
                0 => {}
                n => results(frame, messages[at..at + n].iter().map(|m| m.content))?,
            },
        }
    }
    Ok(())
}
