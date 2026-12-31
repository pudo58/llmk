//! Cách mỗi họ model viết một lần gọi tool, và phần JSON mà các template cần.

use super::*;

/// Một tham số cho template viết riêng từng cái: chuỗi để nguyên, kiểu khác là JSON.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CallArg {
    pub name: String,
    pub value: String,
    /// `value` là `true`, `false` hay `null` của JSON, không phải một chuỗi.
    pub word: bool,
}

/// Một lần assistant gọi tool.
/// `json` là cả object tham số. `id` là mã bên gọi đặt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub args: Vec<CallArg>,
    pub json: String,
    pub id: String,
}

impl ToolCall {
    /// Phần giữa hai thẻ `<tool_call>` của Qwen4, 3.6 và 3.5. `python`: viết `True`, `False`, `None`.
    pub(super) fn tagged(&self, python: bool) -> String {
        let mut text = format!("{FUNCTION}={}>\n", self.name);
        for arg in &self.args {
            let value = match arg.value.as_str() {
                "true" if python && arg.word => "True",
                "false" if python && arg.word => "False",
                "null" if python && arg.word => "None",
                value => value,
            };
            text.push_str(&format!(
                "{PARAMETER}{}>\n{value}\n{PARAMETER_END}\n",
                arg.name
            ));
        }
        text + FUNCTION_END + "\n"
    }
}

/// Dấu hiệu của một lần gọi tool trong câu trả lời.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallShape {
    pub open: u32,
    /// `None`: lời gọi kéo dài tới hết câu trả lời.
    pub close: Option<u32>,
    /// Lời gọi là JSON có `name` và `arguments` (hoặc `parameters`). Không thì là thẻ `<function=...>`.
    pub json: bool,
    /// Model cũng gọi mà không viết thẻ mở: câu trả lời bắt đầu ngay bằng `{`.
    pub bare: bool,
    /// Template nhận nhiều lời gọi trong một lượt.
    pub many: bool,
    /// Lời gọi là một lượt riêng (`TurnMarks`), tên tool nằm ở đầu lượt. `open` không dùng để nhận ra nó.
    pub turns: bool,
}

impl Tokenizer {
    /// Báo lỗi khi model không có template chat hoặc thiếu token của lời gọi.
    pub fn call_shape(&self) -> Result<CallShape, TokError> {
        let kind = self.chat_kind()?;
        let tagged = |json| -> Result<CallShape, TokError> {
            let [open, close] = tool_tags(self)?;
            Ok(CallShape {
                open,
                close: Some(close),
                json,
                bare: false,
                many: true,
                turns: false,
            })
        };
        let open_ended = |tag, bare| -> Result<CallShape, TokError> {
            Ok(CallShape {
                open: special_id(self, tag)?,
                close: None,
                json: true,
                bare,
                many: !bare,
                turns: false,
            })
        };
        match kind {
            ChatKind::Qwen4 | ChatKind::Qwen36 | ChatKind::Qwen35 => tagged(false),
            ChatKind::Qwen25 | ChatKind::Qwen3 => tagged(true),
            ChatKind::Llama3 | ChatKind::Llama31 => open_ended(PYTHON_TAG, true),
            ChatKind::Mistral => open_ended(TOOL_CALLS, false),
            // Model dừng ở `<|call|>` nên mỗi lượt chỉ có một lời gọi.
            ChatKind::Oss => Ok(CallShape {
                open: special_id(self, CHANNEL)?,
                close: Some(special_id(self, CALL)?),
                json: true,
                bare: false,
                many: false,
                turns: true,
            }),
        }
    }

    /// Phần nối vào prompt để câu trả lời chắc chắn là một lần gọi tool, và chữ của phần đó sau thẻ mở.
    /// Không có `name` thì model tự chọn tool.
    /// Với `CallShape::turns`, phần này đứng sau `<|start|>assistant` và chữ trả về luôn rỗng.
    pub fn open_call(&self, name: Option<&str>) -> Result<(Vec<u32>, String), TokError> {
        let shape = self.call_shape()?;
        if shape.turns {
            return Ok((harmony::call_head(self, name)?, String::new()));
        }
        let head = |args| match name {
            Some(name) => format!(r#"{{"name": {}, "{args}":"#, quote(name)),
            None => r#"{"name":"#.into(),
        };
        // Dấu `=` hay dính với tên thành một token, nên để model tự viết. Dấu cách sau `:` cũng vậy.
        let text = match (self.chat_kind()?, name) {
            (_, Some(name)) if !shape.json => format!("{FUNCTION}={name}>\n"),
            (_, None) if !shape.json => FUNCTION.into(),
            (ChatKind::Mistral, _) => format!("[{}", head("arguments")),
            (_, _) if shape.bare => head("parameters"),
            _ => format!("\n{}", head("arguments")),
        };
        let mut ids = Vec::new();
        ids.extend((!shape.bare).then_some(shape.open));
        ids.extend(self.encode(&text, EncodeOptions::default())?);
        Ok((ids, text))
    }
}

/// Token mở và đóng một lần gọi tool của Qwen.
pub(super) fn tool_tags(tok: &Tokenizer) -> Result<[u32; 2], TokError> {
    Ok([special_id(tok, TOOL_CALL)?, special_id(tok, TOOL_CALL_END)?])
}

/// Phần trong dấu ngoặc kép của một chuỗi JSON.
pub fn escape_json(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\x1f' => out.push_str(&format!("\\u{:04x}", c as u32)),
            _ => out.push(c),
        }
    }
    out
}

pub(super) fn quote(text: &str) -> String {
    format!("\"{}\"", escape_json(text))
}

/// JSON một dòng kiểu `json.dumps` thành kiểu `json.dumps(indent=4)`.
pub(super) fn indent(line: &str) -> String {
    let mut out = String::with_capacity(line.len() * 2);
    let (mut depth, mut quoted, mut slash) = (0, false, false);
    let feed = |out: &mut String, depth: usize| {
        out.push('\n');
        out.push_str(&"    ".repeat(depth));
    };
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if quoted {
            out.push(c);
            quoted = slash || c != '"';
            slash = !slash && c == '\\';
            continue;
        }
        match c {
            '{' | '[' => {
                out.push(c);
                if let Some(end) = chars.next_if(|&next| matches!(next, '}' | ']')) {
                    out.push(end);
                } else {
                    depth += 1;
                    feed(&mut out, depth);
                }
            }
            '}' | ']' => {
                depth = depth.saturating_sub(1);
                feed(&mut out, depth);
                out.push(c);
            }
            ',' => {
                out.push(c);
                feed(&mut out, depth);
                chars.next_if_eq(&' ');
            }
            _ => {
                quoted = c == '"';
                out.push(c);
            }
        }
    }
    out
}

#[test]
fn json_is_escaped_and_indented_like_python() {
    assert_eq!(
        escape_json("ệ🙂\"\\\r\n\t\0\x08\x0c\x1f"),
        r#"ệ🙂\"\\\r\n\t\u0000\u0008\u000c\u001f"#
    );
    let line = r#"{"a": [1, {"b": "x\\\", {y"}], "c": {}, "d": [], "e": "\\"}"#;
    let want = "{\n    \"a\": [\n        1,\n        {\n            \"b\": \"x\\\\\\\", {y\"\n        }\n    ],\n    \"c\": {},\n    \"d\": [],\n    \"e\": \"\\\\\"\n}";
    assert_eq!(indent(line), want);
}
