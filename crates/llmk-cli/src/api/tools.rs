//! Gọi tool: khai báo của bên gọi, và lời gọi model đang viết.
//!
//! Qwen4, 3.6 và 3.5 viết lời gọi giữa hai thẻ `<tool_call>`:
//!
//! ```text
//! <function=tên>
//! <parameter=tham số>
//! giá trị
//! </parameter>
//! </function>
//! ```
//!
//! Các model khác viết JSON (`json_call.rs`). `CallReader` đổi dần cả hai thành tên và JSON tham số của
//! OpenAI. llmk không chạy tool. Tên và kiểu tham số được ép
//! theo khai báo (`form.rs`), trừ các model viết lời gọi không có thẻ đóng.

use std::sync::Arc;

use llmk_consts::tok::chat::{FUNCTION, FUNCTION_END, PARAMETER, PARAMETER_END};
use llmk_tok::{CallShape, Tokenizer, TurnFormat};

use super::http::Refusal;
use super::json::{Json, quote};
use crate::text::escape_json;

mod json_call;
mod typescript;
use json_call::JsonCalls;

/// `tool_choice`. `none` thì coi như yêu cầu không có tool nào.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) enum Pick {
    #[default]
    Auto,
    /// Phải gọi ít nhất một tool.
    Any,
    Named(String),
}

#[derive(Debug)]
pub(super) struct Spec {
    pub name: String,
    /// `parameters`, `Null` khi không khai báo.
    pub schema: Json,
}

impl Spec {
    /// `parameters.properties`.
    pub fn params(&self) -> &Json {
        self.schema.get("properties").unwrap_or(&Json::Null)
    }
}

#[derive(Debug, Default)]
pub(super) struct Tools {
    /// Khai báo từng tool đúng như template viết: JSON, và TypeScript cho gpt-oss.
    lines: Vec<String>,
    typed: Vec<String>,
    pub specs: Vec<Spec>,
    pub pick: Pick,
    /// Được gọi nhiều tool trong một câu trả lời.
    pub many: bool,
}

fn bad(message: impl Into<String>) -> Refusal {
    Refusal::new(400, message)
}

impl Tools {
    /// Khai báo từng tool theo template của `tok`.
    pub fn lines(&self, tok: &Tokenizer) -> &[String] {
        if tok.typed_tools() {
            &self.typed
        } else {
            &self.lines
        }
    }

    pub fn read(json: &Json) -> Result<Self, Refusal> {
        let list = match json.get("tools") {
            Some(tools) => tools.items().ok_or_else(|| {
                bad(llmk_env::tr!(
                    "tools phải là mảng",
                    "tools must be an array"
                ))
            })?,
            None => &[],
        };
        let mut tools = Self {
            many: true,
            ..Self::default()
        };
        for (i, tool) in list.iter().enumerate() {
            let function = tool
                .get("function")
                .filter(|_| tool.get("type").is_none_or(|t| t.str() == Some("function")))
                .ok_or_else(|| {
                    bad(llmk_env::text!(
                        "tools[{i}] phải có type function và phần function",
                        "tools[{i}] must have type function and a function field"
                    ))
                })?;
            let name = function
                .get("name")
                .and_then(Json::str)
                // Tên nằm trong thẻ `<function=tên>`.
                .filter(|name| !name.is_empty() && !name.contains(['<', '>', '\n', '\r', ' ']))
                .ok_or_else(|| {
                    bad(llmk_env::text!(
                        "tools[{i}] thiếu tên hoặc tên có ký tự lạ",
                        "tools[{i}] is missing a name or its name has invalid characters"
                    ))
                })?;
            // Template thêm `type` khi bên gọi bỏ qua.
            tools.lines.push(if tool.get("type").is_some() {
                tool.dump()
            } else {
                format!(r#"{{"type": "function", "function": {}}}"#, function.dump())
            });
            tools.typed.push(typescript::declare(function, name));
            let schema = function.get("parameters").cloned().unwrap_or(Json::Null);
            tools.specs.push(Spec {
                name: name.into(),
                schema,
            });
        }
        let wrong = || {
            bad(llmk_env::tr!(
                "tool_choice phải là auto, none, required, hoặc tên một tool trong tools",
                "tool_choice must be auto, none, required, or the name of a tool in tools"
            ))
        };
        match json.get("tool_choice") {
            None => {}
            Some(Json::Str(word)) => match word.as_str() {
                "auto" => {}
                "none" => return Ok(Self::default()),
                "required" if !list.is_empty() => tools.pick = Pick::Any,
                _ => return Err(wrong()),
            },
            Some(choice) => {
                let name = choice
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Json::str)
                    .filter(|name| tools.specs.iter().any(|spec| spec.name == *name))
                    .ok_or_else(wrong)?;
                tools.pick = Pick::Named(name.into());
            }
        }
        if let Some(many) = json.get("parallel_tool_calls") {
            tools.many = many.bool().ok_or_else(|| {
                bad(llmk_env::tr!(
                    "parallel_tool_calls phải là true hoặc false",
                    "parallel_tool_calls must be true or false"
                ))
            })?;
        }
        // Chỉ định một tool nghĩa là gọi đúng một lần.
        tools.many &= !matches!(tools.pick, Pick::Named(_));
        Ok(tools)
    }
}

/// Cách đọc giá trị của một tham số. Model viết chuỗi để nguyên và viết kiểu khác thành JSON, nên phải nhìn
/// schema mới biết `5` là số hay chuỗi.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Text,
    TextOrNull,
    Json,
}

pub(super) fn kind(params: &Json, name: &str) -> Kind {
    let Some(schema) = params.get(name) else {
        // Tham số không khai báo: không có căn cứ để đổi kiểu.
        return Kind::Text;
    };
    let mut types = Vec::new();
    let mut add = |schema: &Json| match schema.get("type") {
        Some(Json::Str(one)) => types.push(one.clone()),
        Some(Json::Arr(list)) => types.extend(list.iter().filter_map(Json::str).map(String::from)),
        _ => {}
    };
    add(schema);
    for any in ["anyOf", "oneOf"] {
        for one in schema.get(any).and_then(Json::items).unwrap_or_default() {
            add(one);
        }
    }
    let has = |name: &str| types.iter().any(|t| t == name);
    let words = |list: &[Json]| list.iter().any(|v| v.str().is_some());
    if has("string")
        || types.is_empty() && schema.get("enum").and_then(Json::items).is_some_and(words)
    {
        if has("null") {
            Kind::TextOrNull
        } else {
            Kind::Text
        }
    } else {
        Kind::Json
    }
}

/// Giá trị đã đủ chữ, viết thành JSON.
fn settle(kind: Kind, text: &str) -> String {
    let word = text.trim();
    match (kind, word) {
        (Kind::TextOrNull | Kind::Json, "null" | "None") => "null".into(),
        (Kind::Json, "True" | "False") => word.to_lowercase(),
        (Kind::Json, _) if Json::parse(word).is_ok() => word.into(),
        // Không đúng kiểu đã khai báo thì đưa nguyên văn để bên gọi thấy model viết gì.
        _ => quote(text),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Piece {
    /// Tên tool.
    Open(String),
    /// Đoạn kế của JSON tham số.
    Args(String),
}

#[derive(Debug)]
enum At {
    Name,
    /// Giữa các tham số.
    Between,
    /// Trong một giá trị. `fresh`: chưa bỏ xuống dòng sau thẻ mở.
    Value {
        kind: Kind,
        fresh: bool,
    },
    Done,
}

/// Đọc dần phần lời gọi của câu trả lời. Mỗi mảnh ra kèm số thứ tự của lời gọi trong phần đó.
#[derive(Debug)]
pub(super) enum CallReader {
    Tags(TagCall),
    Json(JsonCalls),
}

impl CallReader {
    /// `bare`: phần này không mở bằng thẻ.
    pub fn new(tools: Arc<Tools>, shape: CallShape, bare: bool) -> Self {
        if shape.json {
            Self::Json(JsonCalls::new(tools, bare))
        } else {
            Self::Tags(TagCall::new(tools))
        }
    }

    /// Trả chữ đã đọc ngay khi biết nó không phải lời gọi.
    pub fn push(&mut self, text: &str, out: &mut Vec<(usize, Piece)>) -> Option<String> {
        match self {
            Self::Tags(call) => {
                let mut pieces = Vec::new();
                call.push(text, &mut pieces);
                out.extend(pieces.into_iter().map(|piece| (0, piece)));
                None
            }
            Self::Json(calls) => calls.push(text, out),
        }
    }

    /// Số lời gọi đã trọn vẹn khi không có thẻ đóng để báo.
    pub fn done(&self) -> usize {
        match self {
            Self::Tags(_) => 0,
            Self::Json(calls) => calls.done,
        }
    }

    /// Chữ đang giữ có thể vẫn là câu trả lời thường.
    pub fn doubtful(&self) -> bool {
        matches!(self, Self::Json(calls) if calls.doubtful())
    }

    /// Hết phần lời gọi: số lời gọi, hoặc chữ đã đọc nếu nó không phải lời gọi.
    pub fn finish(self, out: &mut Vec<(usize, Piece)>) -> Result<usize, String> {
        match self {
            Self::Tags(call) => {
                let mut pieces = Vec::new();
                let text = call.finish(&mut pieces);
                out.extend(pieces.into_iter().map(|piece| (0, piece)));
                text.map_or(Ok(1), Err)
            }
            Self::Json(mut calls) => {
                let text = calls.finish(out);
                text.map_or(Ok(calls.done), Err)
            }
        }
    }
}

/// Lời gọi của Qwen4, 3.6 và 3.5, giữa hai thẻ `<tool_call>`.
#[derive(Debug)]
pub(super) struct TagCall {
    tools: Arc<Tools>,
    /// Chỉ số của tool đang gọi trong `tools`.
    spec: Option<usize>,
    at: At,
    /// Đã có tham số nào chưa.
    some: bool,
    held: String,
}

impl TagCall {
    pub fn new(tools: Arc<Tools>) -> Self {
        Self {
            tools,
            spec: None,
            at: At::Name,
            some: false,
            held: String::new(),
        }
    }

    pub fn push(&mut self, text: &str, out: &mut Vec<Piece>) {
        self.held.push_str(text);
        while self.step(out) {}
    }

    /// Tiến một bước. `false`: cần thêm chữ.
    fn step(&mut self, out: &mut Vec<Piece>) -> bool {
        match self.at {
            At::Name => {
                let open = FUNCTION.trim_start();
                let Some((start, end)) = self.held.find(open).and_then(|at| {
                    let start = at + open.len();
                    Some((start, start + self.held[start..].find('>')?))
                }) else {
                    return false;
                };
                let name = self.held[start..end]
                    .trim_start_matches('=')
                    .trim()
                    .to_string();
                self.spec = self.tools.specs.iter().position(|spec| spec.name == name);
                self.held.drain(..=end);
                self.at = At::Between;
                out.extend([Piece::Open(name), Piece::Args("{".into())]);
                true
            }
            At::Between => {
                let blank = self.held.len() - self.held.trim_start().len();
                self.held.drain(..blank);
                if self.held.starts_with(FUNCTION_END) {
                    self.at = At::Done;
                    out.push(Piece::Args("}".into()));
                } else if self.held.starts_with(PARAMETER) {
                    let Some(end) = self.held.find('>') else {
                        return false;
                    };
                    let name = self.held[PARAMETER.len()..end].trim();
                    let comma = if self.some { ", " } else { "" };
                    let params = self.spec.map(|at| self.tools.specs[at].params());
                    let kind = kind(params.unwrap_or(&Json::Null), name);
                    let mark = if kind == Kind::Text { "\"" } else { "" };
                    out.push(Piece::Args(format!("{comma}{}: {mark}", quote(name))));
                    self.some = true;
                    self.held.drain(..=end);
                    self.at = At::Value { kind, fresh: true };
                } else if [PARAMETER, FUNCTION_END]
                    .iter()
                    .any(|tag| tag.starts_with(&self.held))
                {
                    return false;
                } else {
                    // Chữ lạ giữa hai tham số: bỏ tới thẻ kế.
                    let first = self.held.chars().next().map_or(0, char::len_utf8);
                    let next = self.held[first..].find('<');
                    let next = next.map_or(self.held.len(), |at| first + at);
                    self.held.drain(..next);
                }
                true
            }
            At::Value { kind, fresh } => {
                if fresh {
                    if self.held.is_empty() {
                        return false;
                    }
                    if self.held.starts_with('\n') {
                        self.held.remove(0);
                    }
                    self.at = At::Value { kind, fresh: false };
                }
                if let Some(end) = self.held.find(PARAMETER_END) {
                    let value = self.held[..end]
                        .strip_suffix('\n')
                        .unwrap_or(&self.held[..end]);
                    out.push(Piece::Args(close(kind, value)));
                    self.held.drain(..end + PARAMETER_END.len());
                    self.at = At::Between;
                    return true;
                }
                if kind == Kind::Text {
                    // Phần cuối có thể là đầu của thẻ đóng.
                    let keep = (0..self.held.len())
                        .filter(|&at| self.held.is_char_boundary(at))
                        .find(|&at| {
                            let tail = &self.held[at..];
                            PARAMETER_END.starts_with(tail.strip_prefix('\n').unwrap_or(tail))
                        })
                        .unwrap_or(self.held.len());
                    if keep > 0 {
                        out.push(Piece::Args(escape_json(&self.held[..keep])));
                        self.held.drain(..keep);
                    }
                }
                false
            }
            At::Done => {
                self.held.clear();
                false
            }
        }
    }

    /// Hết lời gọi: đóng những gì model bỏ dở để tham số vẫn là JSON đúng. Trả chữ đã đọc nếu nó không phải
    /// một lời gọi.
    pub fn finish(mut self, out: &mut Vec<Piece>) -> Option<String> {
        match self.at {
            At::Name => return Some(self.held),
            At::Between => out.push(Piece::Args("}".into())),
            At::Value { kind, .. } => {
                let value = self.held.strip_suffix('\n').unwrap_or(&self.held);
                out.push(Piece::Args(close(kind, value) + "}"));
            }
            At::Done => {}
        }
        self.held.clear();
        None
    }
}

/// Phần cuối của một giá trị. Với chuỗi thì dấu mở ngoặc kép và phần đầu đã gửi rồi.
fn close(kind: Kind, value: &str) -> String {
    match kind {
        Kind::Text => escape_json(value) + "\"",
        _ => settle(kind, value),
    }
}

#[cfg(test)]
mod tests;
