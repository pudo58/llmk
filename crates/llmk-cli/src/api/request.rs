//! Yêu cầu `POST /v1/chat/completions` theo định dạng của OpenAI.

use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;

use llmk_consts::tok::script;
use llmk_decoder::Sampling;
use llmk_tok::{CallArg, ChatMessage, Effort, Role, Thinking, ToolCall};

use super::form::Format;
use super::http::Refusal;
use super::json::{Json, quote};
use super::tools::Tools;

#[derive(Debug)]
pub(super) struct ChatRequest {
    pub messages: Vec<Message>,
    /// `None`: theo mặc định của máy chủ.
    pub thinking: Option<Thinking>,
    /// `None`: tới khi hết ngữ cảnh.
    pub max_new: Option<u32>,
    pub stop: Vec<String>,
    pub choice: Choice,
    pub tools: Arc<Tools>,
    pub format: Option<Format>,
    pub stream: bool,
    /// Gửi số token ở đoạn cuối của luồng.
    pub usage: bool,
}

/// Cách chọn token bên gọi yêu cầu.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Choice {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub seed: Option<u64>,
    /// Không lẫn chữ viết lạ vào câu trả lời. Trường riêng của llmk.
    pub lock: bool,
}

impl Choice {
    fn read(json: &Json) -> Result<Self, Refusal> {
        let within = |name, kind, max: f64| {
            field(json, name, kind, |v| {
                v.num().filter(|n| (0.0..=max).contains(n))
            })
            .map(|n| n.map(|n| n as f32))
        };
        Ok(Self {
            temperature: within(
                "temperature",
                llmk_env::tr!("số từ 0 đến 2", "a number from 0 to 2"),
                2.0,
            )?,
            top_p: within(
                "top_p",
                llmk_env::tr!("số từ 0 đến 1", "a number from 0 to 1"),
                1.0,
            )?,
            top_k: field(
                json,
                "top_k",
                llmk_env::tr!("số nguyên không âm", "a non-negative integer"),
                Json::count,
            )?,
            seed: field(
                json,
                "seed",
                llmk_env::tr!("số nguyên", "an integer"),
                |v| {
                    v.num()
                        .filter(|n| n.fract() == 0.0)
                        .map(|n| n as i64 as u64)
                },
            )?,
            lock: field(
                json,
                "language_lock",
                llmk_env::tr!("true hoặc false", "true or false"),
                Json::bool,
            )?
            .unwrap_or(false),
        })
    }

    /// `None`: luôn lấy token điểm cao nhất, khi `temperature` là 0 hoặc bên gọi không nói gì. Thông số
    /// thiếu thì theo `model`; thiếu `seed` thì mỗi yêu cầu một seed. `used` là các nhóm chữ viết có
    /// trong hội thoại: nhóm nào đã có thì không khoá.
    pub fn sampling(&self, model: Sampling, used: u8) -> Option<Sampling> {
        // Tiếng Nhật viết bằng cả kana lẫn chữ Hán.
        let used = used
            | if used & script::KANA != 0 {
                script::HAN
            } else {
                0
            };
        let lock = if self.lock { !used } else { 0 };
        let asked = self.top_p.is_some() || self.top_k.is_some();
        let temperature = self
            .temperature
            .or_else(|| asked.then_some(model.temperature))
            .unwrap_or(0.0);
        (temperature > 0.0 || lock != 0).then(|| Sampling {
            temperature,
            top_p: self.top_p.unwrap_or(model.top_p),
            top_k: self.top_k.map_or(model.top_k, |k| k as usize),
            seed: self
                .seed
                .unwrap_or_else(|| RandomState::new().hash_one(model.seed)),
            lock,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Message {
    pub role: Role,
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<ToolCall>,
    /// Với tool: mã của lời gọi mà nó trả kết quả, và kết quả viết thành một giá trị JSON.
    id: String,
    json: String,
}

impl Message {
    pub fn system(content: String) -> Self {
        Self {
            role: Role::System,
            content,
            reasoning: String::new(),
            calls: Vec::new(),
            id: String::new(),
            json: String::new(),
        }
    }

    pub fn view(&self) -> ChatMessage<'_> {
        ChatMessage {
            role: self.role,
            content: &self.content,
            reasoning: &self.reasoning,
            calls: &self.calls,
            id: &self.id,
            json: &self.json,
        }
    }
}

fn bad(message: impl Into<String>) -> Refusal {
    Refusal::new(400, message)
}

/// Trường không bắt buộc. Có mà sai kiểu là lỗi.
fn field<T>(
    json: &Json,
    name: &str,
    kind: &str,
    read: impl FnOnce(&Json) -> Option<T>,
) -> Result<Option<T>, Refusal> {
    json.get(name)
        .map(|value| {
            read(value).ok_or_else(|| {
                bad(llmk_env::text!(
                    "{name} phải là {kind}",
                    "{name} must be {kind}"
                ))
            })
        })
        .transpose()
}

impl ChatRequest {
    /// Tham số chọn token ngoài `Choice` (như `presence_penalty`) được bỏ qua. Thứ làm sai nghĩa câu
    /// trả lời nếu bỏ qua (tool, ảnh, `n`) thì báo lỗi.
    pub fn parse(body: &[u8]) -> Result<Self, Refusal> {
        let text = std::str::from_utf8(body).map_err(|_| {
            bad(llmk_env::tr!(
                "nội dung không phải UTF-8",
                "body is not UTF-8"
            ))
        })?;
        let json = Json::parse(text).map_err(bad)?;
        if !matches!(json, Json::Obj(_)) {
            return Err(bad(llmk_env::tr!(
                "nội dung phải là một object JSON",
                "body must be a JSON object"
            )));
        }
        reject_unsupported(&json)?;
        let tools = Tools::read(&json)?;
        let list = json
            .get("messages")
            .and_then(Json::items)
            .filter(|list| !list.is_empty())
            .ok_or_else(|| {
                bad(llmk_env::tr!(
                    "messages phải là mảng có ít nhất một phần tử",
                    "messages must be an array with at least one element"
                ))
            })?;
        let mut max_new = None;
        for name in ["max_completion_tokens", "max_tokens"] {
            max_new = max_new.or(field(
                &json,
                name,
                llmk_env::tr!("số nguyên dương", "a positive integer"),
                |v| v.count().filter(|&n| n > 0),
            )?);
        }
        let stop = field(
            &json,
            "stop",
            llmk_env::tr!("chuỗi hoặc mảng chuỗi", "a string or an array of strings"),
            |v| match v {
                Json::Str(one) => Some(vec![one.clone()]),
                Json::Arr(list) => list.iter().map(|s| s.str().map(String::from)).collect(),
                _ => None,
            },
        )?;
        let usage = json
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Json::bool);
        let mut messages = list.iter().map(message).collect::<Result<Vec<_>, _>>()?;
        sort_results(&mut messages);
        let format = Format::read(&json)?;
        if let Some(format) = &format {
            format.tell(&mut messages);
        }
        Ok(Self {
            messages,
            thinking: thinking(&json)?,
            max_new,
            stop: stop
                .unwrap_or_default()
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect(),
            choice: Choice::read(&json)?,
            tools: Arc::new(tools),
            format,
            stream: field(
                &json,
                "stream",
                llmk_env::tr!("true hoặc false", "true or false"),
                Json::bool,
            )?
            .unwrap_or(false),
            usage: usage.unwrap_or(false),
        })
    }
}

fn reject_unsupported(json: &Json) -> Result<(), Refusal> {
    if json
        .get("functions")
        .and_then(Json::items)
        .is_some_and(|l| !l.is_empty())
    {
        return Err(bad(llmk_env::tr!(
            "functions đã cũ, hãy dùng tools",
            "functions is deprecated, use tools"
        )));
    }
    if field(
        json,
        "n",
        llmk_env::tr!("số nguyên dương", "a positive integer"),
        Json::count,
    )?
    .is_some_and(|n| n != 1)
    {
        return Err(bad(llmk_env::tr!(
            "chỉ hỗ trợ n = 1",
            "only n = 1 is supported"
        )));
    }
    if json.get("logprobs").and_then(Json::bool) == Some(true) {
        return Err(bad(llmk_env::tr!(
            "chưa hỗ trợ logprobs",
            "logprobs is not supported yet"
        )));
    }
    Ok(())
}

/// `reasoning_effort` của OpenAI, hoặc `enable_thinking` mà các máy chủ chạy Qwen hay dùng.
fn thinking(json: &Json) -> Result<Option<Thinking>, Refusal> {
    let switch = json
        .get("chat_template_kwargs")
        .and_then(|o| o.get("enable_thinking"))
        .or_else(|| json.get("enable_thinking"));
    let switch = switch
        .map(|v| {
            v.bool().ok_or_else(|| {
                bad(llmk_env::tr!(
                    "enable_thinking phải là true hoặc false",
                    "enable_thinking must be true or false"
                ))
            })
        })
        .transpose()?;
    if switch == Some(false) {
        return Ok(Some(Thinking::Off));
    }
    let effort = field(
        json,
        "reasoning_effort",
        llmk_env::tr!("chuỗi", "a string"),
        |v| v.str().map(String::from),
    )?;
    Ok(match effort.as_deref() {
        None => switch.map(|_| Thinking::default()),
        Some("none" | "off") => Some(Thinking::Off),
        Some("minimal" | "low") => Some(Thinking::On(Effort::Low)),
        Some("medium" | "high") => Some(Thinking::On(Effort::High)),
        Some("xhigh" | "max") => Some(Thinking::On(Effort::XHigh)),
        Some(other) => {
            return Err(bad(llmk_env::text!(
                "reasoning_effort không rõ: {other}",
                "unknown reasoning_effort: {other}"
            )));
        }
    })
}

fn message(json: &Json) -> Result<Message, Refusal> {
    let role = match json.get("role").and_then(Json::str) {
        Some("system" | "developer") => Role::System,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        Some(other) => {
            return Err(bad(llmk_env::text!(
                "chưa hỗ trợ role {other}",
                "role {other} is not supported yet"
            )));
        }
        None => {
            return Err(bad(llmk_env::tr!(
                "mỗi message cần role",
                "each message needs a role"
            )));
        }
    };
    let list = json.get("tool_calls").and_then(Json::items);
    let calls = match role {
        Role::Assistant => list.unwrap_or_default().iter().map(call).collect(),
        _ => Ok(Vec::new()),
    }?;
    let content = match json.get("content") {
        Some(content) => text(content)?,
        None if matches!(role, Role::Assistant | Role::Tool) => String::new(),
        None => {
            return Err(bad(llmk_env::tr!(
                "message của system và user cần content",
                "system and user messages need content"
            )));
        }
    };
    let reasoning = json
        .get("reasoning_content")
        .or_else(|| json.get("reasoning"))
        .and_then(Json::str)
        .unwrap_or_default();
    let (mut id, mut value) = (String::new(), String::new());
    if role == Role::Tool {
        id = text_of(json, "tool_call_id");
        value = Json::parse(&content).map_or_else(|_| quote(&content), |v| v.dump());
    }
    Ok(Message {
        role,
        content,
        reasoning: reasoning.into(),
        calls,
        id,
        json: value,
    })
}

/// Trường chuỗi, rỗng khi không có.
fn text_of(json: &Json, name: &str) -> String {
    json.get(name)
        .and_then(Json::str)
        .unwrap_or_default()
        .into()
}

/// Một phần tử của `tool_calls`. `arguments` là chuỗi JSON theo OpenAI, có bên gọi gửi thẳng object.
fn call(json: &Json) -> Result<ToolCall, Refusal> {
    let function = json.get("function");
    let name = function
        .and_then(|f| f.get("name"))
        .and_then(Json::str)
        .ok_or_else(|| {
            bad(llmk_env::tr!(
                "tool_calls cần function.name",
                "tool_calls needs function.name"
            ))
        })?;
    let parsed;
    let args = match function.and_then(|f| f.get("arguments")) {
        Some(Json::Str(text)) if text.trim().is_empty() => &[],
        Some(Json::Str(text)) => {
            parsed = Json::parse(text).ok();
            parsed.as_ref().and_then(Json::fields).ok_or_else(|| {
                bad(llmk_env::text!(
                    "arguments của lời gọi {name} phải là một object JSON",
                    "arguments of the {name} call must be a JSON object"
                ))
            })?
        }
        Some(other) => other.fields().ok_or_else(|| {
            bad(llmk_env::text!(
                "arguments của lời gọi {name} phải là một object JSON",
                "arguments of the {name} call must be a JSON object"
            ))
        })?,
        None => &[],
    };
    let arg = |(name, value): &(String, Json)| CallArg {
        name: name.clone(),
        value: value.str().map_or_else(|| value.dump(), String::from),
        word: matches!(value, Json::Bool(_) | Json::Null),
    };
    Ok(ToolCall {
        name: name.into(),
        args: args.iter().map(arg).collect(),
        json: Json::Obj(args.to_vec()).dump(),
        id: text_of(json, "id"),
    })
}

/// Xếp các kết quả tool liền nhau theo thứ tự của lời gọi, như template. Có kết quả không rõ của lời gọi nào
/// thì giữ nguyên thứ tự cả cụm.
fn sort_results(messages: &mut [Message]) {
    let mut asked: Vec<String> = Vec::new();
    for run in messages.chunk_by_mut(|a, b| a.role == Role::Tool && b.role == Role::Tool) {
        if run[0].role == Role::Assistant {
            asked = run[0].calls.iter().map(|call| call.id.clone()).collect();
        }
        if run[0].role != Role::Tool {
            continue;
        }
        let place = |m: &Message| asked.iter().position(|id| !id.is_empty() && *id == m.id);
        if run.iter().all(|m| place(m).is_some()) {
            run.sort_by_key(place);
        }
    }
}

#[cfg(test)]
mod tests;

/// Chuỗi, hoặc các phần `{"type": "text", "text": ...}` nối liền nhau.
fn text(content: &Json) -> Result<String, Refusal> {
    match content {
        Json::Str(text) => Ok(text.clone()),
        Json::Arr(parts) => parts
            .iter()
            .map(|part| match part.get("type").and_then(Json::str) {
                Some("text") => part.get("text").map_or(Some(""), Json::str).ok_or_else(|| {
                    bad(llmk_env::tr!("text phải là chuỗi", "text must be a string"))
                }),
                Some(other) => Err(bad(llmk_env::text!(
                    "chưa hỗ trợ nội dung loại {other}",
                    "content of type {other} is not supported yet"
                ))),
                None => Err(bad(llmk_env::tr!(
                    "mỗi phần của content cần type",
                    "each part of content needs a type"
                ))),
            })
            .collect(),
        _ => Err(bad(llmk_env::tr!(
            "content phải là chuỗi hoặc mảng",
            "content must be a string or an array"
        ))),
    }
}
