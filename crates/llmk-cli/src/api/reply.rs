//! Câu trả lời theo định dạng của OpenAI, và cắt theo chuỗi dừng.

use llmk_decoder::Finish;

use super::http::Refusal;
use super::tools::Piece;
use crate::text::escape_json;

/// Phần chung của mọi đoạn trong một câu trả lời.
pub(super) struct Reply<'a> {
    pub id: String,
    pub created: u64,
    pub model: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Usage {
    pub prompt: usize,
    /// Phần của `prompt` không phải đọc lại.
    pub kept: usize,
    pub generated: usize,
}

/// `stop`: model tự kết thúc hoặc gặp chuỗi dừng. `length`: hết số token hoặc hết ngữ cảnh.
pub(super) fn finish_reason(finish: Finish, called: bool) -> &'static str {
    match finish {
        Finish::End if called => "tool_calls",
        Finish::End | Finish::Stopped => "stop",
        Finish::MaxNew | Finish::Ctx => "length",
    }
}

impl Usage {
    fn json(self) -> String {
        format!(
            r#"{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{},"prompt_tokens_details":{{"cached_tokens":{}}}}}"#,
            self.prompt,
            self.generated,
            self.prompt + self.generated,
            self.kept
        )
    }
}

/// `"tên":"giá trị",...` cho các chuỗi khác rỗng.
fn fields(list: &[(&str, &str)]) -> String {
    list.iter()
        .filter(|(_, text)| !text.is_empty())
        .map(|(name, text)| format!(r#""{name}":"{}""#, escape_json(text)))
        .collect::<Vec<_>>()
        .join(",")
}

impl Reply<'_> {
    fn open(&self, object: &str) -> String {
        format!(
            r#"{{"id":"{}","object":"{object}","created":{},"model":"{}""#,
            self.id,
            self.created,
            escape_json(self.model)
        )
    }

    /// Cả câu trả lời, khi không gửi dần.
    pub fn whole(
        &self,
        content: &str,
        reasoning: &str,
        calls: &[[String; 2]],
        finish: Finish,
        usage: Usage,
    ) -> String {
        let content = match content {
            "" if !calls.is_empty() => "null".into(),
            _ => format!(r#""{}""#, escape_json(content)),
        };
        let mut message = format!(r#""role":"assistant","content":{content}"#);
        if !reasoning.is_empty() {
            message.push(',');
            message.push_str(&fields(&[("reasoning_content", reasoning)]));
        }
        if !calls.is_empty() {
            let call = |(at, [name, args]): (usize, &[String; 2])| {
                format!("{{{}}}", self.open_call(at, name, args))
            };
            let calls: Vec<_> = calls.iter().enumerate().map(call).collect();
            message.push_str(&format!(r#","tool_calls":[{}]"#, calls.join(",")));
        }
        format!(
            r#"{},"choices":[{{"index":0,"message":{{{message}}},"logprobs":null,"finish_reason":"{}"}}],"usage":{}}}"#,
            self.open("chat.completion"),
            finish_reason(finish, !calls.is_empty()),
            usage.json()
        )
    }

    fn open_call(&self, at: usize, name: &str, args: &str) -> String {
        // `id` của câu trả lời là duy nhất, nên mã này cũng vậy.
        format!(
            r#""id":"call_{}_{at}","type":"function","function":{{"name":"{}","arguments":"{}"}}"#,
            self.id.trim_start_matches("chatcmpl-"),
            escape_json(name),
            escape_json(args)
        )
    }

    /// Một đoạn của lời gọi tool thứ `at`.
    pub fn call(&self, at: usize, piece: &Piece) -> String {
        let body = match piece {
            Piece::Open(name) => self.open_call(at, name, ""),
            Piece::Args(more) => {
                format!(r#""function":{{"arguments":"{}"}}"#, escape_json(more))
            }
        };
        self.chunk(&format!(r#""tool_calls":[{{"index":{at},{body}}}]"#), None)
    }

    fn chunk(&self, delta: &str, finish: Option<&str>) -> String {
        let finish = finish.map_or("null".into(), |f| format!(r#""{f}""#));
        format!(
            "data: {},\"choices\":[{{\"index\":0,\"delta\":{{{delta}}},\"finish_reason\":{finish}}}]}}\n\n",
            self.open("chat.completion.chunk")
        )
    }

    /// Đoạn mở đầu luồng.
    pub fn first(&self) -> String {
        self.chunk(r#""role":"assistant","content":"""#, None)
    }

    pub fn delta(&self, content: &str, reasoning: &str) -> String {
        let delta = fields(&[("reasoning_content", reasoning), ("content", content)]);
        self.chunk(&delta, None)
    }

    /// Các đoạn kết thúc luồng.
    pub fn last(&self, finish: Finish, called: bool, usage: Option<Usage>) -> String {
        let mut out = self.chunk("", Some(finish_reason(finish, called)));
        if let Some(usage) = usage {
            out.push_str(&format!(
                "data: {},\"choices\":[],\"usage\":{}}}\n\n",
                self.open("chat.completion.chunk"),
                usage.json()
            ));
        }
        out.push_str("data: [DONE]\n\n");
        out
    }
}

/// Câu trả lời của `read_ahead`: `read` token vừa đọc thêm.
pub(super) fn read_ahead(usage: Usage, read: usize) -> String {
    format!(
        r#"{{"object":"chat.read_ahead","read_tokens":{read},"usage":{}}}"#,
        usage.json()
    )
}

pub(super) fn error(refusal: &Refusal) -> String {
    let kind = if refusal.status < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    let code = refusal
        .code
        .map_or("null".into(), |code| format!(r#""{code}""#));
    format!(
        r#"{{"error":{{"message":"{}","type":"{kind}","param":null,"code":{code}}}}}"#,
        escape_json(&refusal.message)
    )
}

/// `max_model_len` là số token tối đa của một hội thoại, tên trường theo vLLM. `device` là của riêng
/// llmk, cho trang chat.
pub(super) fn models(name: &str, created: u64, ctx: u32, device: &str) -> String {
    format!(
        r#"{{"object":"list","data":[{{"id":"{}","object":"model","created":{created},"owned_by":"llmk","max_model_len":{ctx},"device":"{}"}}]}}"#,
        escape_json(name),
        escape_json(device)
    )
}

/// Giữ lại phần cuối có thể là đầu của một chuỗi dừng, tới khi biết chắc.
pub(super) struct StopText {
    stops: Vec<String>,
    held: String,
    pub hit: bool,
}

impl StopText {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            held: String::new(),
            hit: false,
        }
    }

    /// Thêm chữ mới, trả phần gửi được. Gặp chuỗi dừng thì `hit` bật, phần từ chuỗi đó bị bỏ.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit {
            return String::new();
        }
        self.held.push_str(text);
        if let Some(at) = self.stops.iter().filter_map(|s| self.held.find(s)).min() {
            self.hit = true;
            self.held.truncate(at);
            return std::mem::take(&mut self.held);
        }
        let keep = self
            .held
            .char_indices()
            .map(|(at, _)| at)
            .find(|&at| self.stops.iter().any(|s| s.starts_with(&self.held[at..])))
            .unwrap_or(self.held.len());
        let rest = self.held.split_off(keep);
        std::mem::replace(&mut self.held, rest)
    }

    /// Hết chữ mới: phần còn giữ không phải chuỗi dừng.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}
