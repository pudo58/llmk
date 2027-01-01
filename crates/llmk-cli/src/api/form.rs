//! Khuôn của câu trả lời: `response_format` và lời gọi tool.
//!
//! `Form` đi theo từng token model viết. Khi đang ở phần có khuôn, nó cho decoder biết token nào hợp lệ và
//! đoạn nào bắt buộc phải viết kế tiếp (decoder viết thẳng, khỏi hỏi model). Phần suy nghĩ và chữ thường
//! ngoài lời gọi tool thì tự do.

use llmk_consts::cli::form::AHEAD_BYTES;
use llmk_consts::tok::{BYTE, NORMAL};
use llmk_decoder::Mold;
use llmk_tok::{CallShape, EncodeOptions, Role, Tokenizer, TurnFormat};

use super::http::Refusal;
use super::json::Json;
use super::request::Message;
use super::tools::Tools;

mod call;
mod grammar;
mod schema;
#[cfg(test)]
mod tests;
mod turns;

use grammar::{Grammar, Id, Node, State};
use schema::Schemas;
use turns::Turns;

/// `response_format` khác `text`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Format {
    /// `None`: object JSON bất kỳ.
    schema: Option<Json>,
}

fn bad(message: impl Into<String>) -> Refusal {
    Refusal::new(400, message)
}

impl Format {
    /// Báo lỗi ngay khi schema có thứ không ép được.
    pub fn read(json: &Json) -> Result<Option<Self>, Refusal> {
        let Some(format) = json.get("response_format") else {
            return Ok(None);
        };
        let schema = match format.get("type").and_then(Json::str) {
            Some("text") => return Ok(None),
            Some("json_object") => format.get("schema"),
            Some("json_schema") => {
                let inner = format.get("json_schema").and_then(|f| f.get("schema"));
                Some(inner.or_else(|| format.get("schema")).ok_or_else(|| {
                    bad(llmk_env::tr!(
                        "response_format thiếu json_schema.schema",
                        "response_format is missing json_schema.schema"
                    ))
                })?)
            }
            _ => {
                return Err(bad(llmk_env::tr!(
                    "response_format.type phải là text, json_object hoặc json_schema",
                    "response_format.type must be text, json_object or json_schema"
                )));
            }
        };
        let format = Self {
            schema: schema.cloned(),
        };
        format.build(&mut Grammar::default()).map_err(bad)?;
        Ok(Some(format))
    }

    fn build(&self, grammar: &mut Grammar) -> Result<Id, String> {
        match &self.schema {
            Some(schema) => {
                let id = Schemas::strict(grammar, schema).value(schema)?;
                if !grammar.start(id).alive() {
                    return Err(llmk_env::tr!(
                        "không giá trị nào hợp với schema",
                        "no value can match the schema"
                    )
                    .into());
                }
                Ok(id)
            }
            None => Ok(Schemas::strict(grammar, &Json::Null).any_object()),
        }
    }

    /// Cho model biết khuôn: ép dạng thôi thì model không thấy mô tả các trường, và chọn token kém khi thứ nó
    /// định viết (khối mã, JSON nhiều dòng) bị chặn.
    pub fn tell(&self, messages: &mut Vec<Message>) {
        let what = "Write your final answer as JSON on a single line, without a code fence";
        let note = match &self.schema {
            Some(schema) => format!("{what}, following this JSON Schema:\n{}", schema.dump()),
            None => format!("{what}."),
        };
        match messages.first_mut().filter(|m| m.role == Role::System) {
            Some(first) => {
                first.content.push_str("\n\n");
                first.content.push_str(&note);
            }
            None => messages.insert(0, Message::system(note)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Phase {
    /// Model đang nghĩ. Thẻ lời gọi trong đó không tính.
    Thinking,
    /// Chữ thường, tới khi gặp thẻ mở lời gọi.
    Free,
    /// Đầu một lượt của gpt-oss, tới `<|message|>`. Mỗi token điều khiển là một dấu cách.
    Head(String),
    /// Câu trả lời theo `response_format`, và số byte đã viết.
    Answer(State, usize),
    Call(State),
    /// Câu trả lời đã trọn. `true`: còn thiếu token kết thúc.
    Done(bool),
}

#[derive(Debug)]
struct Calls {
    open: u32,
    close: u32,
    start: State,
}

#[derive(Debug)]
pub(super) struct Form<'a> {
    tok: &'a Tokenizer,
    grammar: Grammar,
    phase: Phase,
    think_end: Option<u32>,
    answer: Option<State>,
    /// Số byte ngăn giữa phần suy nghĩ và câu trả lời.
    lead: usize,
    calls: Option<Calls>,
    /// Thay cho `calls` khi câu trả lời chia lượt.
    turns: Option<Turns>,
}

impl<'a> Form<'a> {
    /// `thinks`: token đóng phần suy nghĩ và phần ngăn sau nó, khi model sẽ nghĩ trước. `None` khi yêu cầu
    /// không có gì phải ép.
    pub fn new(
        tok: &'a Tokenizer,
        format: Option<&Format>,
        tools: &Tools,
        shape: Option<CallShape>,
        thinks: Option<(u32, &str)>,
    ) -> Result<Option<Self>, Refusal> {
        let mut grammar = Grammar::default();
        let mut lead = 0;
        let answer = match format {
            None => None,
            Some(_) if shape.is_some_and(|shape| shape.bare) => {
                return Err(bad(llmk_env::tr!(
                    "model này không dùng tools cùng response_format được",
                    "this model cannot use tools together with response_format"
                )));
            }
            Some(format) => {
                let body = format.build(&mut grammar).map_err(bad)?;
                let gap = thinks.map_or("", |(_, gap)| gap);
                lead = gap.len();
                let mut gaps = vec![grammar.text(gap)];
                // Token đầu của SentencePiece mang theo một dấu cách.
                let space = llmk_tok::answer_lead(tok);
                if !space.is_empty() {
                    gaps.push(grammar.text(space));
                }
                let gap = grammar.add(Node::Alt(gaps));
                let root = grammar.add(Node::Seq(vec![gap, body]));
                Some(grammar.start(root))
            }
        };
        let marks = tok.turn_marks().map_err(|err| bad(err.to_string()))?;
        let turns = marks
            .filter(|_| shape.is_some() || thinks.is_some())
            .map(|marks| Turns::new(&mut grammar, marks, tools, answer.is_some()));
        let calls = shape.filter(|shape| !shape.turns).and_then(|shape| {
            let root = call::calls(&mut grammar, &tools.specs, shape.json)?;
            Some(Calls {
                open: shape.open,
                close: shape.close?,
                start: grammar.start(root),
            })
        });
        if answer.is_none() && calls.is_none() && shape.is_none_or(|shape| !shape.turns) {
            return Ok(None);
        }
        let mut form = Self {
            tok,
            grammar,
            phase: Phase::Thinking,
            think_end: thinks.map(|(id, _)| id),
            answer,
            lead,
            calls,
            turns,
        };
        if thinks.is_none() {
            form.begin();
        }
        Ok(Some(form))
    }

    /// Bắt đầu phần không phải suy nghĩ.
    fn begin(&mut self) {
        self.phase = match &self.answer {
            // Model còn phải mở lượt và chọn kênh.
            _ if self.turns.is_some() => Phase::Head(String::new()),
            Some(start) => Phase::Answer(start.clone(), 0),
            None => Phase::Free,
        };
    }

    /// Byte của một token chữ. `None`: token đặc biệt.
    fn piece(&self, id: u32) -> Option<&'a [u8]> {
        let kind = self.tok.token_type(id).ok()?;
        let bytes = self.tok.piece(id).ok()?;
        (matches!(kind, NORMAL | BYTE) && !bytes.is_empty()).then_some(bytes)
    }

    /// Token của `bytes`, bỏ phần cuối có thể dính với chữ đứng sau (`true` sau dấu cách là một token). Cách tách
    /// phải như khi model tự viết: tách lạ thì model viết tiếp kém hẳn.
    fn settled(&self, bytes: &[u8], next: Option<&[String]>) -> Vec<u32> {
        let whole = bytes.utf8_chunks().next();
        let text = whole.map_or("", |chunk| chunk.valid());
        let encode = |text: &str| {
            let ids = self.tok.encode(text, EncodeOptions::default());
            ids.unwrap_or_default()
        };
        let mut ids = encode(text);
        if next.is_none() {
            ids.pop();
        }
        for more in next.unwrap_or_default() {
            let other = encode(&format!("{text}{more}"));
            let same = ids.iter().zip(&other).take_while(|(a, b)| a == b);
            ids.truncate(same.count());
        }
        ids
    }

    fn opens(&self, id: u32) -> bool {
        self.calls.as_ref().is_some_and(|calls| calls.open == id)
    }

    /// Token đóng lời gọi đang viết.
    fn close(&self) -> Option<u32> {
        let turn = self.turns.as_ref().map(|turns| turns.marks.call);
        turn.or(self.calls.as_ref().map(|calls| calls.close))
    }

    /// Trạng thái sau `id`, `None` khi `id` sai khuôn.
    fn after(&self, id: u32) -> Option<Phase> {
        let next = |state: &State| {
            let state = self.grammar.feed(state, self.piece(id)?);
            state.alive().then_some(state)
        };
        match &self.phase {
            Phase::Answer(_, seen) if self.opens(id) => {
                let start = self.calls.as_ref()?.start.clone();
                (*seen == self.lead).then_some(Phase::Call(start))
            }
            Phase::Answer(state, _) if self.tok.is_end(id) => {
                state.complete().then_some(Phase::Done(false))
            }
            Phase::Answer(state, seen) => {
                let state = next(state)?;
                if state.closed() {
                    return Some(Phase::Done(true));
                }
                Some(Phase::Answer(state, seen + self.piece(id)?.len()))
            }
            Phase::Head(head) => {
                let turns = self.turns.as_ref()?;
                turns.head(head, id, self.piece(id), self.answer.as_ref())
            }
            Phase::Free if self.turns.as_ref().is_some_and(|t| t.marks.start == id) => {
                Some(Phase::Head(String::new()))
            }
            Phase::Call(state) if self.close() == Some(id) => {
                state.complete().then_some(Phase::Free)
            }
            Phase::Call(state) => next(state).map(Phase::Call),
            Phase::Thinking | Phase::Free | Phase::Done(_) => Some(self.phase.clone()),
        }
    }
}

impl Mold for Form<'_> {
    fn binds(&self) -> bool {
        match (&self.phase, &self.turns) {
            (Phase::Head(head), Some(turns)) => turns.binds(head),
            (phase, _) => matches!(phase, Phase::Answer(..) | Phase::Call(_)),
        }
    }

    fn allows(&self, id: u32) -> bool {
        self.after(id).is_some()
    }

    fn take(&mut self, id: u32) {
        match self.phase {
            Phase::Thinking if self.think_end == Some(id) => self.begin(),
            Phase::Free if self.opens(id) => {
                if let Some(calls) = &self.calls {
                    self.phase = Phase::Call(calls.start.clone());
                }
            }
            // Chữ do bên gọi viết sẵn mà lệch khuôn: thôi ép, đừng chặn model.
            _ => self.phase = self.after(id).unwrap_or(Phase::Free),
        }
    }

    fn must(&self, most: usize) -> Vec<u32> {
        let (Phase::Answer(state, _) | Phase::Call(state)) = &self.phase else {
            return Vec::new();
        };
        // Đầu câu trả lời còn được gọi tool. SentencePiece mã hoá một đoạn giữa câu khác với cả câu.
        let open = matches!(&self.phase, Phase::Answer(_, seen) if *seen == self.lead);
        if open && self.calls.is_some() || !llmk_tok::answer_lead(self.tok).is_empty() {
            return Vec::new();
        }
        let (bytes, end) = self.grammar.forced(state, AHEAD_BYTES);
        let mut ids = self.settled(&bytes, self.grammar.samples(&end).as_deref());
        if end.closed()
            && let (Phase::Call(_), Some(close)) = (&self.phase, self.close())
        {
            ids.push(close);
        }
        ids.truncate(most);
        ids
    }

    fn end(&self) -> Option<u32> {
        (self.phase == Phase::Done(true)).then(|| self.tok.eos_id())
    }
}
