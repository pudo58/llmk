//! Lời gọi viết bằng JSON: `{"name": "f", "arguments": {...}}` của Qwen2.5, Qwen3 và Mistral (cả danh sách trong
//! `[...]`), `{"name": "f", "parameters": {...}}` của Llama.
//!
//! Object tham số được chuyển đi dần (`Body`). JSON đúng, đúng kiểu đã khai báo thì ra nguyên văn.

use super::super::json::Json;
use super::{Kind, Piece, Tools, kind, settle};
use crate::text::escape_json;
use std::sync::Arc;

/// Theo dõi ngoặc và chuỗi của một giá trị JSON.
#[derive(Debug, Default)]
struct Scan {
    /// Ngoặc đóng còn thiếu.
    open: Vec<char>,
    quoted: bool,
    slash: bool,
}

impl Scan {
    /// `true`: ngoặc ngoài cùng vừa đóng.
    fn eat(&mut self, c: char) -> bool {
        if self.quoted {
            self.quoted = self.slash || c != '"';
            self.slash = !self.slash && c == '\\';
            return false;
        }
        match c {
            '"' => self.quoted = true,
            '{' => self.open.push('}'),
            '[' => self.open.push(']'),
            '}' | ']' => {
                self.open.pop();
                return self.open.is_empty();
            }
            _ => {}
        }
        false
    }

    /// Số byte tới hết giá trị đầu tiên của `text`.
    fn whole(text: &str) -> Option<usize> {
        let mut scan = Self::default();
        let (at, c) = text.char_indices().find(|&(_, c)| scan.eat(c))?;
        Some(at + c.len_utf8())
    }

    /// Phần cần nối để giá trị đang dở được đóng lại.
    fn rest(&self) -> String {
        let mut out = String::new();
        if self.quoted {
            out.push_str(if self.slash { "\\\"" } else { "\"" });
        }
        out.extend(self.open.iter().rev());
        out
    }
}

/// Object tham số đang đọc. Sửa bốn lỗi model nhỏ hay mắc: ký tự điều khiển để trần trong chuỗi, dấu `"` trong
/// chuỗi thiếu `\\`, số hay danh sách bị viết thành chuỗi (nhìn theo schema), và ngoặc bỏ dở.
#[derive(Debug)]
struct Body {
    /// `parameters.properties` của tool.
    params: Json,
    scan: Scan,
    /// Đã qua dấu `:` của tham số hiện tại.
    value: bool,
    /// Tên tham số ngoài cùng, cả dấu ngoặc kép.
    key: String,
    /// Chuỗi đang giữ lại để đổi kiểu, cả dấu ngoặc kép.
    word: Option<String>,
}

impl Body {
    fn new(params: Json) -> Self {
        Self {
            params,
            scan: Scan::default(),
            value: false,
            key: String::new(),
            word: None,
        }
    }

    /// Lấy chữ từ `held`, viết phần chắc chắn vào `out`. `last`: không còn chữ nào nữa. `true`: hết object.
    fn feed(&mut self, held: &mut String, last: bool, out: &mut String) -> bool {
        let text = std::mem::take(held);
        for (at, c) in text.char_indices() {
            let quoted = self.scan.quoted;
            let mut part = String::from(c);
            if quoted && c < ' ' {
                // `\` đứng trước một xuống dòng thật thì thành `\\n`: vẫn là JSON đúng.
                part = escape_json(&part);
                self.scan.slash = false;
            } else if quoted && c == '"' && !self.scan.slash {
                // Dấu đóng thật luôn đứng trước `:` (sau tên) hoặc `,`, `}`, `]` (sau giá trị).
                match text[at + 1..].trim_start().chars().next() {
                    None if !last => {
                        held.push_str(&text[at..]);
                        return false;
                    }
                    Some(next) if !self.ends(next) => part = "\\\"".into(),
                    _ => {
                        self.scan.eat(c);
                    }
                }
            } else {
                if c == '"' && !quoted {
                    self.start_string();
                }
                let ended = self.scan.eat(c);
                match c {
                    _ if quoted => {}
                    ':' | '}' | ']' => self.value = true,
                    '{' | ',' => self.value = false,
                    _ => {}
                }
                if ended {
                    out.push(c);
                    held.push_str(&text[at + 1..]);
                    return true;
                }
            }
            self.write(&part, out);
            if quoted && !self.scan.quoted {
                self.end_string(out);
            }
        }
        false
    }

    fn ends(&self, next: char) -> bool {
        if self.names() {
            next == ':'
        } else {
            matches!(next, ',' | '}' | ']')
        }
    }

    /// Chuỗi ở đây là tên tham số.
    fn names(&self) -> bool {
        !self.value && self.scan.open.last() == Some(&'}')
    }

    fn start_string(&mut self) {
        if self.scan.open.len() > 1 {
            return;
        }
        if self.names() {
            self.key.clear();
        } else if let Ok(Json::Str(name)) = Json::parse(&self.key)
            && kind(&self.params, &name) == Kind::Json
        {
            self.word = Some(String::new());
        }
    }

    fn write(&mut self, part: &str, out: &mut String) {
        if self.scan.open.len() == 1 && self.names() && !matches!(part, "{" | ",") {
            self.key.push_str(part.trim());
        }
        match &mut self.word {
            Some(word) => word.push_str(part),
            None => out.push_str(part),
        }
    }

    fn end_string(&mut self, out: &mut String) {
        if let Some(word) = self.word.take() {
            match Json::parse(&word) {
                Ok(Json::Str(text)) => out.push_str(&settle(Kind::Json, &text)),
                _ => out.push_str(&word),
            }
        }
    }

    fn rest(&mut self) -> String {
        self.word.take().unwrap_or_default() + &self.scan.rest()
    }
}

/// Phần đầu của một lời gọi, tính từ `{`.
#[derive(Debug, PartialEq, Eq)]
enum Head {
    /// Chưa đủ chữ.
    Need,
    /// Đã có tên, object tham số bắt đầu ở byte này.
    Args(String, usize),
    /// Không theo thứ tự thường gặp: đợi đủ cả object rồi đọc.
    Whole,
    /// Không phải lời gọi.
    Odd,
}

fn head(text: &str) -> Head {
    let mut name = None;
    let mut at = 1;
    let skip = |at: usize| at + text[at..].len() - text[at..].trim_start().len();
    let string = |at: usize| {
        let mut scan = Scan::default();
        let mut chars = text[at..].char_indices();
        chars
            .find(|&(_, c)| {
                scan.eat(c);
                !scan.quoted
            })
            .map(|(end, _)| at + end + 1)
    };
    loop {
        at = skip(at);
        match text[at..].chars().next() {
            None => return Head::Need,
            Some('"') => {}
            Some('}') if name.is_some() => return Head::Whole,
            Some(_) => return Head::Odd,
        }
        let Some(end) = string(at) else {
            return Head::Need;
        };
        let key = &text[at + 1..end - 1];
        at = skip(end);
        match text[at..].chars().next() {
            None => return Head::Need,
            Some(':') => at = skip(at + 1),
            Some(_) => return Head::Odd,
        }
        let first = text[at..].chars().next();
        match (key, first) {
            (_, None) => return Head::Need,
            ("arguments" | "parameters", Some('{')) if name.is_some() => {
                return Head::Args(name.unwrap_or_default(), at);
            }
            ("arguments" | "parameters" | "function", _) => return Head::Whole,
            ("name" | "type" | "id", Some('"')) => {
                let Some(end) = string(at) else {
                    return Head::Need;
                };
                if key == "name" {
                    let Ok(Json::Str(text)) = Json::parse(&text[at..end]) else {
                        return Head::Odd;
                    };
                    name = Some(text);
                }
                at = skip(end);
            }
            _ => return Head::Odd,
        }
        match text[at..].chars().next() {
            None => return Head::Need,
            Some(',') => at += 1,
            Some('}') => {}
            Some(_) => return Head::Odd,
        }
    }
}

/// Tên và tham số của một object đủ, viết theo thứ tự nào cũng được.
fn read(text: &str) -> Option<(String, String)> {
    let json = Json::parse(text).ok()?;
    let inner = json.get("function").filter(|f| f.fields().is_some());
    let call = inner.unwrap_or(&json);
    let name = call.get("name").or_else(|| call.get("function"))?.str()?;
    let args = match call.get("arguments").or_else(|| call.get("parameters")) {
        None => "{}".into(),
        Some(Json::Str(text)) => Json::parse(text)
            .ok()
            .filter(|v| v.fields().is_some())?
            .dump(),
        Some(args) => args.fields().map(|_| args.dump())?,
    };
    Some((name.into(), args))
}

#[derive(Debug)]
enum At {
    /// Trước hoặc trong phần đầu của lời gọi kế.
    Head,
    Args(Body),
    /// Sau tham số, tới ngoặc đóng của lời gọi.
    Tail(Scan),
}

/// Đọc dần các lời gọi. Mỗi mảnh kèm số thứ tự của lời gọi.
#[derive(Debug)]
pub(in crate::api) struct JsonCalls {
    tools: Arc<Tools>,
    /// Lời gọi không có thẻ mở, nên chỉ tin khi tên có trong `tools`.
    bare: bool,
    at: At,
    held: String,
    pub done: usize,
}

impl JsonCalls {
    pub fn new(tools: Arc<Tools>, bare: bool) -> Self {
        Self {
            tools,
            bare,
            at: At::Head,
            held: String::new(),
            done: 0,
        }
    }

    /// Chưa thấy lời gọi nào.
    fn unread(&self) -> bool {
        self.done == 0 && matches!(self.at, At::Head)
    }

    /// Chữ đang giữ có thể vẫn là câu trả lời thường.
    pub fn doubtful(&self) -> bool {
        self.bare && self.unread()
    }

    /// Trả chữ đã đọc khi nó không phải lời gọi.
    pub fn push(&mut self, text: &str, out: &mut Vec<(usize, Piece)>) -> Option<String> {
        self.held.push_str(text);
        while let Some(more) = self.step(out) {
            if !more {
                return Some(std::mem::take(&mut self.held));
            }
        }
        None
    }

    fn known(&self, name: &str) -> bool {
        !self.bare || self.tools.specs.iter().any(|spec| spec.name == name)
    }

    fn params(&self, name: &str) -> Json {
        let spec = self.tools.specs.iter().find(|spec| spec.name == name);
        spec.map_or(Json::Null, |spec| spec.params().clone())
    }

    /// Chữ ở đầu không phải lời gọi. Sau lời gọi đầu tiên thì bỏ chữ đó.
    fn odd(&mut self) -> Option<bool> {
        if self.done == 0 {
            return Some(false);
        }
        self.held.clear();
        None
    }

    /// `None`: cần thêm chữ. `false`: không phải lời gọi.
    fn step(&mut self, out: &mut Vec<(usize, Piece)>) -> Option<bool> {
        match &mut self.at {
            At::Head => {
                if self.done > 0 && !self.tools.many {
                    self.held.clear();
                    return None;
                }
                let start = self
                    .held
                    .find(|c: char| !c.is_whitespace() && !matches!(c, '[' | ']' | ',' | ';'))?;
                if !self.held[start..].starts_with('{') {
                    return self.odd();
                }
                match head(&self.held[start..]) {
                    Head::Need => None,
                    Head::Args(name, at) if self.known(&name) => {
                        self.held.drain(..start + at);
                        let body = Body::new(self.params(&name));
                        out.push((self.done, Piece::Open(name)));
                        self.at = At::Args(body);
                        Some(true)
                    }
                    Head::Whole => {
                        let end = start + Scan::whole(&self.held[start..])?;
                        match read(&self.held[start..end]) {
                            Some((name, mut raw)) if self.known(&name) => {
                                self.held.drain(..end);
                                let mut args = String::new();
                                Body::new(self.params(&name)).feed(&mut raw, true, &mut args);
                                out.push((self.done, Piece::Open(name)));
                                out.push((self.done, Piece::Args(args)));
                                self.done += 1;
                                Some(true)
                            }
                            _ => self.odd(),
                        }
                    }
                    Head::Args(..) | Head::Odd => self.odd(),
                }
            }
            At::Args(body) => {
                let mut args = String::new();
                let ended = body.feed(&mut self.held, false, &mut args);
                if !args.is_empty() {
                    out.push((self.done, Piece::Args(args)));
                }
                if !ended {
                    return None;
                }
                self.done += 1;
                let open = vec!['}'];
                self.at = At::Tail(Scan {
                    open,
                    ..Scan::default()
                });
                Some(true)
            }
            At::Tail(scan) => {
                let end = self.held.char_indices().find(|&(_, c)| scan.eat(c));
                self.held
                    .drain(..end.map_or(self.held.len(), |(at, _)| at + 1));
                end?;
                self.at = At::Head;
                Some(true)
            }
        }
    }

    /// Hết chữ. Trả phần đã đọc nếu nó không phải lời gọi.
    pub fn finish(&mut self, out: &mut Vec<(usize, Piece)>) -> Option<String> {
        if self.unread() {
            return Some(std::mem::take(&mut self.held));
        }
        if let At::Args(body) = &mut self.at {
            let mut args = String::new();
            body.feed(&mut self.held, true, &mut args);
            args.push_str(&body.rest());
            out.push((self.done, Piece::Args(args)));
            self.done += 1;
            self.at = At::Head;
        }
        None
    }
}

#[cfg(test)]
mod tests;
