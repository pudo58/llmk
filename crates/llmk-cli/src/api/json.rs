//! Đọc JSON của yêu cầu, và viết lại theo kiểu của `json.dumps`.

use llmk_consts::cli::api::JSON_DEPTH;

use crate::text::escape_json;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Json {
    Null,
    Bool(bool),
    /// Số nguyên vừa `f64`.
    Num(f64),
    /// Số khác, kèm cách viết gốc.
    Lit(f64, String),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut at = Reader { text, pos: 0 };
        let value = at.value(0)?;
        at.space();
        if at.pos < text.len() {
            return Err(at.wrong(llmk_env::tr!("thừa dữ liệu", "trailing data")));
        }
        Ok(value)
    }

    /// Trường `key` của object; khoá lặp thì lấy lần cuối. `null` coi như không có.
    pub fn get(&self, key: &str) -> Option<&Self> {
        let Self::Obj(fields) = self else {
            return None;
        };
        let (_, value) = fields.iter().rev().find(|(name, _)| name == key)?;
        (*value != Self::Null).then_some(value)
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            Self::Str(text) => Some(text),
            _ => None,
        }
    }

    pub fn bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn num(&self) -> Option<f64> {
        match self {
            Self::Num(n) | Self::Lit(n, _) => Some(*n),
            _ => None,
        }
    }

    /// Số nguyên không âm vừa `u32`.
    pub fn count(&self) -> Option<u32> {
        self.num()
            .filter(|n| n.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(n))
            .map(|n| n as u32)
    }

    /// Giống `json.dumps(ensure_ascii=False)` của Python, là cách template viết tool và tham số.
    pub fn dump(&self) -> String {
        let list = |items: Vec<String>| items.join(", ");
        match self {
            Self::Null => "null".into(),
            Self::Bool(value) => value.to_string(),
            Self::Num(n) => format!("{n:.0}"),
            Self::Lit(_, text) => text.clone(),
            Self::Str(text) => quote(text),
            Self::Arr(items) => format!("[{}]", list(items.iter().map(Self::dump).collect())),
            Self::Obj(fields) => {
                let field =
                    |(name, value): &(String, Self)| format!("{}: {}", quote(name), value.dump());
                format!("{{{}}}", list(fields.iter().map(field).collect()))
            }
        }
    }

    pub fn fields(&self) -> Option<&[(String, Self)]> {
        match self {
            Self::Obj(fields) => Some(fields),
            _ => None,
        }
    }

    pub fn items(&self) -> Option<&[Self]> {
        match self {
            Self::Arr(items) => Some(items),
            _ => None,
        }
    }
}

pub(super) fn quote(text: &str) -> String {
    format!("\"{}\"", escape_json(text))
}

struct Reader<'a> {
    text: &'a str,
    pos: usize,
}

impl Reader<'_> {
    fn wrong(&self, what: &str) -> String {
        llmk_env::text!(
            "JSON sai ở byte {}: {what}",
            "invalid JSON at byte {}: {what}",
            self.pos
        )
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.pos).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> bool {
        let found = self.peek() == Some(byte);
        self.pos += usize::from(found);
        found
    }

    fn value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > JSON_DEPTH {
            return Err(self.wrong(llmk_env::tr!("lồng quá sâu", "nested too deep")));
        }
        self.space();
        match self.peek() {
            Some(b'{') => self.object(depth),
            Some(b'[') => self.array(depth),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => {
                for (word, value) in [
                    ("true", Json::Bool(true)),
                    ("false", Json::Bool(false)),
                    ("null", Json::Null),
                ] {
                    if self.text[self.pos..].starts_with(word) {
                        self.pos += word.len();
                        return Ok(value);
                    }
                }
                Err(self.wrong(llmk_env::tr!("cần một giá trị", "expected a value")))
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Json, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.space();
        if self.eat(b']') {
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.space();
            if self.eat(b']') {
                return Ok(Json::Arr(items));
            }
            if !self.eat(b',') {
                return Err(self.wrong(llmk_env::tr!("cần , hoặc ]", "expected , or ]")));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Json, String> {
        self.pos += 1;
        let mut fields = Vec::new();
        self.space();
        if self.eat(b'}') {
            return Ok(Json::Obj(fields));
        }
        loop {
            self.space();
            if self.peek() != Some(b'"') {
                return Err(self.wrong(llmk_env::tr!("cần tên trường", "expected a field name")));
            }
            let name = self.string()?;
            self.space();
            if !self.eat(b':') {
                return Err(self.wrong(llmk_env::tr!("cần :", "expected :")));
            }
            fields.push((name, self.value(depth + 1)?));
            self.space();
            if self.eat(b'}') {
                return Ok(Json::Obj(fields));
            }
            if !self.eat(b',') {
                return Err(self.wrong(llmk_env::tr!("cần , hoặc }", "expected , or }")));
            }
        }
    }

    fn number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        self.eat(b'-');
        let whole = self.digits();
        let mut ok = whole == 1 || whole > 1 && self.text.as_bytes()[self.pos - whole] != b'0';
        if self.eat(b'.') {
            ok &= self.digits() > 0;
        }
        if self.eat(b'e') || self.eat(b'E') {
            let _ = self.eat(b'+') || self.eat(b'-');
            ok &= self.digits() > 0;
        }
        let text = &self.text[start..self.pos];
        let n = text
            .parse()
            .ok()
            .filter(|n: &f64| ok && n.is_finite())
            .ok_or_else(|| self.wrong(llmk_env::tr!("số không hợp lệ", "invalid number")))?;
        // Số nguyên lớn hơn 2^53 mà đi qua `f64` thì đổi chữ số cuối.
        let whole = !text.contains(['.', 'e', 'E']) && n.abs() < 9e15;
        Ok(if whole {
            Json::Num(n)
        } else {
            Json::Lit(n, text.into())
        })
    }

    fn digits(&mut self) -> usize {
        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        self.pos - start
    }

    fn string(&mut self) -> Result<String, String> {
        self.pos += 1;
        let mut out = String::new();
        loop {
            let rest = &self.text[self.pos..];
            let run = rest
                .find(|c: char| matches!(c, '"' | '\\') || c < ' ')
                .ok_or_else(|| {
                    self.wrong(llmk_env::tr!("chuỗi chưa đóng", "unterminated string"))
                })?;
            out.push_str(&rest[..run]);
            self.pos += run;
            if self.eat(b'"') {
                return Ok(out);
            }
            if !self.eat(b'\\') {
                return Err(self.wrong(llmk_env::tr!(
                    "ký tự điều khiển trong chuỗi",
                    "control character in string"
                )));
            }
            let code = self.peek().ok_or_else(|| {
                self.wrong(llmk_env::tr!("chuỗi chưa đóng", "unterminated string"))
            })?;
            out.push(match code {
                b'"' => '"',
                b'\\' => '\\',
                b'/' => '/',
                b'b' => '\x08',
                b'f' => '\x0c',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'u' => {
                    self.pos += 1;
                    out.push(self.unicode()?);
                    continue;
                }
                _ => return Err(self.wrong(llmk_env::tr!("escape không hợp lệ", "invalid escape"))),
            });
            self.pos += 1;
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let code = self
            .text
            .get(self.pos..self.pos + 4)
            .filter(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
            .ok_or_else(|| {
                self.wrong(llmk_env::tr!(
                    "\\u cần bốn chữ số hex",
                    "\\u needs four hex digits"
                ))
            })?;
        self.pos += 4;
        Ok(code)
    }

    /// Ký tự sau `\u`. Nửa cặp UTF-16 đứng lẻ thành U+FFFD: có bên gọi cắt chuỗi giữa emoji.
    fn unicode(&mut self) -> Result<char, String> {
        let high = self.hex4()?;
        if (0xd800..0xdc00).contains(&high) && self.text[self.pos..].starts_with("\\u") {
            let back = self.pos;
            self.pos += 2;
            let low = self.hex4()?;
            if (0xdc00..0xe000).contains(&low) {
                let code = 0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00);
                return Ok(char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER));
            }
            self.pos = back;
        }
        Ok(char::from_u32(high).unwrap_or(char::REPLACEMENT_CHARACTER))
    }
}
