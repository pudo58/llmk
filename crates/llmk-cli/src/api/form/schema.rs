//! JSON Schema thành văn phạm. JSON ra viết như `json.dumps`: một dòng, `", "` và `": "`.
//!
//! Các ràng buộc không ép được mà vẫn cho JSON đúng kiểu (`pattern`, `format`, `minimum`...) thì bỏ qua.
//! Thứ làm đổi hẳn dạng của giá trị (`not`, `patternProperties`...) thì báo lỗi, hoặc khi `lax` thì nhận mọi
//! JSON ở chỗ đó.

use std::collections::HashMap;

use llmk_consts::cli::form::{DIGITS, NODES_MAX, ODD};

use super::super::json::{Json, quote};
use super::grammar::{Fields, Grammar, Id, Node, fits};

pub(super) struct Schemas<'a> {
    pub grammar: &'a mut Grammar,
    /// Schema gốc, nơi `$ref` trỏ tới.
    root: &'a Json,
    /// Không hiểu thì nhận mọi JSON thay vì báo lỗi.
    lax: bool,
    /// Trường của object phải theo thứ tự khai báo.
    ordered: bool,
    /// Dấu cách sau `,` và `:` có hay không đều được.
    loose: bool,
    refs: HashMap<String, Id>,
    any: Option<Id>,
}

fn count(schema: &Json, name: &str) -> Result<Option<u64>, String> {
    let Some(value) = schema.get(name) else {
        return Ok(None);
    };
    let n = value.count().ok_or_else(|| {
        llmk_env::text!(
            "{name} phải là số nguyên không âm",
            "{name} must be a non-negative integer"
        )
    })?;
    Ok(Some(n.into()))
}

fn range(schema: &Json, least: &str, most: &str) -> Result<(u64, u64), String> {
    let min = count(schema, least)?.unwrap_or(0);
    let max = count(schema, most)?.unwrap_or(u64::MAX);
    if min > max {
        return Err(llmk_env::text!(
            "{least} lớn hơn {most}",
            "{least} is greater than {most}"
        ));
    }
    Ok((min, max))
}

impl<'a> Schemas<'a> {
    /// Chặt: mọi object theo thứ tự khai báo, gặp thứ không ép được thì báo lỗi.
    pub fn strict(grammar: &'a mut Grammar, root: &'a Json) -> Self {
        Self {
            grammar,
            root,
            lax: false,
            ordered: true,
            loose: false,
            refs: HashMap::new(),
            any: None,
        }
    }

    /// Cho tham số tool: model tự chọn thứ tự trường.
    pub fn lax(grammar: &'a mut Grammar, root: &'a Json) -> Self {
        Self {
            lax: true,
            ordered: false,
            ..Self::strict(grammar, root)
        }
    }

    pub fn loose(mut self) -> Self {
        self.loose = true;
        self
    }

    /// `text` rồi một dấu cách.
    fn spaced(&mut self, text: &str) -> Id {
        if !self.loose {
            return self.text(&format!("{text} "));
        }
        let head = self.text(text);
        let gap = ["", " "].map(|gap| self.text(gap));
        let gap = self.alt(gap.into());
        self.seq(vec![head, gap])
    }

    pub fn seq(&mut self, list: Vec<Id>) -> Id {
        self.grammar.add(Node::Seq(list))
    }

    pub fn alt(&mut self, list: Vec<Id>) -> Id {
        self.grammar.add(Node::Alt(list))
    }

    pub fn text(&mut self, text: &str) -> Id {
        self.grammar.text(text)
    }

    pub fn value(&mut self, schema: &Json) -> Result<Id, String> {
        if self.grammar.len() > NODES_MAX {
            return Err(llmk_env::tr!("schema quá lớn", "schema too large").into());
        }
        match self.exact(schema) {
            Err(_) if self.lax => Ok(self.anything()),
            done => done,
        }
    }

    fn exact(&mut self, schema: &Json) -> Result<Id, String> {
        let fields = match schema {
            Json::Bool(true) => return Ok(self.anything()),
            Json::Obj(fields) => fields,
            _ => {
                return Err(llmk_env::tr!(
                    "mỗi schema phải là một object hoặc true",
                    "each schema must be an object or true"
                )
                .into());
            }
        };
        if let Some(name) = ODD.iter().find(|name| schema.get(name).is_some()) {
            return Err(llmk_env::text!(
                "chưa hỗ trợ {name} trong schema",
                "{name} is not supported in a schema yet"
            ));
        }
        if let Some(path) = schema.get("$ref") {
            return self.reference(path);
        }
        if let Some((_, value)) = fields.iter().find(|(name, _)| name == "const") {
            return Ok(self.text(&value.dump()));
        }
        if let Some(list) = schema.get("enum") {
            let list = list
                .items()
                .filter(|list| !list.is_empty())
                .ok_or(llmk_env::tr!(
                    "enum phải là mảng có phần tử",
                    "enum must be a non-empty array"
                ))?;
            let list = list.iter().map(|v| self.text(&v.dump())).collect();
            return Ok(self.alt(list));
        }
        if let Some(list) = schema.get("allOf").and_then(Json::items) {
            return match list {
                [one] => self.value(one),
                _ => Err(llmk_env::tr!(
                    "allOf chỉ nhận đúng một phần tử",
                    "allOf takes exactly one element"
                )
                .into()),
            };
        }
        if let Some(list) = schema.get("anyOf").or_else(|| schema.get("oneOf")) {
            if schema.get("properties").is_some() {
                return Err(llmk_env::tr!(
                    "chưa hỗ trợ anyOf đứng cạnh properties",
                    "anyOf alongside properties is not supported yet"
                )
                .into());
            }
            let list = list
                .items()
                .filter(|list| !list.is_empty())
                .ok_or(llmk_env::tr!(
                    "anyOf phải là mảng có phần tử",
                    "anyOf must be a non-empty array"
                ))?;
            let list = list
                .iter()
                .map(|one| self.value(one))
                .collect::<Result<_, _>>()?;
            return Ok(self.alt(list));
        }
        match schema.get("type") {
            Some(Json::Str(kind)) => self.typed(kind, schema),
            Some(Json::Arr(kinds)) if !kinds.is_empty() => {
                let kinds = kinds
                    .iter()
                    .map(|kind| self.typed(kind.str().unwrap_or_default(), schema))
                    .collect::<Result<_, _>>()?;
                Ok(self.alt(kinds))
            }
            Some(_) => Err(llmk_env::tr!(
                "type phải là chuỗi hoặc mảng chuỗi",
                "type must be a string or an array of strings"
            )
            .into()),
            None => match guess(schema) {
                Some(kind) => self.typed(kind, schema),
                None => Ok(self.anything()),
            },
        }
    }

    /// `$ref` trong cùng schema: `#`, `#/$defs/tên`, `#/properties/...`.
    fn reference(&mut self, path: &Json) -> Result<Id, String> {
        let path = path
            .str()
            .ok_or(llmk_env::tr!("$ref phải là chuỗi", "$ref must be a string"))?;
        if let Some(&id) = self.refs.get(path) {
            return Ok(id);
        }
        let missing = || {
            llmk_env::text!(
                "không tìm thấy {path} trong schema",
                "{path} not found in the schema"
            )
        };
        let mut target = self.root;
        for part in path.strip_prefix('#').ok_or_else(missing)?.split('/') {
            if part.is_empty() {
                continue;
            }
            let part = part.replace("~1", "/").replace("~0", "~");
            target = match target.items() {
                Some(list) => part.parse().ok().and_then(|i: usize| list.get(i)),
                None => target.get(&part),
            }
            .ok_or_else(missing)?;
        }
        let id = self.grammar.later();
        self.refs.insert(path.into(), id);
        let found = self.value(target)?;
        self.grammar.fill(id, found);
        Ok(id)
    }

    fn typed(&mut self, kind: &str, schema: &Json) -> Result<Id, String> {
        match kind {
            "object" => self.object(schema),
            "array" => self.array(schema),
            "string" => {
                let (min, max) = range(schema, "minLength", "maxLength")?;
                Ok(self.string(min, max))
            }
            "integer" | "number" => {
                let floor = ["minimum", "exclusiveMinimum"]
                    .iter()
                    .filter_map(|name| schema.get(name).and_then(Json::num))
                    .fold(f64::NEG_INFINITY, f64::max);
                Ok(self.number(kind == "number", floor < 0.0))
            }
            "boolean" => {
                let words = ["true", "false"].map(|word| self.text(word));
                Ok(self.alt(words.into()))
            }
            "null" => Ok(self.text("null")),
            other => Err(llmk_env::text!(
                "type không rõ: {other}",
                "unknown type: {other}"
            )),
        }
    }

    pub fn string(&mut self, min: u64, max: u64) -> Id {
        let open = self.text("\"");
        let body = self.grammar.add(Node::Chars { min, max });
        self.seq(vec![open, body])
    }

    fn digits(&mut self, min: u64, max: u64) -> Id {
        let body = self.grammar.class(b"0123456789");
        let sep = self.text("");
        self.grammar.add(Node::Repeat {
            body,
            sep,
            min,
            max,
        })
    }

    fn number(&mut self, real: bool, minus: bool) -> Id {
        let none = self.text("");
        let zero = self.text("0");
        let first = self.grammar.class(b"123456789");
        let more = self.digits(0, DIGITS[0] - 1);
        let whole = self.seq(vec![first, more]);
        let whole = self.alt(vec![zero, whole]);
        let mut parts = Vec::new();
        if minus {
            let sign = self.text("-");
            parts.push(self.alt(vec![none, sign]));
        }
        parts.push(whole);
        if real {
            let dot = self.text(".");
            let after = self.digits(1, DIGITS[1]);
            let after = self.seq(vec![dot, after]);
            parts.push(self.alt(vec![none, after]));
            let mark = self.grammar.class(b"eE");
            let sign = self.grammar.class(b"+-");
            let sign = self.alt(vec![none, sign]);
            let power = self.digits(1, DIGITS[2]);
            let power = self.seq(vec![mark, sign, power]);
            parts.push(self.alt(vec![none, power]));
        }
        self.seq(parts)
    }

    fn array(&mut self, schema: &Json) -> Result<Id, String> {
        let (min, max) = range(schema, "minItems", "maxItems")?;
        let body = match schema.get("items") {
            Some(items) => self.value(items)?,
            None => self.anything(),
        };
        Ok(self.list(body, min, max))
    }

    fn list(&mut self, body: Id, min: u64, max: u64) -> Id {
        let [open, close] = ["[", "]"].map(|text| self.text(text));
        let sep = self.spaced(",");
        let items = self.grammar.add(Node::Repeat {
            body,
            sep,
            min,
            max,
        });
        self.seq(vec![open, items, close])
    }

    /// Tên các trường bắt buộc của `schema`.
    pub fn required(schema: &Json) -> Vec<&str> {
        let list = schema.get("required").and_then(Json::items);
        list.unwrap_or_default()
            .iter()
            .filter_map(Json::str)
            .collect()
    }

    fn object(&mut self, schema: &Json) -> Result<Id, String> {
        let declared = schema.get("properties").and_then(Json::fields);
        let required = Self::required(schema);
        let mut items = Vec::new();
        for (name, value) in declared.unwrap_or_default() {
            let value = self.value(value)?;
            items.push((self.field(name, value), required.contains(&name.as_str())));
        }
        // Bắt buộc mà không khai báo: nhận mọi giá trị.
        for name in &required {
            if !declared
                .unwrap_or_default()
                .iter()
                .any(|(known, _)| known == name)
            {
                let value = self.anything();
                items.push((self.field(name, value), true));
            }
        }
        if !fits(items.len()) {
            return Err(
                llmk_env::tr!("object có quá nhiều trường", "object has too many fields").into(),
            );
        }
        let extra = match schema.get("additionalProperties") {
            Some(Json::Bool(false)) => None,
            Some(other) => Some(self.value(other)?),
            // Có khai báo trường mà không nói gì thêm thì chỉ viết các trường đó.
            None => items.is_empty().then(|| self.anything()),
        };
        Ok(self.fields(items, extra))
    }

    fn field(&mut self, name: &str, value: Id) -> Id {
        let head = self.spaced(&format!("{}:", quote(name)));
        self.seq(vec![head, value])
    }

    fn fields(&mut self, items: Vec<(Id, bool)>, extra: Option<Id>) -> Id {
        let extra = extra.map(|value| {
            let (name, colon) = (self.string(1, u64::MAX), self.spaced(":"));
            self.seq(vec![name, colon, value])
        });
        let [open, close] = ["{", "}"].map(|text| self.text(text));
        let sep = self.spaced(",");
        let body = self.grammar.add(Node::Fields(Fields {
            items,
            extra,
            sep,
            ordered: self.ordered,
        }));
        self.seq(vec![open, body, close])
    }

    /// Object bất kỳ, cho `json_object`.
    pub fn any_object(&mut self) -> Id {
        let value = self.anything();
        self.fields(Vec::new(), Some(value))
    }

    /// Một giá trị JSON bất kỳ.
    pub fn anything(&mut self) -> Id {
        if let Some(id) = self.any {
            return id;
        }
        let id = self.grammar.later();
        self.any = Some(id);
        let mut all = vec![
            self.any_object(),
            self.list(id, 0, u64::MAX),
            self.string(0, u64::MAX),
            self.number(true, true),
        ];
        all.extend(["true", "false", "null"].map(|word| self.text(word)));
        let all = self.alt(all);
        self.grammar.fill(id, all);
        id
    }
}

/// Kiểu của schema không ghi `type`, đoán theo các từ khoá riêng của từng kiểu.
fn guess(schema: &Json) -> Option<&'static str> {
    let has = |names: &[&str]| names.iter().any(|name| schema.get(name).is_some());
    if has(&["properties", "required", "additionalProperties"]) {
        Some("object")
    } else if has(&["items", "minItems", "maxItems"]) {
        Some("array")
    } else if has(&["minLength", "maxLength", "pattern"]) {
        Some("string")
    } else if has(&["minimum", "maximum", "multipleOf"]) {
        Some("number")
    } else {
        None
    }
}
