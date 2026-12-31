//! Văn phạm của một lời gọi tool, phần giữa hai thẻ `<tool_call>`.
//!
//! Tên tool và tên tham số phải có trong khai báo, tham số bắt buộc phải đủ, giá trị không phải chuỗi phải
//! là JSON đúng kiểu. Thứ tự tham số do model chọn.

use llmk_consts::tok::chat::{FUNCTION, FUNCTION_END, PARAMETER, PARAMETER_END};

use super::super::json::{Json, quote};
use super::super::tools::{Kind, Spec, kind};
use super::grammar::{Fields, Grammar, Id, Node, fits};
use super::schema::Schemas;

/// `json`: model viết lời gọi bằng JSON, không thì bằng thẻ. `None` khi có tool không ép được.
pub(super) fn calls(grammar: &mut Grammar, specs: &[Spec], json: bool) -> Option<Id> {
    let each = specs
        .iter()
        .map(|spec| {
            let mut to = Schemas::lax(grammar, &spec.schema);
            if json {
                written(&mut to, spec)
            } else {
                tagged(&mut to, spec)
            }
        })
        .collect::<Option<Vec<_>>>()?;
    let each = grammar.add(Node::Alt(each));
    let [head, tail] = if json {
        ["\n{\"name\": ".to_string(), "}\n".into()]
    } else {
        [format!("{FUNCTION}="), format!("{FUNCTION_END}\n")]
    }
    .map(|text| grammar.text(&text));
    Some(grammar.add(Node::Seq(vec![head, each, tail])))
}

fn written(to: &mut Schemas<'_>, spec: &Spec) -> Option<Id> {
    let head = to.text(&format!("{}, \"arguments\": ", quote(&spec.name)));
    let args = args(to, spec)?;
    Some(to.seq(vec![head, args]))
}

/// Object tham số viết bằng JSON.
fn args(to: &mut Schemas<'_>, spec: &Spec) -> Option<Id> {
    match &spec.schema {
        // Tool không khai báo tham số vẫn phải nhận một object.
        Json::Null => Some(to.any_object()),
        schema => to.value(schema).ok(),
    }
}

/// Chỉ phần tham số, cho model viết tên tool ở chỗ khác. gpt-oss hay viết JSON không có dấu cách.
pub(super) fn arguments(grammar: &mut Grammar, spec: &Spec) -> Option<Id> {
    args(&mut Schemas::lax(grammar, &spec.schema).loose(), spec)
}

fn tagged(to: &mut Schemas<'_>, spec: &Spec) -> Option<Id> {
    let known = spec.params().fields().unwrap_or_default();
    let required = Schemas::required(&spec.schema);
    // `required` nhắc một tên không khai báo: schema lạ, đừng ép.
    if !fits(known.len())
        || required
            .iter()
            .any(|name| !known.iter().any(|(k, _)| k == name))
    {
        return None;
    }
    let mut items = Vec::new();
    for (name, schema) in known {
        let head = to.text(&format!("{PARAMETER}{name}>\n"));
        let value = match kind(spec.params(), name) {
            Kind::Json => json_value(to, schema),
            Kind::Text | Kind::TextOrNull => text_value(to, schema),
        };
        let item = to.seq(vec![head, value]);
        items.push((item, required.contains(&name.as_str())));
    }
    let open = match spec.schema.get("additionalProperties") {
        Some(Json::Bool(false)) => false,
        Some(_) => true,
        None => known.is_empty(),
    };
    let extra = open.then(|| {
        let head = to.text(PARAMETER);
        let name = to.grammar.add(Node::Until(b">".into()));
        let value = free(to);
        to.seq(vec![head, name, value])
    });
    let name = to.text(&format!("{}>\n", spec.name));
    let sep = to.text("");
    let body = to.grammar.add(Node::Fields(Fields {
        items,
        extra,
        sep,
        ordered: false,
    }));
    Some(to.seq(vec![name, body]))
}

fn free(to: &mut Schemas<'_>) -> Id {
    let body = to
        .grammar
        .add(Node::Until(PARAMETER_END.as_bytes().to_vec()));
    let end = to.text("\n");
    to.seq(vec![body, end])
}

/// Chuỗi viết nguyên văn. Có `enum` toàn chuỗi thì phải là một trong số đó.
fn text_value(to: &mut Schemas<'_>, schema: &Json) -> Id {
    let words = schema.get("enum").and_then(Json::items).unwrap_or_default();
    let words: Option<Vec<_>> = words.iter().map(Json::str).collect();
    match words {
        Some(words) if !words.is_empty() => {
            let words = words.iter().map(|word| to.text(word)).collect();
            let word = to.alt(words);
            let end = to.text(&format!("\n{PARAMETER_END}\n"));
            to.seq(vec![word, end])
        }
        _ => free(to),
    }
}

/// Giá trị khác chuỗi. Qwen3.5 viết `True`, `False`, `None` như Python.
fn json_value(to: &mut Schemas<'_>, schema: &Json) -> Id {
    let value = match to.value(schema) {
        Ok(id) => id,
        Err(_) => to.anything(),
    };
    let kinds = |name: &str| match schema.get("type") {
        Some(Json::Str(one)) => one == name,
        Some(Json::Arr(list)) => list.iter().any(|kind| kind.str() == Some(name)),
        _ => false,
    };
    let mut all = vec![value];
    if kinds("boolean") && schema.get("enum").is_none() {
        all.extend(["True", "False"].map(|word| to.text(word)));
    }
    if kinds("null") {
        all.push(to.text("None"));
    }
    let value = to.alt(all);
    let end = to.text(&format!("\n{PARAMETER_END}\n"));
    to.seq(vec![value, end])
}
