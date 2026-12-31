//! Khai báo tool viết bằng TypeScript, như template của gpt-oss. Khoảng trắng lạ trong các kiểu lồng nhau là của
//! template, giữ nguyên để prompt trùng từng chữ.

use llmk_consts::cli::api::TYPE_MAX;

use super::super::json::Json;

/// Một tool: chú thích, rồi dòng `type`.
pub(super) fn declare(function: &Json, name: &str) -> String {
    let word = |json: &Json, key: &str| json.get(key).and_then(Json::str).map(String::from);
    let about = word(function, "description").unwrap_or_default();
    let mut out = format!("// {about}\ntype {name} = ");
    let schema = function.get("parameters").unwrap_or(&Json::Null);
    let fields = schema.get("properties").and_then(Json::fields);
    let Some(fields) = fields.filter(|fields| !fields.is_empty()) else {
        out.push_str("() => any;\n\n");
        return out;
    };
    out.push_str("(_: {\n");
    for (name, spec) in fields {
        if let Some(about) = word(spec, "description").filter(|text| !text.is_empty()) {
            out.push_str(&format!("// {about}\n"));
        }
        out.push_str(&format!("{name}{}: {}", mark(schema, name), kind(spec)));
        // `null` cũng là một giá trị mặc định.
        let default = spec.fields().unwrap_or_default().iter();
        if let Some((_, value)) = default.rev().find(|(key, _)| key == "default") {
            let (comma, value) = match (list(spec, "enum"), list(spec, "oneOf")) {
                ([_, ..], _) => (", ", plain(value)),
                (_, [_, ..]) => ("", plain(value)),
                _ => (", ", value.dump()),
            };
            out.push_str(&format!("{comma}// default: {value}"));
        }
        out.push_str(",\n");
    }
    out + "}) => any;\n\n"
}

fn list<'a>(spec: &'a Json, key: &str) -> &'a [Json] {
    spec.get(key).and_then(Json::items).unwrap_or_default()
}

/// Chuỗi để nguyên, không có ngoặc kép.
fn plain(value: &Json) -> String {
    value.str().map_or_else(|| value.dump(), String::from)
}

/// `?` sau tên tham số không bắt buộc.
fn mark(schema: &Json, name: &str) -> &'static str {
    let must = list(schema, "required")
        .iter()
        .any(|one| one.str() == Some(name));
    if must { "" } else { "?" }
}

fn kind(spec: &Json) -> String {
    let null = if spec.get("nullable").and_then(Json::bool) == Some(true) {
        " | null"
    } else {
        ""
    };
    match spec.get("type") {
        Some(Json::Str(one)) if one == "array" => {
            let items = spec.get("items").filter(|i| i.fields() != Some(&[]));
            items.map_or("any".into(), element) + "[]" + null
        }
        Some(Json::Arr(kinds)) if !kinds.is_empty() => {
            kinds.iter().map(plain).collect::<Vec<_>>().join(" | ")
        }
        _ if !list(spec, "oneOf").is_empty() => one_of(list(spec, "oneOf")),
        Some(Json::Str(one)) => match one.as_str() {
            "string" => match list(spec, "enum") {
                [] => format!("string{null}"),
                words => {
                    let words: Vec<_> = words.iter().map(plain).collect();
                    format!("\"{}\"", words.join("\" | \""))
                }
            },
            "number" | "integer" => "number".into(),
            "boolean" => "boolean".into(),
            "object" => object(spec),
            _ => "any".into(),
        },
        _ => "any".into(),
    }
}

/// Kiểu của phần tử mảng.
fn element(items: &Json) -> String {
    match items.get("type").and_then(Json::str) {
        Some("string") => "string".into(),
        Some("number" | "integer") => "number".into(),
        Some("boolean") => "boolean".into(),
        _ => {
            let kind = kind(items);
            if kind == "object | object" || kind.chars().count() > TYPE_MAX {
                "any".into()
            } else {
                kind
            }
        }
    }
}

/// Template định viết `any` khi có object trong các lựa chọn, nhưng biến nó dùng không ra khỏi vòng lặp.
fn one_of(variants: &[Json]) -> String {
    let each = variants.iter().map(|variant| {
        let mut out = kind(variant);
        if let Some(about) = variant.get("description").and_then(Json::str)
            && !about.is_empty()
        {
            out.push_str(&format!("// {about}"));
        }
        if let Some(value) = variant.get("default") {
            out.push_str(&format!("{}// default: {}", " ".repeat(20), value.dump()));
        }
        out
    });
    each.collect::<Vec<_>>().join(" | \n")
}

fn object(spec: &Json) -> String {
    let fields = spec.get("properties").and_then(Json::fields);
    let Some(fields) = fields.filter(|fields| !fields.is_empty()) else {
        return "object".into();
    };
    let field = |(name, inner): &(String, Json)| {
        let gap = " ".repeat(16);
        format!("{name}{}: \n{gap}{}", mark(spec, name), kind(inner))
    };
    let fields: Vec<_> = fields.iter().map(field).collect();
    format!("{{\n{}}}", fields.join(", "))
}
