use super::*;

const TOOLS: &str = r#"{"tools":[{"type":"function","function":{"name":"giờ"}},{"type":"function","function":{"name":"mưa","parameters":{"properties":{"số":{"type":"integer"},"ds":{"type":["array","null"]},"chữ":{"type":"string"}}}}}]}"#;

/// Các lời gọi `[tên, tham số]`, chữ không phải lời gọi, và số lời gọi đã đếm.
type Got = (Vec<[String; 2]>, Option<String>, usize);

fn run(text: &str, step: usize, bare: bool, many: bool) -> Got {
    let mut tools = Tools::read(&Json::parse(TOOLS).unwrap()).unwrap();
    tools.many = many;
    let mut calls = JsonCalls::new(Arc::new(tools), bare);
    let (mut out, mut odd) = (Vec::new(), None::<String>);
    let chars: Vec<char> = text.chars().collect();
    for part in chars.chunks(step) {
        let part = String::from_iter(part);
        match &mut odd {
            Some(odd) => odd.push_str(&part),
            None => odd = calls.push(&part, &mut out),
        }
    }
    if odd.is_none() {
        odd = calls.finish(&mut out);
    }
    let mut got: Vec<[String; 2]> = Vec::new();
    for (at, piece) in out {
        match piece {
            Piece::Open(name) => {
                assert_eq!(at, got.len());
                got.push([name, String::new()]);
            }
            Piece::Args(more) => got[at][1].push_str(&more),
        }
    }
    (got, odd, calls.done)
}

#[test]
fn json_calls_read_the_same_however_the_text_is_split() {
    let args = r#"{"nơi": "Huế \"}{\\", "n": [1, {"a": null}]}"#;
    let other = r#"{"x": 1}"#;
    for (text, want) in [
        (
            format!("\n{{\"name\": \"mưa\", \"arguments\": {args}}}\n"),
            vec![args],
        ),
        (
            format!(
                r#" [{{"name": "mưa", "arguments": {args}, "id": "abc"}}, {{"name":"mưa","arguments":{other}}}]"#
            ),
            vec![args, other],
        ),
        (
            format!(
                r#"{{"type": "function", "name": "mưa", "parameters": {args}}}; {{"name": "mưa"}}"#
            ),
            vec![args, "{}"],
        ),
        // Tham số đứng trước tên, hoặc là chuỗi chứa JSON, hoặc nằm trong `function`.
        (
            format!(r#"{{"arguments": {other}, "name": "mưa"}}"#),
            vec![other],
        ),
        (
            r#"{"name": "mưa", "arguments": "{\"x\": 1}"}"#.into(),
            vec![other],
        ),
        (
            format!(
                r#"{{"type": "function", "function": {{"name": "mưa", "parameters": {other}}}}}"#
            ),
            vec![other],
        ),
    ] {
        for step in 1..=text.chars().count() {
            for bare in [false, true] {
                let (got, odd, done) = run(&text, step, bare, true);
                let calls: Vec<_> = got.iter().map(|[_, args]| args.as_str()).collect();
                assert_eq!(
                    (calls, odd, done),
                    (want.clone(), None, want.len()),
                    "{text}"
                );
                assert!(got.iter().all(|[name, _]| name == "mưa"));
            }
            let (got, _, done) = run(&text, step, false, false);
            assert_eq!((got[0][1].as_str(), got.len(), done), (want[0], 1, 1));
        }
    }
}

#[test]
fn unfinished_arguments_are_closed() {
    for (text, want) in [
        (
            r#"{"name": "mưa", "arguments": {"a": ["b"#,
            r#"{"a": ["b"]}"#,
        ),
        (
            r#"{"name": "mưa", "arguments": {"a": "b\"#,
            r#"{"a": "b\\"}"#,
        ),
        (
            "{\"name\": \"mưa\", \"arguments\": {\"a\": \"x\ny\\\nz\"}}",
            r#"{"a": "x\ny\\nz"}"#,
        ),
    ] {
        for step in [1, 4, 1000] {
            let (got, odd, done) = run(text, step, false, true);
            assert_eq!((got[0][1].as_str(), odd, done), (want, None, 1));
            assert!(Json::parse(want).is_ok());
        }
    }
}

#[test]
fn other_json_stays_text() {
    for text in [
        "chào",
        "{}",
        "{ chào }",
        r#"{"name": "An", "tuổi": 5}"#,
        r#"{"name": 5}"#,
        r#"{"name""#,
        r#"{"a": {"name": "mưa"}}"#,
        r#"{"name": "mưa", "arguments": [1]}"#,
        r#"{"name": "mưa", "arguments": "nay"}"#,
        "[1, 2]",
    ] {
        for step in 1..=text.chars().count() {
            for bare in [false, true] {
                let want = (vec![], Some(text.to_string()), 0);
                assert_eq!(run(text, step, bare, true), want, "{text}");
            }
        }
    }
    // Tên lạ: có thẻ mở thì để bên gọi quyết định, không có thẻ thì là câu trả lời.
    let text = r#"{"name": "An", "parameters": {}}"#;
    assert_eq!(run(text, 3, false, true).0.len(), 1);
    assert_eq!(run(text, 3, true, true).1.as_deref(), Some(text));
}

#[test]
fn common_mistakes_in_arguments_are_repaired() {
    for (args, want) in [
        // Kiểu theo schema. Chuỗi khai báo là chuỗi, tham số lạ và phần nằm sâu bên trong thì để nguyên.
        (
            r#"{"số": "3", "chữ": "3", "lạ": "3"}"#,
            r#"{"số": 3, "chữ": "3", "lạ": "3"}"#,
        ),
        (
            r#"{"ds": "[1, \"a\"]", "chữ":"x"}"#,
            r#"{"ds": [1, "a"], "chữ":"x"}"#,
        ),
        (
            r#"{"số": "ba", "sâu": {"số": "3"}}"#,
            r#"{"số": "ba", "sâu": {"số": "3"}}"#,
        ),
        // Dấu `"` thiếu `\`.
        (
            r#"{"chữ": "print("a, " + x + "!\n")\nf("b")", "số": 1}"#,
            r#"{"chữ": "print(\"a, \" + x + \"!\n\")\nf(\"b\")", "số": 1}"#,
        ),
        (
            r#"{"ds": [" "a" b" , "c"] }"#,
            r#"{"ds": [" \"a\" b" , "c"] }"#,
        ),
        // JSON đúng thì không đổi một byte.
        (
            r#"{ "a\"}" : "\\", "b" : [ "\",", {"c":"]"} , [] ], "chữ": "{\"x\": 1}" }"#,
            r#"{ "a\"}" : "\\", "b" : [ "\",", {"c":"]"} , [] ], "chữ": "{\"x\": 1}" }"#,
        ),
    ] {
        assert!(Json::parse(want).is_ok(), "{want}");
        let text = format!(r#"{{"name": "mưa", "arguments": {args}}}"#);
        for step in 1..=text.chars().count() {
            let (got, odd, done) = run(&text, step, false, true);
            assert_eq!((got[0][1].as_str(), odd, done), (want, None, 1), "{step}");
        }
    }
}
