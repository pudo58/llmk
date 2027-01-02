use super::super::tools::Tools;
use super::*;

/// Văn phạm của một schema, theo đường của `response_format`.
fn schema(text: &str) -> Result<(Grammar, State), String> {
    let schema = Some(Json::parse(text)?);
    let mut grammar = Grammar::default();
    let root = Format { schema }.build(&mut grammar)?;
    let start = grammar.start(root);
    Ok((grammar, start))
}

/// `Some(true)`: trọn vẹn. `Some(false)`: còn dở mà vẫn đúng. `None`: sai khuôn.
fn check((grammar, start): &(Grammar, State), text: &str) -> Option<bool> {
    let state = grammar.feed(start, text.as_bytes());
    state.alive().then(|| state.complete())
}

fn ahead((grammar, start): &(Grammar, State), text: &str) -> String {
    let state = grammar.feed(start, text.as_bytes());
    assert!(state.alive(), "{text}");
    String::from_utf8(grammar.forced(&state, 200).0).unwrap()
}

fn all(schema_text: &str, good: &[&str], wrong: &[&str]) {
    let form = schema(schema_text).unwrap();
    for text in good {
        assert_eq!(check(&form, text), Some(true), "{schema_text}: {text}");
    }
    for text in wrong {
        assert_ne!(check(&form, text), Some(true), "{schema_text}: {text}");
    }
}

#[test]
fn scalars_follow_their_type() {
    all(
        r#"{"type":"integer"}"#,
        &["0", "-0", "7", "-120"],
        &["", "-", "01", "1.0", "1e3", "\"1\"", " 1"],
    );
    all(
        r#"{"type":"integer","minimum":0}"#,
        &["0", "12"],
        &["-1", "-0"],
    );
    all(
        r#"{"type":"number"}"#,
        &["0.5", "-1.25e-3", "3E+10", "4"],
        &["1.", ".5", "1e", "NaN"],
    );
    all(
        r#"{"type":["boolean","null"]}"#,
        &["true", "false", "null"],
        &["True", "tru", "0"],
    );
    all(
        r#"{"enum":["đỏ","xanh",3,null]}"#,
        &["\"đỏ\"", "\"xanh\"", "3", "null"],
        &["đỏ", "\"vàng\"", "33"],
    );
    all(r#"{"const":null}"#, &["null"], &["0"]);
}

#[test]
fn strings_are_valid_json_and_utf8() {
    all(
        r#"{"type":"string"}"#,
        &[
            r#""""#,
            r#""Tiếng Việt 🌧️ \n \" \\ \u00e9""#,
            "\"\u{800}\u{ffff}\u{10ffff}\"",
        ],
        &["\"a\nb\"", r#""\x""#, r#""\u12g4""#, r#""dở"#, "\"a\"b"],
    );
    let form = schema(r#"{"type":"string"}"#).unwrap();
    // Ký tự cắt giữa chừng, dạng dài thừa, nửa cặp UTF-16 và mã quá lớn.
    for bytes in [
        &b"\"\xc3\""[..],
        b"\"\x80",
        b"\"\xc0\x80",
        b"\"\xe0\x80\x80",
        b"\"\xed\xa0\x80",
        b"\"\xf4\x90\x80\x80",
        b"\"\xf5",
    ] {
        assert!(!form.0.feed(&form.1, bytes).alive(), "{bytes:x?}");
    }
    // Độ dài đếm theo ký tự, không theo byte.
    all(
        r#"{"type":"string","minLength":2,"maxLength":3}"#,
        &["\"ắế\"", "\"abc\"", r#""\u0041\n""#],
        &["\"ắ\"", "\"abcd\""],
    );
}

#[test]
fn objects_keep_the_declared_order_and_required_fields() {
    let text = r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"},
        "c":{"type":"boolean"}},"required":["a","c"]}"#;
    all(
        text,
        &[
            r#"{"a": 1, "b": "x", "c": true}"#,
            r#"{"a": 1, "c": false}"#,
        ],
        &[
            r#"{"a": 1}"#,
            r#"{"c": true, "a": 1}"#,
            r#"{"a": 1, "c": true, "c": true}"#,
            r#"{"a": 1, "c": true, "d": 1}"#,
            r#"{"a":1,"c":true}"#,
            "{}",
        ],
    );
    let form = schema(text).unwrap();
    assert_eq!(ahead(&form, ""), r#"{"a": "#);
    // `1` còn có thể viết tiếp thành `12`, `b` là tuỳ chọn.
    assert_eq!(ahead(&form, r#"{"a": 1"#), "");
    assert_eq!(ahead(&form, r#"{"a": 1,"#), " \"");
    assert_eq!(ahead(&form, r#"{"a": 1, "b": "x""#), r#", "c": "#);
    assert_eq!(ahead(&form, r#"{"a": 1, "b": "x", "c": t"#), "rue}");

    let open =
        r#"{"type":"object","properties":{"a":{}},"additionalProperties":{"type":"integer"}}"#;
    all(
        open,
        &[
            "{}",
            r#"{"a": [1, {"k": null}], "z": 1, "y": 2}"#,
            r#"{"z": 1}"#,
        ],
        &[r#"{"z": "x"}"#, r#"{, "z": 1}"#],
    );
    all(
        r#"{"type":"object"}"#,
        &["{}", r#"{"x": {"y": []}}"#],
        &["[]"],
    );
}

#[test]
fn arrays_count_their_items() {
    all(
        r#"{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}"#,
        &["[1]", "[1, 2, 3]"],
        &["[]", "[1, 2, 3, 4]", "[1,2]", "[1, ]"],
    );
    all(r#"{"type":"array","maxItems":0}"#, &["[]"], &["[1]"]);
}

#[test]
fn expansion_is_bounded_at_start_and_after_a_byte() {
    let mut defs = vec![r#""0":{"type":"string"}"#.to_string()];
    for i in 1..=30 {
        let link = format!(r##"{{"$ref":"#/$defs/{}"}}"##, i - 1);
        defs.push(format!(r#""{i}":{{"anyOf":[{link},{link}]}}"#));
    }
    let defs = defs.join(",");
    let root = r##"{"$ref":"#/$defs/30"}"##;
    let nested = format!(r#"{{"type":"array","items":{root},"$defs":{{{defs}}}}}"#);
    let top = format!(r##"{{"$ref":"#/$defs/30","$defs":{{{defs}}}}}"##);
    for tree in [
        &top,
        r##"{"anyOf":[{"$ref":"#"},{"$ref":"#"},{"type":"string"}]}"##,
        r##"{"anyOf":[{"$ref":"#"},{"$ref":"#"}]}"##,
    ] {
        let request = format!(r#"{{"response_format":{{"type":"json_schema","schema":{tree}}}}}"#);
        assert_eq!(
            Format::read(&Json::parse(&request).unwrap())
                .unwrap_err()
                .status,
            400
        );
    }
    assert_eq!(check(&schema(&nested).unwrap(), "["), None);
}

#[test]
fn references_may_recurse() {
    let text = r##"{"$ref":"#/$defs/node","$defs":{"node":{"type":"object","properties":
        {"v":{"type":"integer"},"next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},
        "required":["v","next"]}}}"##;
    all(
        text,
        &[
            r#"{"v": 1, "next": null}"#,
            r#"{"v": 1, "next": {"v": 2, "next": null}}"#,
        ],
        &[r#"{"v": 1, "next": {"v": 2}}"#],
    );
    // Hai nhánh cùng mở đầu: đi song song tới khi phân biệt được.
    all(
        r#"{"anyOf":[{"type":"object","properties":{"k":{"const":"a"},"x":{"type":"integer"}},"required":["k","x"]},
            {"type":"object","properties":{"k":{"const":"b"},"y":{"type":"string"}},"required":["k","y"]}]}"#,
        &[r#"{"k": "a", "x": 1}"#, r#"{"k": "b", "y": "z"}"#],
        &[r#"{"k": "a", "y": "z"}"#],
    );
    for (text, why) in [
        (r##"{"$ref":"#/khong/co"}"##, "không tìm thấy"),
        (r##"{"$ref":"#"}"##, "không giá trị nào"),
        (r#"{"not":{}}"#, "not"),
        (
            r#"{"type":"object","patternProperties":{}}"#,
            "patternProperties",
        ),
        (r#"{"type":"gì"}"#, "type không rõ"),
        (r#"{"type":"array","minItems":3,"maxItems":1}"#, "minItems"),
        (r#"{"enum":[]}"#, "enum"),
        ("3", "object"),
    ] {
        let err = schema(text).unwrap_err();
        assert!(err.contains(why), "{text}: {err}");
    }
}

fn calls(json: bool) -> (Grammar, State) {
    let tools = Tools::read(
        &Json::parse(
            r#"{"tools":[
        {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":
            {"path":{"type":"string"},"content":{"type":"string"},"mode":{"type":"string","enum":["w","a"]},
             "lines":{"type":"array","items":{"type":"integer"}},"force":{"type":"boolean"}},
            "required":["path","content"]}}},
        {"type":"function","function":{"name":"list"}}]}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let mut grammar = Grammar::default();
    let root = call::calls(&mut grammar, &tools.specs, json).unwrap();
    let start = grammar.start(root);
    (grammar, start)
}

#[test]
fn tagged_calls_follow_the_declaration() {
    let form = calls(false);
    let path = "<parameter=path>\na.bat\n</parameter>\n";
    let content =
        "<parameter=content>\n@echo off\nif <x> </param </para</parameter\n\n</parameter>\n";
    let head = "\n<function=write>\n";
    let end = "</function>\n";
    for (text, good) in [
        (format!("{head}{path}{content}{end}"), true),
        // Thứ tự do model chọn.
        (format!("{head}{content}{path}{end}"), true),
        (
            format!(
                "{head}{path}<parameter=lines>\n[1, 2]\n</parameter>\n{content}<parameter=force>\nTrue\n</parameter>\n{end}"
            ),
            true,
        ),
        (format!("{head}{path}{end}"), false),
        (format!("{head}{path}{path}{content}{end}"), false),
        (
            format!("{head}{path}{content}<parameter=lines>\nmột\n</parameter>\n{end}"),
            false,
        ),
        (
            format!("{head}{path}{content}<parameter=mode>\nx\n</parameter>\n{end}"),
            false,
        ),
        (format!("{head}{path}{content}<parameter=la>"), false),
        ("\n<function=list>\n</function>\n".into(), true),
        ("\n<function=lisp>\n".into(), false),
    ] {
        assert_eq!(check(&form, &text) == Some(true), good, "{text}");
    }
    assert_eq!(ahead(&form, ""), "\n<function=");
    assert_eq!(ahead(&form, "\n<function=w"), "rite>\n<parameter=");
    assert_eq!(
        ahead(&form, &format!("{head}{content}<parameter=p")),
        "ath>\n"
    );
}

#[test]
fn json_calls_follow_the_declaration() {
    let form = calls(true);
    for (text, good) in [
        (
            r#"{"name": "write", "arguments": {"content": "x", "path": "y"}}"#,
            true,
        ),
        (r#"{"name": "write", "arguments": {"content": "x"}}"#, false),
        (r#"{"name": "list", "arguments": {}}"#, true),
        (r#"{"name": "xoá", "arguments": {}}"#, false),
    ] {
        let text = format!("\n{text}\n");
        assert_eq!(check(&form, &text) == Some(true), good, "{text}");
    }
}

#[test]
fn formats_are_read_from_the_request() {
    let read = |text: &str| Format::read(&Json::parse(text).unwrap());
    for text in ["{}", r#"{"response_format":{"type":"text"}}"#] {
        assert_eq!(read(text).unwrap(), None);
    }
    let any = read(r#"{"response_format":{"type":"json_object"}}"#).unwrap();
    assert_eq!(any, Some(Format { schema: None }));
    let one = r#"{"response_format":{"type":"json_schema","json_schema":{"name":"n","strict":true,
        "schema":{"type":"integer","description":"số"}}}}"#;
    let format = read(one).unwrap().unwrap();
    let mut messages = Vec::new();
    format.tell(&mut messages);
    format.tell(&mut messages);
    // Lần hai nối vào lượt system đã có.
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].content.matches("\"số\"").count(), 2);
    for wrong in [
        r#"{"response_format":{"type":"xml"}}"#,
        r#"{"response_format":{"type":"json_schema"}}"#,
        r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{"not":{}}}}}"#,
    ] {
        assert_eq!(read(wrong).unwrap_err().status, 400, "{wrong}");
    }
}

/// Token bắt buộc phải là cách tách khi model tự viết, và dừng trước token có thể dính với chữ tự do.
#[test]
#[ignore = "cần LLMK_GGUF là Qwen4, 3.6, 3.5 hoặc 3"]
fn forced_tokens_stop_before_free_text() {
    let tok = llmk_tok::open(llmk_env::GGUF.os().expect("LLMK_GGUF")).unwrap();
    let format = r#"{"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"object",
        "properties":{"tên đầy đủ":{"type":"string"},"còn":{"type":"boolean"}},
        "required":["tên đầy đủ","còn"]}}}}"#;
    let format = Format::read(&Json::parse(format).unwrap()).unwrap();
    let tools = Tools::read(
        &Json::parse(
            r#"{"tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object",
            "properties":{"path":{"type":"string"}},"required":["path"]}}}]}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let text = |ids: &[u32]| {
        String::from_utf8(
            ids.iter()
                .flat_map(|&id| tok.piece(id).unwrap())
                .copied()
                .collect(),
        )
        .unwrap()
    };
    let write = |form: &mut Form<'_>, text: &str| {
        for id in tok.encode(text, EncodeOptions::default()).unwrap() {
            assert!(form.allows(id), "{text}");
            form.take(id);
        }
    };

    let mut form = Form::new(&tok, format.as_ref(), &Tools::default(), None, None)
        .unwrap()
        .unwrap();
    assert!(form.binds());
    assert_eq!(text(&form.must(99)), r#"{"tên đầy đủ":"#);
    write(&mut form, r#"{"tên đầy đủ": "Bột""#);
    assert_eq!(text(&form.must(99)), r#", "còn":"#);
    // `true` và `false` đều có dấu cách ở đầu token.
    write(&mut form, r#", "còn": true"#);
    assert_eq!((text(&form.must(99)).as_str(), form.end()), ("}", None));
    write(&mut form, "}");
    assert_eq!((form.binds(), form.end()), (false, Some(tok.eos_id())));

    let shape = tok.call_shape().unwrap();
    let mut form = Form::new(&tok, None, &tools, Some(shape), None)
        .unwrap()
        .unwrap();
    assert!(!form.binds() && form.must(99).is_empty());
    form.take(shape.open);
    assert!(form.binds() && !form.allows(tok.eos_id()));
    let (head, tail) = if shape.json {
        (
            "\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt",
            "\"}}\n",
        )
    } else {
        (
            "\n<function=read_file>\n<parameter=path>\na.txt\n",
            "</parameter>\n</function>\n",
        )
    };
    assert!(head.starts_with(&text(&form.must(99))));
    write(&mut form, head);
    write(&mut form, tail);
    let close = shape.close.unwrap();
    assert_eq!(form.must(99), [close]);
    form.take(close);
    assert!(!form.binds() && form.allows(tok.eos_id()));
}

#[test]
fn turn_keeps_split_utf8_in_tool_names() {
    let (_, marks) = crate::text::tests::turn_fixture("split-name");
    let tools = Json::parse(r#"{"tools":[{"function":{"name":"tìm"}}]}"#).unwrap();
    let tools = Tools::read(&tools).unwrap();
    let turns = Turns::new(&mut Grammar::default(), marks, &tools, false);
    let mut head = Phase::Head(Default::default());
    for byte in " to=functions.tìm".bytes() {
        let Phase::Head(bytes) = head else { panic!() };
        head = turns
            .head(&bytes, byte.into(), Some(&[byte]), None)
            .unwrap();
    }
    let Phase::Head(bytes) = head else { panic!() };
    assert!(turns.head(&bytes, marks.message, None, None).is_some());
}

/// gpt-oss: tên tool ở đầu lượt phải có thật, tham số theo khuôn, và `<call>` chỉ được đóng khi đã trọn.
#[test]
fn turn_heads_name_a_known_tool() {
    use crate::text::tests::{turn_fixture, turn_ids};
    let (tok, marks) = turn_fixture("form-turns");
    let tools = r#"{"tools":[{"function":{"name":"get","parameters":{"type":"object","properties":{"n":{"type":"integer"},"s":{"type":"string"}},"required":["n"]}}},{"function":{"name":"get_all"}}]}"#;
    let tools = Tools::read(&Json::parse(tools).unwrap()).unwrap();
    // Đi hết `text`; trả số token đầu tiên bị chặn, và số token được ép.
    let walk = |schema: Option<&str>, text: &str| -> Result<usize, usize> {
        let mut grammar = Grammar::default();
        let answer = schema.map(|text| {
            let schema = Some(Json::parse(text).unwrap());
            let root = Format { schema }.build(&mut grammar).unwrap();
            grammar.start(root)
        });
        let turns = Turns::new(&mut grammar, marks, &tools, answer.is_some());
        let mut form = Form {
            tok: &tok,
            grammar,
            phase: Phase::Thinking,
            think_end: None,
            answer,
            lead: 0,
            calls: None,
            turns: Some(turns),
        };
        form.begin();
        let mut bound = 0;
        for (at, id) in turn_ids(text).into_iter().enumerate() {
            if form.binds() {
                bound += 1;
                if !form.allows(id) {
                    return Err(at);
                }
            }
            form.take(id);
        }
        Ok(bound)
    };
    for good in [
        "<c>commentary to=functions.get <k>json<m>{\"n\":5,\"s\":\"x\"}<call>",
        "<c>commentary to=functions.get<k>json<m>{\"n\": 5}<call>",
        " to=functions.get_all<c>commentary json<m>{\"q\":[1,{}]}<call>",
    ] {
        assert!(walk(None, good).unwrap() > 0, "{good}");
    }
    // Suy nghĩ rồi trả lời: không ép gì.
    assert_eq!(
        walk(None, "<c>analysis<m>a to=b<e><s>assistant<c>final<m>c to d"),
        Ok(0)
    );
    for (bad, at) in [
        ("<c>commentary to=python", 15),
        ("<c>commentary to=functions.get_x", 29),
        ("<c>commentary to=functions.ge <k>", 27),
        ("<c>commentary to=functions.ge<m>", 27),
        ("<c>commentary to=functions.get<m>{\"n\":\"5\"}", 34),
        ("<c>commentary to=functions.get<m>{\"s\":\"5\"}", 37),
        ("<c>commentary to=functions.get<m>{\"n\":5<call>", 35),
    ] {
        assert_eq!(walk(None, bad), Err(at), "{bad}");
    }
    let number = Some(r#"{"type":"integer"}"#);
    for good in [
        "<c>final<m>42<eos>",
        "<c>analysis<m>hm<e><s>assistant<c>final<m>7<eos>",
        "<c>commentary to=functions.get<m>{\"n\":5}<call>",
    ] {
        assert!(walk(number, good).is_ok(), "{good}");
    }
    for bad in ["<c>final<m>x", "<c>other", "<c>commentary<m>"] {
        assert!(walk(number, bad).is_err(), "{bad}");
    }
}
