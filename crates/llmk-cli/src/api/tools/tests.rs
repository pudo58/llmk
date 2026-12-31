use super::*;

const TOOLS: &str = r#"{"tools":[{"type":"function","function":{"name":"đặt_lịch","description":"Đặt","strict":true,"parameters":{
    "type":"object","properties":{
        "tên":{"type":"string"},"phút":{"type":"integer","minimum":5.0},"nhắc":{"type":"boolean"},
        "khách":{"type":"array","items":{"type":"string"}},"ghi":{"type":["string","null"]},
        "mức":{"enum":["cao","thấp"]},"số":{"anyOf":[{"type":"number"},{"type":"null"}]}},
    "required":["tên"]}}},{"function":{"name":"giờ"}}]FIELDS}"#;

fn tools(fields: &str) -> Result<Tools, String> {
    let json = Json::parse(&TOOLS.replace("FIELDS", fields)).unwrap();
    Tools::read(&json).map_err(|refusal| refusal.message)
}

/// Đọc `text` theo từng mẩu `step` ký tự. Trả tên, JSON tham số, và chữ không phải lời gọi.
fn read(tools: &Arc<Tools>, text: &str, step: usize) -> (Vec<String>, String, Option<String>) {
    let mut call = TagCall::new(tools.clone());
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    for part in chars.chunks(step) {
        call.push(&part.iter().collect::<String>(), &mut out);
    }
    let rest = call.finish(&mut out);
    let (mut names, mut args) = (Vec::new(), String::new());
    for piece in out {
        match piece {
            Piece::Open(name) => names.push(name),
            Piece::Args(more) => args.push_str(&more),
        }
    }
    (names, args, rest)
}

#[test]
fn declarations_are_written_like_the_template_does() {
    let all = tools("").unwrap();
    assert_eq!(
        all.lines[1],
        r#"{"type": "function", "function": {"name": "giờ"}}"#
    );
    assert!(all.lines[0].starts_with(
        r#"{"type": "function", "function": {"name": "đặt_lịch", "description": "Đặt", "strict": true, "parameters": {"type": "object", "properties": {"tên": {"type": "string"}, "phút": {"type": "integer", "minimum": 5.0}, "#
    ));
    assert!(all.many && all.pick == Pick::Auto);

    assert!(tools(r#","tool_choice":"none""#).unwrap().lines.is_empty());
    assert_eq!(
        tools(r#","tool_choice":"required""#).unwrap().pick,
        Pick::Any
    );
    let one = r#","tool_choice":{"type":"function","function":{"name":"giờ"}}"#;
    let one = tools(one).unwrap();
    assert!(one.pick == Pick::Named("giờ".into()) && !one.many);
    assert!(!tools(r#","parallel_tool_calls":false"#).unwrap().many);
    for bad in [
        r#","tool_choice":"luôn""#,
        r#","tool_choice":{"type":"function","function":{"name":"khác"}}"#,
        r#","parallel_tool_calls":1"#,
    ] {
        assert!(tools(bad).is_err(), "{bad}");
    }
    for bad in [
        r#"{"tools":1}"#,
        r#"{"tools":[1]}"#,
        r#"{"tools":[{"type":"function","function":{}}]}"#,
        r#"{"tools":[{"type":"web","function":{"name":"x"}}]}"#,
        r#"{"tools":[{"function":{"name":"a>b"}}]}"#,
        r#"{"tool_choice":"required"}"#,
    ] {
        assert!(Tools::read(&Json::parse(bad).unwrap()).is_err(), "{bad}");
    }
}

#[test]
fn calls_become_json_however_the_text_is_split() {
    let tools = Arc::new(tools("").unwrap());
    let text = "\n<function=đặt_lịch>\n<parameter=tên>\nHọp \"nhóm\"\n\n<b>\n</parameter>\n\
        <parameter=phút>\n30\n</parameter>\n<parameter=nhắc>\nTrue\n</parameter>\n\
        <parameter=khách>\n[\"An\", \"Bình\"]\n</parameter>\n<parameter=ghi>\nnull\n</parameter>\n\
        <parameter=mức>\ncao\n</parameter>\n<parameter=số>\nNone\n</parameter>\n\
        <parameter=lạ>\n007\n</parameter>\n</function>\n";
    let want = r#"{"tên": "Họp \"nhóm\"\n\n<b>", "phút": 30, "nhắc": true, "khách": ["An", "Bình"], "ghi": null, "mức": "cao", "số": null, "lạ": "007"}"#;
    for step in 1..=text.chars().count() {
        let (names, args, rest) = read(&tools, text, step);
        assert_eq!(
            (names.as_slice(), args.as_str()),
            (&["đặt_lịch".to_string()][..], want)
        );
        assert_eq!(rest, None);
        assert!(Json::parse(&args).is_ok());
    }
}

#[test]
fn sloppy_calls_still_give_valid_json() {
    let tools = Arc::new(tools("").unwrap());
    for (text, name, args) in [
        ("\n<function=giờ>\n</function>\n", "giờ", "{}"),
        // Viết liền một dòng.
        (
            "<function=đặt_lịch><parameter=tên>A</parameter><parameter=phút>5</parameter></function>",
            "đặt_lịch",
            r#"{"tên": "A", "phút": 5}"#,
        ),
        // Giá trị rỗng, và giá trị không đúng kiểu đã khai báo.
        (
            "\n<function=đặt_lịch>\n<parameter=tên>\n\n</parameter>\n<parameter=phút>\nnửa giờ\n</parameter>\n</function>\n",
            "đặt_lịch",
            r#"{"tên": "", "phút": "nửa giờ"}"#,
        ),
        // Thiếu thẻ đóng.
        (
            "\n<function=đặt_lịch>\n<parameter=phút>\n5\n",
            "đặt_lịch",
            r#"{"phút": 5}"#,
        ),
        (
            "\n<function=đặt_lịch>\n<parameter=tên>\nA </par",
            "đặt_lịch",
            r#"{"tên": "A </par"}"#,
        ),
        // Chữ lạ giữa hai tham số.
        (
            "\n<function=đặt_lịch>\nừ <parameter=tên>\nA\n</parameter>\nxong</function>",
            "đặt_lịch",
            r#"{"tên": "A"}"#,
        ),
        // Tool không khai báo thì vẫn chuyển cho bên gọi quyết định.
        (
            "\n<function=khác>\n<parameter=x>\n1\n</parameter>\n</function>\n",
            "khác",
            r#"{"x": "1"}"#,
        ),
    ] {
        for step in [1, 3, 1000] {
            let got = read(&tools, text, step);
            assert_eq!(
                got,
                (vec![name.to_string()], args.to_string(), None),
                "{text}"
            );
        }
    }
    let odd = r#"{"name": "giờ"}"#;
    assert_eq!(
        read(&tools, odd, 2),
        (vec![], String::new(), Some(odd.into()))
    );
}

/// Chữ mẫu do llama.cpp dựng từ template của gpt-oss.
#[test]
fn declarations_become_typescript_like_the_template_does() {
    let json = r#"{"tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "create_event", "description": "Create a calendar event", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "start": {"type": "string", "description": "ISO 8601 start time"}, "minutes": {"type": "integer", "default": 30}, "guests": {"type": "array", "items": {"type": "string"}}, "notify": {"type": "boolean"}, "place": {"type": "object", "properties": {"name": {"type": "string"}, "floor": {"type": "integer"}}, "required": ["name"]}, "note": {"type": ["string", "null"]}, "ratio": {"oneOf": [{"type": "number"}, {"type": "string", "description": "text form"}]}, "tags": {"type": "array"}, "rows": {"type": "array", "items": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "number"}}, "required": ["a", "b"]}}}, "required": ["title", "start"]}}}, {"type": "function", "function": {"name": "now", "description": "Current date and time"}}, {"type": "function", "function": {"name": "noop", "description": "Nothing", "parameters": {"type": "object", "properties": {}}}}]}"#;
    let tools = Tools::read(&Json::parse(json).unwrap()).unwrap();
    assert_eq!(
        tools.typed.concat(),
        "// Get the current weather\ntype get_weather = (_: {\n// City name\ncity: string,\nunit?: \"celsius\" | \"fahrenheit\", // default: celsius,\n}) => any;\n\n// Create a calendar event\ntype create_event = (_: {\ntitle: string,\n// ISO 8601 start time\nstart: string,\nminutes?: number, // default: 30,\nguests?: string[],\nnotify?: boolean,\nplace?: {\nname: \n                string, floor?: \n                number},\nnote?: string | null,\nratio?: number | \nstring// text form,\ntags?: any[],\nrows?: any[],\n}) => any;\n\n// Current date and time\ntype now = () => any;\n\n// Nothing\ntype noop = () => any;\n\n"
    );
}
