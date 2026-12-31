use super::*;

fn call(id: &str, args: &str) -> String {
    format!(r#"{{"id":"{id}","type":"function","function":{{"name":"f","arguments":{args}}}}}"#)
}

fn result(id: &str) -> String {
    format!(r#"{{"role":"tool","tool_call_id":"{id}","content":"của {id}"}}"#)
}

/// Hội thoại gọi hai tool `a` và `b`, `args` là tham số của `a`.
fn talk(results: &str, args: &str) -> Result<ChatRequest, Refusal> {
    let calls = [call("a", args), call("b", r#"{"k":[1,2.50],"s":"v"}"#)].join(",");
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":"x"}},{{"role":"assistant","content":null,"tool_calls":[{calls}]}},{results}]}}"#
    );
    ChatRequest::parse(body.as_bytes())
}

#[test]
fn tool_results_follow_the_order_of_the_calls() {
    let texts = |chat: &ChatRequest| -> Vec<String> {
        let results = chat.messages[2..].iter();
        results.map(|m| m.content.clone()).collect()
    };
    let swapped = [result("b"), result("a")].join(",");
    let chat = talk(&swapped, r#""{\"n\": 5}""#).unwrap();
    let pair = |name: &str, value: &str| CallArg {
        name: name.into(),
        value: value.into(),
        word: false,
    };
    let calls = &chat.messages[1].calls;
    assert_eq!(calls[0].args, [pair("n", "5")]);
    assert_eq!(calls[1].args, [pair("k", "[1, 2.50]"), pair("s", "v")]);
    assert_eq!(calls[1].json, r#"{"k": [1, 2.50], "s": "v"}"#);
    assert_eq!((calls[0].id.as_str(), calls[1].id.as_str()), ("a", "b"));
    let answer = chat.messages[2].view();
    assert_eq!((answer.id, answer.json), ("a", "\"của a\""));
    assert_eq!(texts(&chat), ["của a", "của b"]);

    // Có kết quả lạ thì giữ thứ tự gửi lên.
    let odd = [result("b"), result("z")].join(",");
    let chat = talk(&odd, "\"\"").unwrap();
    assert!(chat.messages[1].calls[0].args.is_empty());
    assert_eq!(texts(&chat), ["của b", "của z"]);

    // `true` và chuỗi "true" khác nhau: Qwen3.5 viết `True` cho cái đầu.
    let chat = talk(&odd, r#"{"a":true,"b":"true","c":null}"#).unwrap();
    let args = chat.messages[1].calls[0].args.iter();
    let words: Vec<_> = args.map(|arg| (arg.value.as_str(), arg.word)).collect();
    assert_eq!(words, [("true", true), ("true", false), ("null", true)]);

    for bad in [r#""{""#, r#""[1]""#, "5"] {
        assert!(talk(&result("a"), bad).is_err(), "{bad}");
    }
}

/// Prompt dựng bằng Jinja của llama.cpp b13171 trên template gốc trong GGUF. llama.cpp tự điền
/// `description` và `parameters` còn thiếu của tool, nên mẫu đã có sẵn hai trường đó.
#[test]
#[ignore = "cần LLMK_QWEN4_GGUF"]
fn tool_prompts_match_the_reference_template() {
    let tok = llmk_tok::open(std::path::PathBuf::from(llmk_env::QWEN4_GGUF.os().unwrap())).unwrap();
    let cases = include_str!("../../../../../ref/fixtures/chat/tools_qwen4.json");
    same_prompts(&tok, cases, |_| true);
}

/// `tools_dense.json`: Qwen2.5, Qwen3, 3.5, 3.6 và Llama 3.1 dựng bằng `/apply-template` của llama.cpp b13171,
/// thêm phần mở thinking của Qwen3 và ngày cố định của Llama. Qwen3.6 dựng với `preserve_thinking=false`, là
/// mặc định của template. gpt-oss thêm phần mở kênh `analysis`, ngày thay bằng `{DATE}`. Mistral viết theo `mistral-common`.
#[test]
#[ignore = "cần LLMK_GGUF là Qwen2.5, Qwen3, 3.5, 3.6, Llama 3.1, Mistral v0.3 hoặc gpt-oss"]
fn dense_tool_prompts_match_the_reference() {
    let path = llmk_env::GGUF.os().unwrap().into_string().unwrap();
    let file = path.rsplit(['/', '\\']).next().unwrap().to_lowercase();
    let marks = [
        ("qwen2.5", "qwen25"),
        ("qwen3.6", "qwen36"),
        ("qwen3.5", "qwen35"),
        ("qwen3-", "qwen3"),
        ("llama-3.1", "llama31"),
        ("mistral-7b", "mistral"),
        ("gpt-oss", "oss"),
    ];
    let (_, of) = marks.iter().find(|(mark, _)| file.contains(mark)).unwrap();
    let tok = llmk_tok::open(&path).unwrap();
    let cases = include_str!("../../../../../ref/fixtures/chat/tools_dense.json");
    same_prompts(&tok, cases, |case| {
        case.get("of").and_then(Json::str) == Some(of)
    });
}

/// Dựng lại từng mẫu được chọn, so từng token.
fn same_prompts(tok: &llmk_tok::Tokenizer, cases: &str, wanted: impl Fn(&Json) -> bool) {
    let all = llmk_tok::EncodeOptions {
        special: llmk_tok::SpecialPolicy::All,
        max_ids: None,
    };
    let cases = Json::parse(cases).unwrap();
    let cases: Vec<_> = cases
        .items()
        .unwrap()
        .iter()
        .filter(|c| wanted(c))
        .collect();
    assert!(!cases.is_empty());
    for case in cases {
        let chat = ChatRequest::parse(case.get("body").unwrap().dump().as_bytes()).unwrap();
        let messages: Vec<_> = chat.messages.iter().map(Message::view).collect();
        let text = case.get("text").and_then(Json::str).unwrap();
        let text = &text.replace("{DATE}", &llmk_tok::iso_today());
        assert_eq!(
            tok.chat_messages(
                &messages,
                chat.thinking.unwrap_or_default(),
                chat.tools.lines(tok)
            )
            .unwrap(),
            tok.encode(text, all).unwrap(),
            "{text}"
        );
    }
}
