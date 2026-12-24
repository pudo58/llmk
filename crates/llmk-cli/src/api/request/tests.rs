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
    let pair = |k: &str, v: &str| (k.to_string(), v.to_string());
    let calls = &chat.messages[1].calls;
    assert_eq!(calls[0].args, [pair("n", "5")]);
    assert_eq!(calls[1].args, [pair("k", "[1, 2.50]"), pair("s", "v")]);
    assert_eq!(texts(&chat), ["của a", "của b"]);

    // Có kết quả lạ thì giữ thứ tự gửi lên.
    let odd = [result("b"), result("z")].join(",");
    let chat = talk(&odd, "\"\"").unwrap();
    assert!(chat.messages[1].calls[0].args.is_empty());
    assert_eq!(texts(&chat), ["của b", "của z"]);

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
    let all = llmk_tok::EncodeOptions {
        special: llmk_tok::SpecialPolicy::All,
        max_ids: None,
    };
    let cases = include_str!("../../../../../ref/fixtures/chat/tools_qwen4.json");
    let cases = Json::parse(cases).unwrap();
    for case in cases.items().unwrap() {
        let chat = ChatRequest::parse(case.get("body").unwrap().dump().as_bytes()).unwrap();
        let messages: Vec<_> = chat.messages.iter().map(Message::view).collect();
        let text = case.get("text").and_then(Json::str).unwrap();
        assert_eq!(
            tok.chat_messages(&messages, chat.thinking.unwrap(), &chat.tools.lines)
                .unwrap(),
            tok.encode(text, all).unwrap(),
            "{text}"
        );
    }
}
