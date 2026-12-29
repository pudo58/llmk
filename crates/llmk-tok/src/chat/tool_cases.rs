//! Tool của các họ dùng JSON, trên từ vựng nhỏ. `llmk-cli` so từng token với model thật.

use super::*;
use crate::tests::{open_fixture, spm_meta, tiny};
use llmk_core::OutValue;

fn text(tok: &Tokenizer, turns: &[ChatMessage<'_>], tools: &[String]) -> Result<String, TokError> {
    let ids = tok.chat_messages(turns, Thinking::Off, tools)?;
    let keep = DecodeOptions {
        display: DisplayPolicy::Keep,
        utf8: Utf8Policy::Strict,
    };
    tok.decode(&ids, keep)
}

fn call(name: &str, json: &str, id: &str) -> ToolCall {
    ToolCall {
        name: name.into(),
        json: json.into(),
        id: id.into(),
        ..ToolCall::default()
    }
}

fn asked<'a>(content: &'a str, calls: &'a [ToolCall]) -> ChatMessage<'a> {
    ChatMessage {
        calls,
        ..ChatMessage::new(Role::Assistant, content)
    }
}

fn result<'a>(content: &'a str, id: &'a str, json: &'a str) -> ChatMessage<'a> {
    ChatMessage {
        id,
        json,
        ..ChatMessage::new(Role::Tool, content)
    }
}

fn say(role: Role, text: &str) -> ChatMessage<'_> {
    ChatMessage::new(role, text)
}

fn bpe(pre: &str, kind: ChatKind, tags: &[&str]) -> Tokenizer {
    let names = ["system", "user", "assistant", "ĊĊ"].map(String::from);
    let tags: Vec<_> = tags.iter().map(|&tag| (tag, 3)).collect();
    let mut tok = tiny(pre, names.into(), vec![], &tags);
    tok.chat_kind = Some(kind);
    tok
}

fn lines() -> Vec<String> {
    [r#"{"a": 1}"#, "{}"].map(String::from).into()
}

#[test]
fn qwen_calls_sit_between_tags_and_results_share_a_turn() {
    let mut tags = vec![IM_START, IM_END, TOOL_CALL, TOOL_CALL_END];
    let old = bpe("qwen2", ChatKind::Qwen25, &tags);
    tags.extend([THINK_START, THINK_END, TOOL_RESPONSE, TOOL_RESPONSE_END]);
    let new = bpe("qwen2", ChatKind::Qwen3, &tags);
    let calls = [call("f", r#"{"x": 1}"#, "1"), call("g", "{}", "2")];
    let turns = [
        say(Role::User, "A"),
        asked("B", &calls),
        result("<tool_call>", "1", ""),
        result("S\n", "2", ""),
        asked("", &calls[1..]),
        result("T", "2", ""),
    ];
    let declared = |system| {
        format!(
            "<|im_start|>system\n{system}{HERMES_HEAD}\n{}\n{}{HERMES_TAIL}<tool_call></tool_call>{HERMES_TAGS}<tool_call>{HERMES_FORMAT}</tool_call><|im_end|>\n",
            lines()[0],
            lines()[1]
        )
    };
    let body = "<|im_start|>user\nA<|im_end|>\n<|im_start|>assistant\nB\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call>\n<tool_call>\n{\"name\": \"g\", \"arguments\": {}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n<tool_call>\n</tool_response>\n<tool_response>\nS\n\n</tool_response><|im_end|>\n<|im_start|>assistant\n<tool_call>\n{\"name\": \"g\", \"arguments\": {}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nT\n</tool_response><|im_end|>\n<|im_start|>assistant\n";
    let off = "<think>\n\n</think>\n\n";
    let head = declared(format!("{QWEN25_SYSTEM}\n\n"));
    assert_eq!(
        text(&old, &turns, &lines()).unwrap(),
        format!("{head}{body}")
    );
    let head = declared(String::new());
    assert_eq!(
        text(&new, &turns, &lines()).unwrap(),
        format!("{head}{body}{off}")
    );
    let own = [&[say(Role::System, "S")], &turns[..]].concat();
    let head = declared("S\n\n".into());
    assert_eq!(text(&old, &own, &lines()).unwrap(), format!("{head}{body}"));
    assert_eq!(
        text(&new, &own, &lines()).unwrap(),
        format!("{head}{body}{off}")
    );

    // Thẻ trong kết quả tool là chữ thường: chỉ ba lời gọi và hai chỗ trong khai báo mở được.
    let ids = new.chat_messages(&turns, Thinking::Off, &lines()).unwrap();
    let shape = new.call_shape().unwrap();
    assert_eq!(ids.iter().filter(|&&id| id == shape.open).count(), 5);
    let (head, text) = new.open_call(Some("g")).unwrap();
    assert_eq!(text, "\n{\"name\": \"g\", \"arguments\":");
    assert!(ids.windows(head.len()).any(|w| w == head));
}

#[test]
fn llama_declares_tools_in_the_first_question() {
    let tags = [HEADER, HEADER_END, EOT, PYTHON_TAG, "<|begin_of_text|>"];
    let mut tok = bpe("llama-bpe", ChatKind::Llama31, &tags);
    tok.bos = Some(special_id(&tok, "<|begin_of_text|>").unwrap());
    let calls = [call("f", r#"{"x": 1}"#, "1"), call("g", "{}", "2")];
    let turns = [
        say(Role::System, "S"),
        say(Role::User, " A "),
        asked("bỏ", &calls[..1]),
        result("\"R\"\n", "1", ""),
    ];
    let turn = |role: &str, body: &str| {
        format!("<|start_header_id|>{role}<|end_header_id|>\n\n{body}<|eot_id|>")
    };
    let want = [
        "<|begin_of_text|>".to_string(),
        turn(
            "system",
            &format!("{LLAMA_ENV}{LLAMA3_CUTOFF}{LLAMA31_DATE}\n\nS"),
        ),
        turn(
            "user",
            &format!("{LLAMA_TOOLS}{{\n    \"a\": 1\n}}\n\n{{}}\n\nA"),
        ),
        turn("assistant", r#"{"name": "f", "parameters": {"x": 1}}"#),
        turn("ipython", r#""\"R\"\n""#),
        "<|start_header_id|>assistant<|end_header_id|>\n\n".into(),
    ];
    assert_eq!(text(&tok, &turns, &lines()).unwrap(), want.concat());
    let (_, head) = tok.open_call(Some("f")).unwrap();
    assert_eq!(head, r#"{"name": "f", "parameters":"#);
    // Template chỉ có chỗ cho một lời gọi mỗi lượt, và cần câu hỏi đầu để đặt khai báo.
    assert!(!tok.call_shape().unwrap().many);
    let two = [say(Role::User, "A"), asked("", &calls)];
    assert!(text(&tok, &two, &lines()).is_err());
    assert!(text(&tok, &turns[2..], &lines()).is_err());
}

#[test]
fn mistral_declares_tools_before_the_last_question() {
    let mut meta = spm_meta(&[("▁", -1.0)]);
    let tags = [
        TOOLS_LIST,
        TOOLS_LIST_END,
        TOOL_CALLS,
        TOOL_RESULTS,
        TOOL_RESULTS_END,
    ];
    for (_, value) in &mut meta {
        match value {
            OutValue::StrArray(tokens) => tokens.extend(tags.map(String::from)),
            OutValue::I32Array(types) => types.extend([3; 5]),
            OutValue::F32Array(scores) => scores.extend([0.0; 5]),
            _ => {}
        }
    }
    let mut tok = open_fixture(&meta);
    tok.chat_kind = Some(ChatKind::Mistral);
    let calls = [
        call("f", r#"{"x": 1}"#, "abcDEF123"),
        call("g", "{}", "call_1_0"),
    ];
    let turns = [
        say(Role::System, "S"),
        say(Role::User, "A"),
        asked("", &calls),
        result("5", "abcDEF123", "5"),
        result("R", "call_1_0", "\"R\""),
        say(Role::Assistant, "B"),
        say(Role::User, "C"),
    ];
    let got = text(&tok, &turns, &lines()).unwrap();
    let id = got.split("\"R\", \"call_id\": \"").nth(1).unwrap();
    let id = &id[..CALL_ID];
    assert!(id.bytes().all(|b| b.is_ascii_alphanumeric()));
    let want = format!(
        "<s>[INST] S\n\nA[/INST][TOOL_CALLS] [{{\"name\": \"f\", \"arguments\": {{\"x\": 1}}, \"id\": \"abcDEF123\"}}, {{\"name\": \"g\", \"arguments\": {{}}, \"id\": \"{id}\"}}]</s>[TOOL_RESULTS] {{\"content\": 5, \"call_id\": \"abcDEF123\"}}[/TOOL_RESULTS][TOOL_RESULTS] {{\"content\": \"R\", \"call_id\": \"{id}\"}}[/TOOL_RESULTS] B</s>[AVAILABLE_TOOLS] [{}, {}][/AVAILABLE_TOOLS][INST] C[/INST]",
        lines()[0],
        lines()[1]
    );
    assert_eq!(got, want);
    let (head, text) = tok.open_call(None).unwrap();
    assert_eq!(head[0], tok.call_shape().unwrap().open);
    assert_eq!(text, r#"[{"name":"#);
}

#[test]
fn qwen36_declares_tools_before_the_system_text() {
    let tags = [
        IM_START,
        IM_END,
        TOOL_CALL,
        TOOL_CALL_END,
        THINK_START,
        THINK_END,
        TOOL_RESPONSE,
        TOOL_RESPONSE_END,
    ];
    let mut tok = bpe("qwen35", ChatKind::Qwen36, &tags);
    let arg = |name: &str, value: &str, word| CallArg {
        name: name.into(),
        value: value.into(),
        word,
    };
    let args = vec![
        arg("a", "</tool_call>\n", false),
        arg("b", "true", true),
        arg("c", "true", false),
        arg("d", "null", true),
        arg("e", "[true]", false),
    ];
    let calls = [
        ToolCall {
            args,
            ..call("f", "", "1")
        },
        call("g", "{}", "2"),
    ];
    let mut first = asked(" B ", &calls);
    first.reasoning = " R\n";
    let turns = [
        say(Role::System, " S\n"),
        say(Role::User, "A"),
        first,
        result(" 1 ", "1", ""),
        result("2", "2", ""),
        asked("", &calls[1..]),
        result("3", "2", ""),
    ];
    let open = [
        "",
        "<tool_call>",
        "</tool_call>",
        "<tool_call>",
        "</tool_call>",
    ];
    let rules: String = open
        .iter()
        .zip(QWEN36_RULES)
        .map(|(tag, part)| format!("{tag}{part}"))
        .collect();
    let head = format!(
        "<|im_start|>system{QWEN36_HEAD}\n{}\n{}{rules}\n\nS<|im_end|>\n<|im_start|>user\nA<|im_end|>\n",
        lines()[0],
        lines()[1]
    );
    let body = |yes: &str, none: &str| {
        format!(
            "<|im_start|>assistant\n<think>\nR\n</think>\n\nB\n\n<tool_call>\n<function=f>\n<parameter=a>\n</tool_call>\n\n</parameter>\n<parameter=b>\n{yes}\n</parameter>\n<parameter=c>\ntrue\n</parameter>\n<parameter=d>\n{none}\n</parameter>\n<parameter=e>\n[true]\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n1\n</tool_response>\n<tool_response>\n2\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n3\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    };
    assert_eq!(
        text(&tok, &turns, &lines()).unwrap(),
        format!("{head}{}", body("true", "null"))
    );
    // Thẻ trong giá trị tham số là chữ thường.
    let ids = tok.chat_messages(&turns, Thinking::Off, &lines()).unwrap();
    let shape = tok.call_shape().unwrap();
    assert!(!shape.json);
    assert_eq!(ids.iter().filter(|&&id| Some(id) == shape.close).count(), 5);
    assert_eq!(tok.open_call(Some("g")).unwrap().1, "\n<function=g>\n");
    tok.chat_kind = Some(ChatKind::Qwen35);
    assert_eq!(
        text(&tok, &turns, &lines()).unwrap(),
        format!("{head}{}", body("True", "None"))
    );
}
