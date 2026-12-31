use super::*;
use DisplayPolicy::{HideSpecial, Keep};
use llmk_consts::tok::{EOS, GPT2_BYTE, MERGES, MODEL, PRE, TOKEN_TYPE, TOKENS};
use llmk_core::{OutValue, write_gguf};

fn fixture(name: &str) -> Tokenizer {
    let more = [
        ("<|im_end|>", 3),
        ("</think>", 4),
        ("<think>", 4),
        ("ĊĊ", 1),
    ];
    fixture_with(name, &more)
}

fn fixture_with(name: &str, more: &[(&str, i32)]) -> Tokenizer {
    let mut tokens = vec![String::new(); 256];
    for (code, byte) in GPT2_BYTE.iter().enumerate() {
        if let Some(b) = byte {
            tokens[*b as usize] = char::from_u32(code as u32).unwrap().to_string();
        }
    }
    tokens.extend(more.iter().map(|(name, _)| name.to_string()));
    let mut kinds = vec![1; 256];
    kinds.extend(more.iter().map(|(_, kind)| *kind));
    let meta = [
        (MODEL.into(), OutValue::Str("gpt2".into())),
        (PRE.into(), OutValue::Str("qwen35".into())),
        (TOKENS.into(), OutValue::StrArray(tokens)),
        (TOKEN_TYPE.into(), OutValue::I32Array(kinds)),
        (MERGES.into(), OutValue::StrArray(vec![])),
        (EOS.into(), OutValue::U32(256)),
    ];
    let path = std::env::temp_dir().join(format!("llmk-chat-{}-{name}.gguf", std::process::id()));
    std::fs::write(&path, write_gguf(&meta, &[]).unwrap()).unwrap();
    let tok = llmk_tok::open(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    tok
}

fn split(separator: &'static str) -> View {
    View::Split(ThinkingBoundary {
        end_id: 257,
        separator,
    })
}

#[test]
fn only_first_generated_close_and_exact_separator() {
    let tok = fixture("split");
    let ids = [256, 257, 65, 257, 259, 10, 32, 66, 257, 67, 256, 68];
    let show = |sep| render(&tok, &ids, 2, Keep, false, split(sep)).unwrap();
    assert_eq!(show(""), ("\n\n\n B</think>C".into(), None));
    assert_eq!(show("\n\n"), ("\n B</think>C".into(), None));
    for (ids, expected) in [
        (&[257, 10, 10, 65][..], "A"),
        (&[257, 10, 65], "\nA"),
        (&[257, 32, 259, 65], " \n\nA"),
    ] {
        assert_eq!(
            render(&tok, ids, 0, HideSpecial, false, split("\n\n"))
                .unwrap()
                .0,
            expected
        );
    }
}

#[test]
fn unfinished_until_eos_or_budget() {
    let tok = fixture("unfinished");
    for ids in [&[65, 66][..], &[65, 66, 256, 257, 67]] {
        let result = render(&tok, ids, 0, Keep, false, split("")).unwrap();
        assert_eq!(result, (String::new(), Some(2)));
    }
    let literal: Vec<_> = b"</think>".iter().copied().map(u32::from).collect();
    assert_eq!(
        render(&tok, &literal, 0, Keep, false, split("")).unwrap().1,
        Some(8)
    );
}

#[test]
fn show_thinking_and_off_use_generated_text() {
    let tok = fixture("show");
    let ids = [258, 65, 257, 259, 66, 256, 67];
    for (thinking, show_thinking) in [(Thinking::default(), true), (Thinking::Off, false)] {
        let args = ChatArgs {
            thinking,
            system: None,
            show_thinking,
        };
        let show = |display| {
            let view = view(&tok, Some(&args), false).unwrap();
            render(&tok, &ids, 0, display, false, view).unwrap()
        };
        assert_eq!(show(HideSpecial), ("A\n\nB".into(), None));
        assert_eq!(show(Keep), ("<think>A</think>\n\nB".into(), None));
    }
}

#[test]
fn json_separates_reason_and_keeps_every_id() {
    let tok = fixture("json");
    let ids = [256, 34, 10, 257, 259, 66, 256, 67];
    let output = |ids: &[u32], view| render(&tok, ids, 1, HideSpecial, true, view).unwrap();
    assert_eq!(
        output(&ids, split("\n\n")),
        (
            r#"{"token_ids":[256,34,10,257,259,66,256,67],"text":"B","thinking":"\"\n"}"#.into(),
            None
        )
    );
    assert_eq!(
        output(&ids[..3], split("")),
        (
            r#"{"token_ids":[256,34,10],"text":"","thinking":"\"\n"}"#.into(),
            Some(2)
        )
    );
    assert_eq!(
        output(&ids[..3], View::Chat),
        (
            r#"{"token_ids":[256,34,10],"text":"\"\n","thinking":""}"#.into(),
            None
        )
    );
    assert_eq!(
        output(&ids[..3], View::Raw),
        (r#"{"token_ids":[256,34,10],"text":"\"\n"}"#.into(), None)
    );
}

/// Tokenizer có đủ token chia lượt của gpt-oss, từ 256: kết thúc, `start`, `channel`, `message`, `end`, `call`,
/// `constrain`.
pub(crate) fn turn_fixture(name: &str) -> (Tokenizer, TurnMarks) {
    let names = ["<eos>", "<s>", "<c>", "<m>", "<e>", "<|call|>", "<k>"];
    let tok = fixture_with(name, &names.map(|name| (name, 3)));
    let marks = TurnMarks {
        start: 257,
        channel: 258,
        message: 259,
        end: 260,
        call: 261,
    };
    (tok, marks)
}

/// ID của `text`, mỗi thẻ `<...>` là một token.
pub(crate) fn turn_ids(text: &str) -> Vec<u32> {
    let names = ["<eos>", "<s>", "<c>", "<m>", "<e>", "<call>", "<k>"];
    let mut ids = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.bytes().next() {
        let tag = names.iter().position(|name| rest.starts_with(name));
        ids.push(tag.map_or(first.into(), |at| 256 + at as u32));
        rest = rest.get(tag.map_or(1, |at| names[at].len())..).unwrap();
    }
    ids
}

/// (suy nghĩ, chữ ra, tên các tool được gọi, còn muốn token nữa không, chưa có câu trả lời)
type Heard = (String, String, Vec<String>, bool, bool);

#[test]
fn turns_are_split_by_channel_and_recipient() {
    let (tok, marks) = turn_fixture("turns");
    let read = |start, text: &str| -> Heard {
        let mut answer = Answer::new(&tok, HideSpecial, View::Turns(marks, start));
        let (mut out, mut called, mut more) = (String::new(), Vec::new(), true);
        for id in turn_ids(text) {
            more = answer.push(id, &mut out).unwrap();
            called.extend(answer.take_call());
            if !more {
                break;
            }
        }
        let silent = answer.finish(&mut out).unwrap().is_some();
        (answer.thinking, out, called, more, silent)
    };
    let heard = |think: &str, out: &str, called: &[&str], more, silent| -> Heard {
        let called = called.iter().map(|name| name.to_string()).collect();
        (think.into(), out.into(), called, more, silent)
    };
    use TurnStart::{Answer as Says, Head, Think};
    for (start, text, want) in [
        (
            Think,
            "A<e><s>assistant<c>final<m>B<eos>C",
            heard("A", "B", &[], false, false),
        ),
        (Says, "B<eos>", heard("", "B", &[], false, false)),
        (Think, "A", heard("A", "", &[], true, true)),
        (Think, "A<e><s>assis", heard("A", "", &[], true, true)),
        (
            Think,
            "A<e><s>assistant<c>commentary to=functions.now <k>json<m>{}<call>",
            heard("A", "{}", &["now"], false, false),
        ),
        // Dạng của template, và không có dấu cách trước `<k>`.
        (
            Head,
            " to=functions.now<c>commentary json<m>{}<call>",
            heard("", "{}", &["now"], false, false),
        ),
        (
            Head,
            "<c>commentary to=functions.now<k>json<m>{}",
            heard("", "{}", &["now"], true, false),
        ),
        // Chữ nói trước ở `commentary`, nghĩ thêm, rồi câu trả lời.
        (
            Head,
            "<c>commentary<m>X<e><s>assistant<c>analysis<m>Y<e><s>assistant<c>final<m>Z",
            heard("Y", "X\n\nZ", &[], true, false),
        ),
        // Lời gọi đóng bằng `<e>` thì cũng dừng.
        (
            Head,
            "<c>commentary to=functions.a<m>{}<e>x",
            heard("", "{}", &["a"], false, false),
        ),
    ] {
        assert_eq!(read(start, text), want, "{text}");
    }
}
