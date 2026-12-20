use super::*;
use DisplayPolicy::{HideSpecial, Keep};
use llmk_consts::tok::{EOS, GPT2_BYTE, MERGES, MODEL, PRE, TOKEN_TYPE, TOKENS};
use llmk_core::{OutValue, write_gguf};

fn fixture(name: &str) -> Tokenizer {
    let mut tokens = vec![String::new(); 256];
    for (code, byte) in GPT2_BYTE.iter().enumerate() {
        if let Some(b) = byte {
            tokens[*b as usize] = char::from_u32(code as u32).unwrap().to_string();
        }
    }
    tokens.extend(["<|im_end|>", "</think>", "<think>", "ĊĊ"].map(String::from));
    let mut kinds = vec![1; 256];
    kinds.extend([3, 4, 4, 1]);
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
