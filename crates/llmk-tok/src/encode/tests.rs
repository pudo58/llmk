use super::*;
use crate::tests::{byte_tokens, open_fixture};
use SpecialPolicy::*;
use llmk_core::OutValue;

fn tiny(pre: &str, normal: Vec<String>, rules: Vec<String>, special: &[(&str, i32)]) -> Tokenizer {
    let mut tokens = byte_tokens();
    tokens.extend(normal);
    let eos = tokens.len() as u32;
    let mut types = vec![1; tokens.len()];
    for &(name, kind) in special {
        tokens.push(name.into());
        types.push(kind);
    }
    open_fixture(&[
        (
            "general.architecture".into(),
            OutValue::Str("qwen35moe".into()),
        ),
        (MODEL.into(), OutValue::Str("gpt2".into())),
        (PRE.into(), OutValue::Str(pre.into())),
        (TOKENS.into(), OutValue::StrArray(tokens)),
        (TOKEN_TYPE.into(), OutValue::I32Array(types)),
        (MERGES.into(), OutValue::StrArray(rules)),
        (EOS.into(), OutValue::U32(eos)),
        (NFC.into(), OutValue::Bool(true)),
        (ADD_BOS.into(), OutValue::Bool(false)),
        (ADD_EOS.into(), OutValue::Bool(false)),
    ])
}

fn isolated(pre: &str) -> Tokenizer {
    tiny(
        pre,
        ["bc", "ab", "aa", "abc", "xyz"].map(String::from).into(),
        ["a b", "b c", "a a"].map(String::from).into(),
        &[("<|im_end|>", 3), ("<|endoftext|>", 3)],
    )
}

fn encode(tok: &Tokenizer, text: &str, special: SpecialPolicy) -> Vec<u32> {
    tok.encode(
        text,
        EncodeOptions {
            special,
            max_ids: None,
        },
    )
    .unwrap()
}

#[test]
fn profile_rank_and_ties() {
    for pre in ["qwen4", "qwen35"] {
        let tok = isolated(pre);
        assert_eq!(tok.vocab_len(), 263);
        let raw = |text| tok.encode(text, EncodeOptions::default()).unwrap();
        if pre == "qwen4" {
            assert_eq!(raw("abc"), [259]);
            assert_eq!(raw("xyz"), [260]);
        } else {
            assert_eq!(raw("abc"), [257, 99]);
            assert_eq!(raw("xyz"), [120, 121, 122]);
        }
        assert_eq!(raw("abcd"), [257, 99, 100]);
        assert_eq!(raw("aaa"), [258, 97]);
        assert_eq!(raw("e\u{301}"), [101, 204, 129]);
        assert_eq!(raw(&"a".repeat(8192)), vec![258; 4096]);
    }
}

#[test]
fn split_and_special_boundaries() {
    for pre in ["qwen4", "qwen35"] {
        let tok = tiny(
            pre,
            ["12", "ab", "abc", "ĠĠ"].map(String::from).into(),
            ["1 2", "a b", "ab c", "Ġ Ġ"].map(String::from).into(),
            &[("<end>", 3), ("x", 4)],
        );
        assert_eq!(
            encode(&tok, "12abcxabc12", User),
            [49, 50, 258, 261, 258, 49, 50]
        );
        assert_eq!(encode(&tok, "axb", All), [97, 261, 98]);
        assert_eq!(encode(&tok, &" ".repeat(8192), Literal), vec![259; 4096]);
    }
}

#[test]
fn special_names() {
    let tok = tiny(
        "qwen4",
        vec!["ab".into()],
        vec!["a b".into()],
        &[
            ("<|end|>", 3),
            ("<think>", 4),
            ("[PAD0]", 5),
            ("xy", 4),
            ("xyz", 3),
            ("yzab", 4),
            ("ệ", 4),
        ],
    );
    let plain = |text: &str| text.bytes().map(u32::from).collect::<Vec<_>>();
    let text = "<|end|><think>ệ<|end|>";
    assert_eq!(
        tok.encode(text, EncodeOptions::default()).unwrap(),
        plain(text)
    );
    assert_eq!(encode(&tok, text, All), [257, 258, 263, 257]);
    assert_eq!(
        encode(&tok, text, User),
        [plain("<|end|>"), vec![258, 263], plain("<|end|>")].concat()
    );
    assert_eq!(encode(&tok, "yzab", User), [262]);
    assert_eq!(encode(&tok, "xyzab", All), [261, 256]);
    assert_eq!(encode(&tok, "xyzab", User), [260, 122, 256]);
    assert_eq!(encode(&tok, "xyzab", Literal), [120, 121, 122, 256]);
    assert_eq!(encode(&tok, "<|<think>ab", All), [60, 124, 258, 256]);
    for policy in [All, User, Literal] {
        for sample in ["<|", "<|end|", "[PAD0]", "<Think>", "<|END|>"] {
            assert_eq!(encode(&tok, sample, policy), plain(sample));
        }
    }
}

#[test]
fn id_limit_counts_final_ids() {
    let tok = isolated("qwen4");
    let run = |text, limit| {
        tok.encode(
            text,
            EncodeOptions {
                special: All,
                max_ids: Some(limit),
            },
        )
    };
    assert!(run("", 0).unwrap().is_empty());
    assert_eq!(run("abc<|im_end|>aaa", 4).unwrap(), [259, 261, 258, 97]);
    for (text, limit) in [
        ("z", 0),
        ("abc", 0),
        ("abc<|im_end|>", 1),
        ("abc<|im_end|>aaa", 3),
    ] {
        let err = run(text, limit).unwrap_err();
        assert!(matches!(err, TokError::TooManyIds { limit: n } if n == limit));
        assert!(err.to_string().contains(&limit.to_string()));
    }
}

fn random(mut seed: u32) -> impl FnMut(usize) -> usize {
    move |bound| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % bound
    }
}

/// Mọi từ dài 2 đến 4 trên bảng abc và mọi cách chia đôi, kể cả nhiều cặp cùng đích.
fn shuffled_vocab(next: &mut impl FnMut(usize) -> usize) -> Tokenizer {
    let mut words = Vec::new();
    let mut rules = Vec::new();
    for len in 2..=4 {
        for mut code in 0..3usize.pow(len) {
            let word: String = (0..len)
                .map(|_| {
                    let c = b"abc"[code % 3] as char;
                    code /= 3;
                    c
                })
                .collect();
            for i in 1..word.len() {
                rules.push(format!("{} {}", &word[..i], &word[i..]));
            }
            words.push(word);
        }
    }
    for i in (1..rules.len()).rev() {
        rules.swap(i, next(i + 1));
    }
    tiny("qwen35", words, rules, &[("<end>", 3)])
}

fn slow(tok: &Tokenizer, text: &str) -> Vec<u32> {
    let mut ids: Vec<_> = text.bytes().map(|b| tok.byte_id(b)).collect();
    while let Some((_, i, out)) = ids
        .windows(2)
        .enumerate()
        .filter_map(|(i, p)| tok.merge(p[0], p[1]).map(|(rank, out)| (rank, i, out)))
        .min()
    {
        ids[i] = out;
        ids.remove(i + 1);
    }
    ids
}

#[test]
fn heap_matches_linear_scan() {
    let mut next = random(0x5703_abce);
    let tok = shuffled_vocab(&mut next);
    for i in 0..5000 {
        let text: String = (0..1 + next(48)).map(|_| b"abc"[next(3)] as char).collect();
        assert_eq!(
            encode(&tok, &text, Literal),
            slow(&tok, &text),
            "mẫu {i}, {text}"
        );
    }
}

#[test]
fn literal_round_trip() {
    let mut next = random(0x8509_23fe);
    let models = [isolated("qwen4"), isolated("qwen35")];
    let parts = [
        "a",
        "b",
        "abc",
        "aaa",
        "xyz",
        "0",
        " ",
        "\r\n",
        "\0",
        "\t",
        "<|im_end|>",
        "<|endoftext|>",
        "<|",
        "e\u{301}",
        "ệ",
        "👩🏽‍💻",
        "中",
        "١",
        "\u{a0}",
    ];
    for case in 0..10_000 {
        let mut text = String::new();
        for _ in 0..next(48) {
            text.push_str(parts[next(parts.len())]);
        }
        for tok in &models {
            let ids = tok.encode(&text, EncodeOptions::default()).unwrap();
            assert!(ids.iter().all(|&id| tok.token_type(id).unwrap() == NORMAL));
            assert_eq!(
                tok.decode_bytes(&ids, DisplayPolicy::Keep).unwrap(),
                text.as_bytes(),
                "mẫu {case}"
            );
        }
    }
}
