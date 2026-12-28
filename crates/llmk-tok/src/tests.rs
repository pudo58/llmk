use super::*;
use llmk_core::{GgufError, OutValue, write_gguf};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempGguf(PathBuf);

impl TempGguf {
    fn new(meta: &[(String, OutValue)]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("llmk-tok-{}-{n}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let file = Self(dir.join("tiny.gguf"));
        fs::write(&file.0, write_gguf(meta, &[]).unwrap()).unwrap();
        file
    }
}

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = fs::remove_dir(self.0.parent().unwrap());
    }
}

pub(super) fn open_fixture(meta: &[(String, OutValue)]) -> Tokenizer {
    open(&TempGguf::new(meta).0).unwrap()
}

/// Bảng thuận độc lập với bảng nghịch.
pub(super) fn byte_tokens() -> Vec<String> {
    (0..=255u8)
        .map(|b| {
            let code = match b {
                0..=32 => 0x100 + u32::from(b),
                127..=160 => 0x121 + u32::from(b - 127),
                173 => 0x143,
                _ => u32::from(b),
            };
            char::from_u32(code).unwrap().to_string()
        })
        .collect()
}

pub(super) fn tiny(
    pre: &str,
    normal: Vec<String>,
    rules: Vec<String>,
    special: &[(&str, i32)],
) -> Tokenizer {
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

/// GGUF kiểu SentencePiece: `<unk>`, `<s>`, `</s>`, hai thẻ `[INST]`, 256 byte, rồi `normal` (mảnh, điểm).
pub(super) fn spm_meta(normal: &[(&str, f32)]) -> Vec<(String, OutValue)> {
    let mut tokens: Vec<String> = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"]
        .map(String::from)
        .into();
    let mut types = vec![2, 3, 3, 3, 3];
    tokens.extend((0..=255).map(|b| format!("<0x{b:02X}>")));
    types.resize(tokens.len(), 6);
    let mut scores = vec![0.0; tokens.len()];
    for (piece, score) in normal {
        tokens.push((*piece).into());
        types.push(1);
        scores.push(*score);
    }
    vec![
        (MODEL.into(), OutValue::Str("llama".into())),
        (TOKENS.into(), OutValue::StrArray(tokens)),
        (TOKEN_TYPE.into(), OutValue::I32Array(types)),
        (SCORES.into(), OutValue::F32Array(scores)),
        (BOS.into(), OutValue::U32(1)),
        (EOS.into(), OutValue::U32(2)),
    ]
}

pub(super) fn random(mut seed: u32) -> impl FnMut(usize) -> usize {
    move |bound| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % bound
    }
}

fn tokens() -> Vec<String> {
    // ID của byte b là 255 - b.
    let mut tokens = byte_tokens();
    tokens.reverse();
    tokens.extend(["abc", "ab", "xyz", "Ġa", "<eos>", "Ġ", "xy"].map(String::from));
    tokens
}

fn types() -> Vec<i32> {
    let mut types = vec![1; 260];
    types.extend([3, 4, 5]);
    types
}

fn fixture() -> Vec<(String, OutValue)> {
    vec![
        (MODEL.into(), OutValue::Str("gpt2".into())),
        (PRE.into(), OutValue::Str("qwen4".into())),
        (TOKENS.into(), OutValue::StrArray(tokens())),
        (TOKEN_TYPE.into(), OutValue::I32Array(types())),
        (
            MERGES.into(),
            OutValue::StrArray(vec!["a b".into(), "ab c".into(), "Ġ a".into()]),
        ),
        (EOS.into(), OutValue::U32(260)),
        (ADD_BOS.into(), OutValue::Bool(false)),
        (ADD_EOS.into(), OutValue::Bool(false)),
    ]
}

fn with(key: &str, value: OutValue) -> Result<Tokenizer, TokError> {
    let mut meta = fixture();
    meta.retain(|(k, _)| k != key);
    meta.push((key.into(), value));
    open(&TempGguf::new(&meta).0)
}

fn check_data(err: TokError, key: &str, index: usize, reason: &str) {
    let TokError::Data {
        key: got,
        index: pos,
        detail,
    } = err
    else {
        panic!("lỗi khác dự kiến: {err}");
    };
    assert_eq!((got, pos, detail), (key, index, reason));
}

#[test]
fn unknown_chat_metadata_keeps_raw() {
    let key = llmk_consts::tok::chat::TEMPLATE;
    for tok in [
        open_fixture(&fixture()),
        with(key, OutValue::Str("template lạ".into())).unwrap(),
        with(key, OutValue::StrArray(vec!["a".into()])).unwrap(),
    ] {
        assert_eq!(tok.encode("abc", EncodeOptions::default()).unwrap(), [256]);
        let err = tok.chat("abc", ChatOptions::default()).unwrap_err();
        assert!(err.to_string().contains("template chat chưa hỗ trợ"));
    }
}

#[test]
fn tables_survive_index() {
    let file = TempGguf::new(&fixture());
    let index = llmk_core::open_with_strings(&file.0, &[TOKENS, MERGES]).unwrap();
    let tok = Tokenizer::from_index(&index).unwrap();
    drop(index);
    assert_eq!(
        tok.profile(),
        Profile {
            pre: Pre::WholeFirst,
            nfc: false
        }
    );
    assert_eq!(tok.vocab_len(), 263);
    assert_eq!(tok.eos_id(), 260);
    for b in 0..=255u8 {
        let id = u32::from(255 - b);
        assert_eq!(tok.byte_id(b), id);
        assert_eq!(tok.piece(id).unwrap(), [b]);
        assert_eq!(tok.whole(&[b]), Some(id));
        assert_eq!(tok.token_type(id).unwrap(), 1);
    }
    assert_eq!(tok.merge(158, 157), Some((0, 257)));
    assert_eq!(tok.merge(257, 156), Some((1, 256)));
    assert_eq!(tok.merge(223, 158), Some((2, 259)));
    assert_eq!(tok.merge(157, 158), None);
    assert_eq!(tok.whole(b"xyz"), Some(258));
    assert_eq!(tok.whole(b" a"), Some(259));
    assert_eq!(tok.whole(b"xy"), None);
    assert_eq!(tok.whole(b"<eos>"), None);
    assert_eq!(tok.whole("Ġ".as_bytes()), None);
}

#[test]
fn merge_only_and_nfc() {
    let tok = with(PRE, OutValue::Str("qwen35".into())).unwrap();
    assert_eq!(tok.profile().pre, Pre::MergeOnly);
    let tok = with(PRE, OutValue::Str("qwen2".into())).unwrap();
    assert_eq!(tok.profile().pre, Pre::MergeNoMarks);
    assert_eq!(tok.whole(b"xyz"), Some(258));
    assert!(with(NFC, OutValue::Bool(true)).unwrap().profile().nfc);
}

#[test]
fn decode_across_ids_and_eos() {
    let tok = open(&TempGguf::new(&fixture()).0).unwrap();
    let ids = [256, 260, 261, 262, 259];
    assert_eq!(
        tok.decode_bytes(&ids, DisplayPolicy::Keep).unwrap(),
        "abc<eos>Ġxy a".as_bytes()
    );
    assert_eq!(
        tok.decode_bytes(&ids, DisplayPolicy::HideSpecial).unwrap(),
        b"abc a"
    );
    let text = "ệ🙂";
    let ids: Vec<_> = text.bytes().map(|b| tok.byte_id(b)).collect();
    assert_eq!(
        tok.decode_bytes(&ids, DisplayPolicy::Keep).unwrap(),
        text.as_bytes()
    );
    assert_eq!(
        tok.decode_bytes(&ids[..1], DisplayPolicy::Keep).unwrap(),
        [0xe1]
    );
    for id in [263, u32::MAX] {
        assert!(matches!(tok.piece(id), Err(TokError::InvalidId(i)) if i == id));
        assert!(matches!(tok.token_type(id), Err(TokError::InvalidId(i)) if i == id));
        for policy in [DisplayPolicy::Keep, DisplayPolicy::HideSpecial] {
            assert!(
                matches!(tok.decode_bytes(&[260, id], policy), Err(TokError::InvalidId(i)) if i == id)
            );
        }
    }
}

#[test]
fn rejects_unsupported_settings() {
    for (key, value) in [
        (MODEL, OutValue::Str("bert".into())),
        (PRE, OutValue::Str("qwen".into())),
        (ADD_BOS, OutValue::Bool(true)),
        (ADD_EOS, OutValue::Bool(true)),
    ] {
        assert!(matches!(with(key, value), Err(TokError::Unsupported(k)) if k == key));
    }
}

#[test]
fn rejects_bad_metadata_and_skipped_strings() {
    let index = llmk_core::open(&TempGguf::new(&fixture()).0).unwrap();
    assert!(matches!(Tokenizer::from_index(&index),
        Err(TokError::Gguf(GgufError::SkippedStringArray(k))) if k == TOKENS));
    for key in [MODEL, PRE, TOKEN_TYPE, TOKENS, MERGES, EOS] {
        let mut meta = fixture();
        meta.retain(|(k, _)| k != key);
        assert!(matches!(open(&TempGguf::new(&meta).0), Err(TokError::Missing(k)) if k == key));
    }
    let mut meta = fixture();
    meta.push((PRE.into(), OutValue::Str("qwen35".into())));
    check_data(
        open(&TempGguf::new(&meta).0).unwrap_err(),
        PRE,
        1,
        "lặp khoá",
    );
    check_data(with(NFC, OutValue::U32(1)).unwrap_err(), NFC, 0, "cần bool");
}

#[test]
fn checks_types_and_eos() {
    let mut short = types();
    short.pop();
    check_data(
        with(TOKEN_TYPE, OutValue::I32Array(short)).unwrap_err(),
        TOKEN_TYPE,
        262,
        "số loại khác số token",
    );
    for bad in [-1, 2, 257] {
        let mut kinds = types();
        kinds[17] = bad;
        check_data(
            with(TOKEN_TYPE, OutValue::I32Array(kinds)).unwrap_err(),
            TOKEN_TYPE,
            17,
            "loại token lạ",
        );
    }
    check_data(
        with(EOS, OutValue::U32(263)).unwrap_err(),
        EOS,
        263,
        "EOS ngoài vocab",
    );
    check_data(
        with(EOS, OutValue::U32(261)).unwrap_err(),
        EOS,
        261,
        "EOS phải là control",
    );
}

#[test]
fn checks_byte_coverage_duplicates_and_symbols() {
    for (id, replacement, index, reason) in [
        (255, "zz", 0, "thiếu token cho byte này"),
        (258, "ab", 258, "trùng mảnh thường"),
        (258, "a", 258, "trùng mảnh thường"),
        (258, "🙂", 258, "ký tự ngoài bảng GPT-2"),
        (258, " ", 258, "ký tự ngoài bảng GPT-2"),
    ] {
        let mut items = tokens();
        items[id] = replacement.into();
        check_data(
            with(TOKENS, OutValue::StrArray(items)).unwrap_err(),
            TOKENS,
            index,
            reason,
        );
    }
}

#[test]
fn checks_merge_shape_membership_and_duplicates() {
    for (rule, reason) in [
        ("ab", "thiếu dấu cách"),
        ("a  b", "cần hai vế cách nhau đúng một dấu cách"),
        ("a b c", "cần hai vế cách nhau đúng một dấu cách"),
        (" a", "cần hai vế cách nhau đúng một dấu cách"),
        ("a ", "cần hai vế cách nhau đúng một dấu cách"),
        ("xy z", "thiếu token trái"),
        ("x yz", "thiếu token phải"),
        ("x y", "thiếu token đích"),
        ("a 🙂", "ký tự ngoài bảng GPT-2"),
        ("a b", "trùng cặp merge"),
    ] {
        let rules = OutValue::StrArray(vec!["a b".into(), rule.into()]);
        check_data(with(MERGES, rules).unwrap_err(), MERGES, 1, reason);
    }
}
