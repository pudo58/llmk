use super::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

struct TempGguf(PathBuf);

impl TempGguf {
    fn write(name: &str, bytes: &[u8]) -> Self {
        let dir = std::env::temp_dir().join(format!("llmk-strings-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let file = Self(dir.join("test.gguf"));
        fs::write(&file.0, bytes).unwrap();
        file
    }
}

impl Drop for TempGguf {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = fs::remove_dir(self.0.parent().unwrap());
    }
}

fn strings(items: &[&str]) -> OutValue {
    OutValue::StrArray(items.iter().map(|s| (*s).to_owned()).collect())
}

#[test]
fn keeps_only_selected_payload_and_preserves_index() {
    let tokens = ["", "Việt Nam", "🙂", "Ġ"];
    let meta = [
        ("tokens".into(), strings(&tokens)),
        ("merges".into(), strings(&["Ġ Ġ"])),
        ("empty".into(), strings(&[])),
        ("general.alignment".into(), OutValue::U32(64)),
        ("types".into(), OutValue::I32Array(vec![1, 2, 3, 4])),
        ("model".into(), OutValue::Str("gpt2".into())),
        ("nfc".into(), OutValue::Bool(true)),
    ];
    let weight = TensorOut {
        name: "token_embd.weight".into(),
        dims: vec![2, 4],
        ty: GgmlType::F32,
        data: vec![0; 32],
    };
    let raw = write_gguf(&meta, &[weight]).unwrap();
    let file = TempGguf::write("index", &raw);
    let plain = open(&file.0).unwrap();
    let mut kept = open_with_strings(&file.0, &["tokens", "empty", "types"]).unwrap();
    assert_eq!(kept.meta_strings("tokens").unwrap(), tokens);
    assert!(kept.meta_strings("empty").unwrap().is_empty());
    assert!(plain.meta_strings("empty").unwrap().is_empty());
    assert!(matches!(
        kept.meta_strings("merges"),
        Err(GgufError::SkippedStringArray(_))
    ));
    assert_eq!(
        plain.metadata[0].1,
        MetaValue::Array {
            elem: 8,
            len: 4,
            bytes: vec![]
        }
    );
    assert_eq!(
        kept.metadata[1].1,
        MetaValue::Array {
            elem: 8,
            len: 1,
            bytes: vec![]
        }
    );
    let MetaValue::Array { bytes, .. } = &mut kept.metadata[0].1 else {
        panic!("thiếu mảng tokens");
    };
    let mut expected = Vec::new();
    for token in tokens {
        expected.extend_from_slice(&(token.len() as u64).to_le_bytes());
        expected.extend_from_slice(token.as_bytes());
    }
    assert_eq!(*bytes, expected);
    bytes.clear();
    assert_eq!(kept.metadata, plain.metadata);
    assert_eq!(kept.tensors, plain.tensors);
    assert_eq!(kept.alignment, plain.alignment);
    assert_eq!(kept.data_start, plain.data_start);
    assert_eq!(kept.file_len, plain.file_len);
    assert_eq!(kept.version, plain.version);
}

#[test]
fn scalar_bool_and_string_lookup_errors() {
    let meta = [
        ("on".into(), OutValue::Bool(true)),
        ("off".into(), OutValue::Bool(false)),
        ("flags".into(), OutValue::BoolArray(vec![true])),
        ("tokens".into(), strings(&["x"])),
    ];
    let file = TempGguf::write("lookup", &write_gguf(&meta, &[]).unwrap());
    let index = open(&file.0).unwrap();
    assert_eq!(index.meta_bool("on"), Some(true));
    assert_eq!(index.meta_bool("off"), Some(false));
    assert_eq!(index.meta_bool("flags"), None);
    assert_eq!(index.meta_bool("missing"), None);
    assert!(matches!(
        index.meta_strings("missing"),
        Err(GgufError::MissingMeta(_))
    ));
    for key in ["on", "flags"] {
        assert!(matches!(
            index.meta_strings(key),
            Err(GgufError::ExpectedStringArray(_))
        ));
    }
    assert!(matches!(
        index.meta_strings("tokens"),
        Err(GgufError::SkippedStringArray(_))
    ));
}

#[test]
fn shared_budget_includes_prefixes() {
    let meta = [
        ("a".into(), strings(&[""])),
        ("b".into(), strings(&["x", "y"])),
    ];
    let file = TempGguf::write("budget", &write_gguf(&meta, &[]).unwrap());
    let keys = ["a", "b"];
    let index = read::open_with_limit(&file.0, &keys, 26).unwrap();
    assert_eq!(index.meta_strings("a").unwrap(), [""]);
    assert_eq!(index.meta_strings("b").unwrap(), ["x", "y"]);
    assert!(matches!(
        read::open_with_limit(&file.0, &keys, 25),
        Err(GgufError::Limit(_))
    ));
    read::open_with_limit(&file.0, &["b"], 18).unwrap();
    read::open_with_limit(&file.0, &[], 0).unwrap();
}

fn sample() -> (Vec<u8>, usize) {
    let raw = write_gguf(&[("tokens".into(), strings(&["abc", "def"]))], &[]).unwrap();
    let start = raw.windows(3).position(|w| w == b"abc").unwrap();
    (raw, start)
}

#[test]
fn checks_utf8_only_when_borrowing_strings() {
    let (mut raw, start) = sample();
    raw[start] = 0xff;
    let file = TempGguf::write("utf8", &raw);
    open(&file.0).unwrap();
    let index = open_with_strings(&file.0, &["tokens"]).unwrap();
    assert!(matches!(index.meta_strings("tokens"), Err(GgufError::Utf8)));
}

#[test]
fn truncated_string_fails_during_open() {
    let (raw, start) = sample();
    let file = TempGguf::write("short", &raw[..start + 2]);
    for keys in [&[][..], &["tokens"][..]] {
        assert!(matches!(
            open_with_strings(&file.0, keys),
            Err(GgufError::Io(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof
        ));
    }
}

#[test]
fn string_limit_also_applies_to_kept_arrays() {
    let (mut raw, start) = sample();
    let len = llmk_consts::engine::gguf::read::MAX_STRING + 1;
    raw[start - 8..start].copy_from_slice(&len.to_le_bytes());
    let file = TempGguf::write("long", &raw);
    assert!(matches!(open(&file.0), Err(GgufError::Limit(_))));
    assert!(matches!(
        open_with_strings(&file.0, &["tokens"]),
        Err(GgufError::Limit(_))
    ));
}

#[test]
fn nested_strings_do_not_consume_budget() {
    let (mut raw, start) = sample();
    // Bọc mảng hiện có trong một mảng có đúng một phần tử.
    let elem = start - 8 - 8 - 4;
    raw.splice(
        elem..elem,
        9u32.to_le_bytes().into_iter().chain(1u64.to_le_bytes()),
    );
    let file = TempGguf::write("nested", &raw);
    let index = read::open_with_limit(&file.0, &["tokens"], 0).unwrap();
    assert_eq!(
        index.metadata[0].1,
        MetaValue::Array {
            elem: 9,
            len: 1,
            bytes: vec![]
        }
    );
}

#[test]
fn malformed_payloads_have_distinct_errors() {
    let (raw, _) = sample();
    let file = TempGguf::write("malformed", &raw);
    let mut index = open_with_strings(&file.0, &["tokens"]).unwrap();
    let mut parse = |len, bytes| {
        index.metadata[0].1 = MetaValue::Array {
            elem: 8,
            len,
            bytes,
        };
        index.meta_strings("tokens").unwrap_err()
    };
    for data in [
        vec![0; 7],
        1u64.to_le_bytes().to_vec(),
        u64::MAX.to_le_bytes().to_vec(),
    ] {
        assert!(matches!(
            parse(1, data),
            GgufError::StringLength { index: 0, .. }
        ));
    }
    assert!(matches!(
        parse(1, vec![0; 9]),
        GgufError::TrailingBytes { extra: 1, .. }
    ));
    assert!(matches!(
        parse(u64::MAX, vec![0; 8]),
        GgufError::StringCount { got: 1, .. }
    ));
}

#[test]
#[ignore = "cần GGUF Qwen3.6 trong LLMK_QWEN36_GGUF"]
fn qwen36_real_strings() {
    let path = llmk_env::QWEN36_GGUF.os().expect("thiếu LLMK_QWEN36_GGUF");
    let keys = ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"];
    let start = Instant::now();
    let index = open_with_strings(Path::new(&path), &keys).unwrap();
    println!("Thời gian mở GGUF: {:?}", start.elapsed());
    let tokens = index.meta_strings(keys[0]).unwrap();
    let merges = index.meta_strings(keys[1]).unwrap();
    assert_eq!(tokens.len(), 248_320);
    assert_eq!(merges.len(), 247_587);
    assert_eq!(tokens[0], "!");
    assert_eq!(merges[0], "Ġ Ġ");
}
