use super::*;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

pub(super) fn models() -> [Tokenizer; 2] {
    [
        open(llmk_env::QWEN4_GGUF.os().expect("thiếu QWEN4_GGUF")).unwrap(),
        open(llmk_env::QWEN36_GGUF.os().expect("thiếu LLMK_QWEN36_GGUF")).unwrap(),
    ]
}

pub(super) fn markdown_files() -> ([PathBuf; 3], Vec<PathBuf>) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let readmes = ["README.md", "README.vi.md", "README.zh-CN.md"].map(|file| root.join(file));
    let mut docs: Vec<_> = fs::read_dir(root.join("docs"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "md") && path.is_file())
        .collect();
    docs.sort();
    assert!(!docs.is_empty());
    (readmes, docs)
}

fn check_model(path: PathBuf, profile: Profile, controls: usize, users: usize) {
    let mut times = Vec::new();
    for _ in 0..5 {
        let start = Instant::now();
        let tok = open(&path).unwrap();
        times.push(start.elapsed());
        if times.len() == 1 {
            check_tables(&tok, profile, controls, users);
            let bytes = tok.pieces.capacity()
                + tok.types.capacity()
                + tok.offsets.capacity() * size_of::<u32>()
                + tok.whole.capacity() * size_of::<u32>()
                + tok.specials.iter().map(Vec::capacity).sum::<usize>() * size_of::<u32>()
                + tok.merges.capacity() * size_of::<Merge>();
            println!("{}: các Vec thường trú {bytes} byte", path.display());
        }
    }
    times.sort_unstable();
    println!("Trung vị mở và dựng bảng {:?} (5 lần: {times:?})", times[2]);
}

fn check_tables(tok: &Tokenizer, profile: Profile, controls: usize, users: usize) {
    assert_eq!(tok.profile(), profile);
    assert_eq!(tok.vocab_len(), 248_320);
    let count = |kind| tok.types.iter().filter(|&&k| k == kind).count();
    assert_eq!(count(NORMAL), 248_044);
    assert_eq!(count(CONTROL), controls);
    assert_eq!(count(USER_DEFINED), users);
    assert_eq!(count(UNUSED), 243);
    assert_eq!(tok.eos_id(), 248_046);
    assert_eq!(tok.merges.len(), 247_587);
    let left = tok.whole("處".as_bytes()).unwrap();
    let right = tok.whole("理".as_bytes()).unwrap();
    assert_eq!(tok.merge(left, right), Some((104_072, 104_329)));
    assert_eq!(tok.whole("俱乐部".as_bytes()), Some(104_328));

    let check = |ids: &[u32], text: &str| {
        assert_eq!(
            tok.decode_bytes(ids, DisplayPolicy::Keep).unwrap(),
            text.as_bytes()
        );
    };
    check(&[55, 258, 176277, 169932, 28996, 0], "Xin chào Việt Nam!");
    check(
        &[169171, 9008, 239, 102, 9008, 237, 121, 373, 235, 88995, 119],
        "🙂👩🏽‍💻",
    );
    check(&[248045], "<|im_start|>");
}

#[test]
#[ignore = "cần LLMK_QWEN36_GGUF"]
fn qwen36() {
    check_model(
        llmk_env::QWEN36_GGUF
            .os()
            .expect("thiếu LLMK_QWEN36_GGUF")
            .into(),
        Profile {
            pre: Pre::MergeOnly,
            nfc: true,
        },
        27,
        6,
    );
}

#[test]
#[ignore = "cần LLMK_QWEN4_GGUF"]
fn qwen4() {
    check_model(
        llmk_env::QWEN4_GGUF.os().expect("thiếu QWEN4_GGUF").into(),
        Profile {
            pre: Pre::WholeFirst,
            nfc: false,
        },
        33,
        0,
    );
}
