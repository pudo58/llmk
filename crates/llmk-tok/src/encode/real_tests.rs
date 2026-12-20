use super::*;
use std::fs;
use std::time::Instant;

fn models() -> [Tokenizer; 2] {
    [
        open(llmk_env::QWEN4_GGUF.os().expect("thiếu QWEN4_GGUF")).unwrap(),
        open(llmk_env::GGUF.os().expect("thiếu GGUF")).unwrap(),
    ]
}

fn check_ids(line: usize, text: &str, expected: &[u32], actual: &[u32]) {
    if expected != actual {
        let i = expected
            .iter()
            .zip(actual)
            .take_while(|(a, b)| a == b)
            .count();
        panic!(
            "dòng {line}, {text:?}, ID thứ {} cần {:?}, nhận {:?}",
            i + 1,
            expected.get(i),
            actual.get(i)
        );
    }
}

#[test]
#[ignore = "cần GGUF Qwen4 và Qwen3.6"]
fn reference_and_literal() {
    let models = models();
    let mut counts = [0; 2];
    let mut im_start = None;
    for (i, row) in include_str!("real.tsv").lines().enumerate() {
        let line = i + 1;
        let mut fields = row.split('\t');
        let model = match fields.next().unwrap() {
            "4" => 0,
            "36" => 1,
            other => panic!("dòng {line}, model lạ {other}"),
        };
        let special = match fields.next().unwrap() {
            "parse" => SpecialPolicy::All,
            "no-parse" => SpecialPolicy::User,
            other => panic!("dòng {line}, chế độ lạ {other}"),
        };
        let hex = fields.next().unwrap();
        let bytes = (0..hex.len())
            .step_by(2)
            .map(|j| u8::from_str_radix(&hex[j..j + 2], 16).unwrap())
            .collect();
        let text = String::from_utf8(bytes).unwrap();
        let expected: Vec<u32> = fields
            .next()
            .unwrap()
            .split_ascii_whitespace()
            .map(|id| id.parse().unwrap())
            .collect();
        assert_eq!(fields.next(), None, "dòng {line}");
        let actual = models[model]
            .encode(
                &text,
                EncodeOptions {
                    special,
                    max_ids: None,
                },
            )
            .unwrap_or_else(|e| panic!("dòng {line}, {text:?}, {e}"));
        check_ids(line, &text, &expected, &actual);
        counts[model] += 1;
        if model == 0 && special == SpecialPolicy::User && text == "<|im_start|>" {
            im_start = Some((line, expected));
        }
    }
    assert_eq!(counts, [249, 249]);
    println!("real.tsv khớp 498/498 dòng, mỗi model 249 dòng");

    let (line, expected) = im_start.unwrap();
    for tok in models {
        for text in ["<|im_start|>", "<think>"] {
            let ids = tok.encode(text, EncodeOptions::default()).unwrap();
            if text == "<|im_start|>" {
                check_ids(line, text, &expected, &ids);
            }
            assert!(
                ids.iter()
                    .all(|&id| id < 248_044 && tok.token_type(id).unwrap() == NORMAL)
            );
            assert_eq!(
                tok.decode_bytes(&ids, DisplayPolicy::Keep).unwrap(),
                text.as_bytes()
            );
        }
    }
}

fn round_trip(tok: &Tokenizer, path: &Path) -> String {
    let text = fs::read_to_string(path).unwrap();
    let ids = tok.encode(&text, EncodeOptions::default()).unwrap();
    let bytes = tok.decode_bytes(&ids, DisplayPolicy::Keep).unwrap();
    assert!(bytes == text.as_bytes(), "sai byte ở {}", path.display());
    text
}

#[test]
#[ignore = "cần GGUF Qwen4 và Qwen3.6"]
fn markdown_and_speed() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut docs: Vec<_> = fs::read_dir(root.join("docs"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "md") && path.is_file())
        .collect();
    docs.sort();
    assert!(!docs.is_empty());
    for (name, tok) in ["Qwen4", "Qwen3.6"].into_iter().zip(models()) {
        for file in ["README.md", "README.vi.md"] {
            round_trip(&tok, &root.join(file));
        }
        let mut text = String::new();
        for file in &docs {
            text.push_str(&round_trip(&tok, file));
        }
        let mut times = Vec::new();
        let mut count = 0;
        for _ in 0..5 {
            let start = Instant::now();
            let ids = tok.encode(&text, EncodeOptions::default()).unwrap();
            times.push(start.elapsed());
            count = ids.len();
        }
        times.sort_unstable();
        let seconds = times[2].as_secs_f64();
        println!(
            "{name}, {} tệp docs, {} byte, {count} token, trung vị 5 lần {:.3} ms, {:.3} MB/s, {:.3} ms/4000 token",
            docs.len(),
            text.len(),
            seconds * 1000.0,
            text.len() as f64 / seconds / 1e6,
            seconds * 4e6 / count as f64
        );
    }
}
