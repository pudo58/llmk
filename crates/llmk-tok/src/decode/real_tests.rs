use super::*;
use crate::real_tests::{markdown_files, models};
use std::fs;
use std::time::Instant;

fn strict(tok: &Tokenizer) -> StreamDecoder<'_> {
    tok.stream(DecodeOptions {
        utf8: Utf8Policy::Strict,
        ..DecodeOptions::default()
    })
}

#[test]
#[ignore = "cần LLMK_QWEN4_GGUF và LLMK_QWEN36_GGUF"]
fn emoji_by_id() {
    let ids = [169171, 9008, 239, 102, 9008, 237, 121, 373, 235, 88995, 119];
    let chunks = ["🙂", "", "", "👩", "", "", "🏽", "", "\u{200d}", "", "💻"];
    for tok in models() {
        let mut stream = strict(&tok);
        let mut out = String::new();
        for (id, chunk) in ids.into_iter().zip(chunks) {
            let start = out.len();
            stream.push(id, &mut out).unwrap();
            assert_eq!(&out[start..], chunk, "ID {id}");
        }
        stream.finish(&mut out).unwrap();
        assert_eq!(out, "🙂👩🏽‍💻");
    }
}

fn stream_ids(tok: &Tokenizer, ids: &[u32]) -> String {
    let mut stream = strict(tok);
    let mut out = String::new();
    for &id in ids {
        stream.push(id, &mut out).unwrap();
    }
    stream.finish(&mut out).unwrap();
    out
}

#[test]
#[ignore = "cần LLMK_QWEN4_GGUF và LLMK_QWEN36_GGUF"]
fn markdown_and_speed() {
    let (readmes, docs) = markdown_files();
    for (name, tok) in ["Qwen4", "Qwen3.6"].into_iter().zip(models()) {
        let round_trip = |path: &Path| {
            let text = fs::read_to_string(path).unwrap();
            let ids = tok.encode(&text, EncodeOptions::default()).unwrap();
            assert!(
                stream_ids(&tok, &ids) == text,
                "{name}, sai ở {}",
                path.display()
            );
            text
        };
        for path in &readmes {
            round_trip(path);
        }
        let text: String = docs.iter().map(|path| round_trip(path)).collect();
        let ids = tok.encode(&text, EncodeOptions::default()).unwrap();
        let mut times = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            let out = stream_ids(&tok, &ids);
            times.push(start.elapsed());
            assert!(out == text);
        }
        times.sort_unstable();
        let seconds = times[2].as_secs_f64();
        println!(
            "{name}, {} README và {} tệp docs đạt. Giải theo luồng docs, {} byte, {} token, trung vị 5 lần {:.3} ms, {:.3} MB/s",
            readmes.len(),
            docs.len(),
            text.len(),
            ids.len(),
            seconds * 1000.0,
            text.len() as f64 / seconds / 1e6
        );
    }
}
