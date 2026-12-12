//! Nghiệm thu mốc 7: 128 token greedy của llama.cpp, so teacher-forced (chỉ máy có GGUF thật).
//! Tiêu chí và lý do ngưỡng: `ref/LLAMACPP_BASELINE.md`.

use std::path::PathBuf;

use llmk_qwen4::{GreedyDecoder, argmax_greedy};

/// Id llama.cpp chọn phải cách top-1 của llmk dưới τ logit. Hai bản đúng (Q8 và f32
/// activation) cách nhau tối đa 1,11 trên 127 bước; τ chừa biên trên mức đó.
const TAU: f32 = 1.5;
/// Ngưỡng sàn tỷ lệ bước trùng top-1. Q8 với f32 trùng 90,6%; lỗi graph làm tụt sâu hơn.
const MIN_AGREE: f64 = 0.85;

#[test]
#[ignore = "cần LLMK_QWEN4_GGUF hoặc LLMK_GGUF, và ref/fixtures/greedy_128_ids.txt"]
fn greedy_128_matches_llamacpp_fixture() {
    let model = std::env::var("LLMK_QWEN4_GGUF")
        .or_else(|_| std::env::var("LLMK_GGUF"))
        .expect("LLMK_QWEN4_GGUF");
    let model = PathBuf::from(model);
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../ref/fixtures/greedy_128_ids.txt");
    if !fixture.is_file() {
        panic!("thiếu {}", fixture.display());
    }
    let want: Vec<u32> = std::fs::read_to_string(&fixture)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(want.len(), 128, "fixture phải có 128 id");
    let ram: u64 = std::env::var("LLMK_RAM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24_u64 * 1024 * 1024 * 1024);
    let mut dec = GreedyDecoder::open(&model, ram, 0).unwrap();

    let steps = want.len() - 1;
    let mut agree = 0usize;
    let mut too_far = Vec::new();
    for i in 0..steps {
        let logits = dec.next_logits(want[i]).unwrap();
        let ours = argmax_greedy(&logits);
        let theirs = want[i + 1];
        let behind = logits[ours as usize] - logits[theirs as usize];
        if ours == theirs {
            agree += 1;
        } else {
            eprintln!("bước {i}: llmk {ours}, llama.cpp {theirs}, cách {behind:.4} logit");
        }
        if behind >= TAU {
            too_far.push((i, ours, theirs, behind));
        }
    }
    let rate = agree as f64 / steps as f64;
    eprintln!("trùng top-1 {agree}/{steps} ({:.1}%)", rate * 100.0);
    assert!(
        too_far.is_empty(),
        "id llama.cpp cách top-1 llmk ≥ {TAU} logit (bước, llmk, llama.cpp, cách): {too_far:?}"
    );
    assert!(
        rate >= MIN_AGREE,
        "trùng top-1 {:.1}% < {:.0}%",
        rate * 100.0,
        MIN_AGREE * 100.0
    );
}
