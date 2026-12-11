//! Nghiệm thu mốc 7: 128 token greedy vs llama.cpp (chỉ máy có GGUF thật).

use std::path::PathBuf;

use llmk_qwen4::{DecodeRequest, decode};

#[test]
#[ignore = "cần LLMK_GGUF và fixture ref/fixtures/greedy_128_ids.txt"]
fn greedy_128_matches_llamacpp_fixture() {
    let model = std::env::var("LLMK_GGUF").expect("LLMK_GGUF");
    let model = PathBuf::from(model);
    let fixture =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ref/fixtures/greedy_128_ids.txt");
    if !fixture.is_file() {
        panic!("thiếu {}", fixture.display());
    }
    let want: Vec<u32> = std::fs::read_to_string(&fixture)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(want.len(), 128, "fixture phải có 128 id");
    let prompt: Vec<u32> = want[..1].to_vec();
    let ram: u64 = std::env::var("LLMK_RAM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32_u64 * 1024 * 1024 * 1024);
    let out = decode(DecodeRequest {
        model: &model,
        ids: &prompt,
        ctx: 4096,
        max_new: 127,
        ram_bytes: ram,
        state_bytes: 0,
    })
    .unwrap();
    assert_eq!(out.len(), 128);
    assert_eq!(&out[out.len() - 128..], want.as_slice());
}