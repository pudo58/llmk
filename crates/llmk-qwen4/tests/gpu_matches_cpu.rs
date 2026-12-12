//! Đường `--gpu` so với CPU activation f32 (`LLMK_ACT_F32=1`), teacher-forced.
//! Cả hai không lượng tử hoá activation, nên chỉ khác thứ tự cộng: logit phải rất sát.
//!
//! `LLMK_GGUF=... LLMK_ACT_F32=1 cargo test --release -p llmk-qwen4 --test gpu_matches_cpu -- --ignored --nocapture`

use std::path::{Path, PathBuf};

use llmk_qwen4::{GreedyDecoder, argmax_greedy};

const PROMPT: [u32; 12] = [
    9707, 11, 1879, 525, 498, 3351, 30, 358, 2776, 1661, 311, 1492,
];
const STEPS: usize = 32;
/// Sai khác logit tuyệt đối tối đa cho phép, trên toàn vocab.
const MAX_ABS: f32 = 0.05;

fn open(model: &Path, ram: u64, gpu: bool) -> GreedyDecoder {
    GreedyDecoder::open_mode(model, ram, 0, gpu).unwrap()
}

#[test]
#[ignore = "cần LLMK_GGUF, LLMK_ACT_F32=1 và GPU"]
fn gpu_logits_track_cpu_f32() {
    assert!(
        std::env::var_os("LLMK_ACT_F32").is_some_and(|v| v == "1"),
        "đặt LLMK_ACT_F32=1 để CPU cũng dùng activation f32"
    );
    let model = PathBuf::from(std::env::var("LLMK_GGUF").expect("LLMK_GGUF"));
    let ram: u64 = std::env::var("LLMK_RAM")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24_u64 * 1024 * 1024 * 1024);
    // CPU chạy trước: GPU là trạng thái toàn tiến trình, bật rồi thì đường CPU cũng thấy.
    // CPU sinh greedy STEPS token sau prompt; GPU được ép đọc đúng chuỗi đó.
    let mut ids = PROMPT.to_vec();
    let mut cpu = Vec::new();
    let mut dec = open(&model, ram, false);
    let mut i = 0;
    while i < ids.len() {
        let logits = dec.next_logits(ids[i]).unwrap();
        if i + 1 == ids.len() && ids.len() < PROMPT.len() + STEPS {
            ids.push(argmax_greedy(&logits));
        }
        cpu.push(logits);
        i += 1;
    }
    drop(dec);
    let mut dec = open(&model, ram, true);
    let gpu: Vec<Vec<f32>> = ids.iter().map(|&id| dec.next_logits(id).unwrap()).collect();
    let mut worst = 0f32;
    let mut agree = 0;
    for (step, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        let diff = c.iter().zip(g).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let same = argmax_greedy(c) == argmax_greedy(g);
        agree += usize::from(same);
        worst = worst.max(diff);
        eprintln!(
            "bước {step:>2}: max |Δlogit| {diff:.5} top-1 {}",
            if same { "trùng" } else { "KHÁC" }
        );
    }
    eprintln!("trùng top-1 {agree}/{}, max |Δlogit| {worst:.5}", cpu.len());
    assert!(worst < MAX_ABS, "GPU lệch CPU-f32 {worst} ≥ {MAX_ABS}");
}
