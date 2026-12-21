//! Mục 4 PLAN_V3: bảng expert trên card (L16, GPU chọn expert) phải luôn khớp bảng host của
//! runtime: qua prefill, làm nóng cache, chèn, đuổi, dùng lại slot, lượt kiểm nhiều token có
//! cuộn lại, sau `reset` và khi mở lại decoder. Ô trỏ sai thì card nhân với trọng số của expert khác mà
//! không báo lỗi, nên test so từng ô sau mỗi bước.
//!
//! Chạy dưới nhiều cấu hình (docs/PLAN_V3.md mục 4): mặc định (VRAM đầy thì đuổi),
//! `LLMK_GPU_EXPERT_CAP=64` (đuổi và dùng lại slot liên tục), thêm `LLMK_GPU_G1=2`, và
//! `LLMK_GPU_VRAM_LIMIT` (thiếu VRAM thật trong lúc prefill và decode).
#![cfg(any(windows, target_os = "linux"))]
use llmk_decoder::GreedyDecoder;
use std::path::PathBuf;

const PREFILL_BATCH: usize = 4096;

fn fixture() -> Vec<u32> {
    [
        include_str!("../../../ref/fixtures/d0/vi.txt"),
        include_str!("../../../ref/fixtures/d0/dialog.txt"),
    ]
    .iter()
    .flat_map(|text| text.split_whitespace().map(|s| s.parse().unwrap()))
    .collect()
}

fn check(dec: &mut GreedyDecoder, tag: &str) -> usize {
    match dec.gpu_expert_table_check() {
        Some(Ok(held)) => held,
        Some(Err(err)) => panic!("{tag}: {err}"),
        None => panic!("{tag}: decoder không chạy GPU"),
    }
}

fn prefill(dec: &mut GreedyDecoder, prompt: &[u32]) {
    let mut last_batched = false;
    for part in prompt.chunks(PREFILL_BATCH) {
        last_batched = part.len() > 1 && dec.prefill_batch(part).unwrap();
        if !last_batched {
            for &id in part {
                dec.step_token(id, false).unwrap();
            }
        }
    }
    if last_batched {
        dec.prefill_warm().unwrap();
    }
}

#[test]
#[ignore = "LLMK_GGUF, CUDA (see docs/PLAN_V3.md mục 4)"]
fn expert_table_matches_host() {
    let model = PathBuf::from(llmk_env::GGUF.os().expect("LLMK_GGUF"));
    let prompt = fixture();
    let (&last, head) = prompt.split_last().unwrap();
    let open = || GreedyDecoder::open_mode(&model, 8 << 30, 0, true).unwrap();
    let mut dec = open();
    for round in 0..3 {
        // Vòng 1 dùng lại decoder sau `reset`, vòng 2 mở decoder mới (mở lại runtime).
        match round {
            1 => dec.reset().unwrap(),
            2 => {
                drop(dec);
                dec = open();
            }
            _ => {}
        }
        prefill(&mut dec, head);
        let mut held = check(&mut dec, &format!("vòng {round}, sau prefill"));
        let mut seen = vec![last];
        let mut cur = last;
        let mut passes = 0;
        for step in 0..96 {
            let tag = format!("vòng {round}, bước {step}");
            if step % 8 == 7 {
                // Lượt kiểm: đoán lại đoạn vừa sinh, thường sai ở giữa nên phải cuộn lại.
                let draft: Vec<u32> = seen[seen.len().saturating_sub(6)..].to_vec();
                let ids = dec.generate_verified(cur, &draft).unwrap();
                cur = *ids.last().unwrap();
                seen.extend(&ids);
                passes += 1;
            } else {
                cur = dec.generate_next(cur).unwrap();
                seen.push(cur);
            }
            held = check(&mut dec, &tag);
        }
        println!(
            "vòng {round}: {} token sau prompt, {passes} lượt kiểm, {held} expert trên card",
            seen.len() - 1
        );
        assert!(held > 0, "vòng {round}: không expert nào lên card");
    }
}
