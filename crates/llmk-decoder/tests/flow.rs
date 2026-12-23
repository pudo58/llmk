//! `LLMK_GPU_FLOW`: token chạy liền phải cho đúng logits của đường thường, từng bit.
//!
//! Card nhỏ không chứa đủ expert, nên test dùng chuỗi chỉ chạm ít expert, chạy lặp tới khi mọi
//! expert của chuỗi đã trên card, rồi ép mức 2 (MoE chạy liền dù card thiếu expert khác).
#![cfg(any(windows, target_os = "linux"))]
use llmk_decoder::GreedyDecoder;
use std::path::PathBuf;

/// Một chuỗi ID cố định (không theo greedy): `lead` token cuối prompt chạy từng token ở mức 0 để
/// expert lẻ sau prefill kịp lên card, `steps` chạy ở mức đang thử.
struct Case {
    name: &'static str,
    prompt: Vec<u32>,
    lead: Vec<u32>,
    steps: Vec<u32>,
    batch: bool,
    levels: &'static [&'static str],
}

fn flow(level: &str) {
    assert!(llmk_env::set_tuned(&llmk_env::GPU_FLOW, level));
}

/// Bit logits của `steps`.
fn run(dec: &mut GreedyDecoder, case: &Case, level: &str) -> Vec<u32> {
    flow("0");
    dec.reset().unwrap();
    if case.batch {
        assert!(dec.prefill_batch(&case.prompt).unwrap());
        dec.prefill_warm().unwrap();
    } else {
        for &id in &case.prompt {
            dec.prefill(id).unwrap();
        }
    }
    for &id in &case.lead {
        dec.prefill(id).unwrap();
    }
    flow(level);
    case.steps
        .iter()
        .flat_map(|&id| dec.next_logits(id).unwrap())
        .map(f32::to_bits)
        .collect()
}

fn check(dec: &mut GreedyDecoder, case: &Case) {
    let name = case.name;
    let mut want = run(dec, case, "0");
    let mut stable = false;
    for pass in 0..8 {
        let next = run(dec, case, "0");
        let diff = next.iter().zip(&want).filter(|(a, b)| a != b).count();
        eprintln!("{name}: lượt {pass} lệch {diff} logits so với lượt trước");
        stable = diff == 0 && pass > 0;
        want = next;
        if stable {
            break;
        }
    }
    assert!(stable, "{name}: đường thường chưa ổn định");
    for &level in case.levels {
        let got = run(dec, case, level);
        let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(diff, 0, "{name}: mức {level} lệch {diff} logits");
        eprintln!("{name}: mức {level} trùng {} logits", want.len());
    }
}

#[test]
#[ignore = "LLMK_GGUF, CUDA, LLMK_GPU_INSERT=8 LLMK_GPU_ADMIT=0 LLMK_GPU_G1=0 (see docs/DECODE_FLOW.md)"]
fn flow_matches_the_waiting_path() {
    let model = PathBuf::from(llmk_env::GGUF.os().unwrap());
    let mut dec = GreedyDecoder::open_mode(&model, 24 << 30, 0, true).unwrap();
    // Attention dense: tối đa 7 token × 40 lớp × 8 expert, vừa cache 8 GiB.
    check(
        &mut dec,
        &Case {
            name: "ngắn",
            prompt: vec![1986, 9134, 374],
            lead: vec![],
            steps: vec![264, 1273, 13, 220],
            batch: false,
            levels: &["1", "2", "0", "2"],
        },
    );
    // Một ID lặp chỉ chạm ít expert. Quá 2.048 vị trí attention là sparse, host chọn block. Ca sau
    // vắt qua mốc đó trong lúc sinh: activation đổi nên router chọn expert mới, chỉ kiểm mức 1.
    let long: [(_, _, &[&str]); 2] = [
        ("dài", 2060, &["1", "2", "0", "2"]),
        ("qua mốc", 2042, &["1", "0", "1"]),
    ];
    for (name, len, levels) in long {
        check(
            &mut dec,
            &Case {
                name,
                prompt: vec![1986; len],
                lead: vec![1986; 4],
                steps: vec![1986; 6],
                batch: true,
                levels,
            },
        );
    }
}

/// Tiếp sức: CPU tính expert trượt trong lúc card chạy. Cache card cố định (không nhận expert mới)
/// thì hai đường chia việc như nhau, nên logits phải trùng bit dù mỗi token có nhiều expert trượt.
#[test]
#[ignore = "LLMK_GGUF, CUDA, LLMK_GPU_INSERT=0 LLMK_GPU_EXPERT_CAP=1024 (see docs/DECODE_FLOW.md)"]
fn relay_matches_the_waiting_path() {
    let model = PathBuf::from(llmk_env::GGUF.os().unwrap());
    let mut dec = GreedyDecoder::open_mode(&model, 24 << 30, 0, true).unwrap();
    let words = |n: u32, step: u32| (0..n).map(|i| 1000 + (i * step) % 9000).collect::<Vec<_>>();
    // Ca sau quá 2.048 vị trí: host còn chọn block cho attention giữa token.
    for (name, len) in [("ngắn", 300), ("dài", 2100)] {
        let case = Case {
            name,
            prompt: words(len, 37),
            lead: vec![],
            steps: words(24, 53),
            batch: true,
            levels: &[],
        };
        let want = run(&mut dec, &case, "0");
        for pass in 0..3 {
            let got = run(&mut dec, &case, "3");
            let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(diff, 0, "{name}: tiếp sức lượt {pass} lệch {diff} logits");
        }
        eprintln!("{name}: tiếp sức trùng {} logits", want.len());
    }
}
