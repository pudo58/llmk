//! D5: lượt kiểm nhiều token phải trả đúng chuỗi greedy và khôi phục đúng trạng thái chuỗi.
//!
//! Chạy với chính sách expert cố định (`LLMK_GPU_INSERT=0`, `LLMK_PREFILL_GPU=0`,
//! `LLMK_PREFILL_WARM=0`): mọi expert routed tính trên CPU, nên ID và logits sau lượt kiểm phải
//! trùng từng bit với đường từng token. Ở cấu hình khác nơi tính expert đổi theo cache, hai
//! lượt chạy của cùng một đường đã có thể lệch làm tròn, nên hai test đầu chỉ in độ lệch và
//! các test chuỗi dài từ chối chạy.
#![cfg(any(windows, target_os = "linux"))]
use llmk_decoder::{GreedyDecoder, argmax_greedy, runtime_state_bytes};
use std::path::PathBuf;

/// Lô prefill như `llmk bench` (`PREFILL_BATCH_DEFAULT`): prompt dài nạp thành nhiều lô.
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

fn prefill(dec: &mut GreedyDecoder, prompt: &[u32]) {
    assert_eq!(dec.tokens_seen(), 0);
    let mut last_batched = false;
    for part in prompt.chunks(PREFILL_BATCH) {
        last_batched = part.len() > 1;
        if last_batched {
            assert!(dec.prefill_batch(part).unwrap());
        } else {
            dec.step_token(part[0], false).unwrap();
        }
    }
    if last_batched {
        dec.prefill_warm().unwrap();
    }
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|v| v.to_bits()).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max)
}

struct Reference {
    head: Vec<u32>,
    last: u32,
    /// `want[i]` là token greedy thứ `i` sau prompt, `logits[i]` là logits sinh ra nó.
    want: Vec<u32>,
    logits: Vec<Vec<f32>>,
    fixed: bool,
    vocab: u32,
}

impl Reference {
    fn build(dec: &mut GreedyDecoder, prompt: &[u32], steps: usize, fixed: bool) -> Self {
        let (&last, head) = prompt.split_last().unwrap();
        dec.reset().unwrap();
        prefill(dec, head);
        let mut want = Vec::new();
        let mut logits = Vec::new();
        let mut cur = last;
        for _ in 0..steps {
            let row = dec.next_logits(cur).unwrap();
            cur = argmax_greedy(&row);
            want.push(cur);
            logits.push(row);
        }
        Self {
            head: head.to_vec(),
            last,
            want,
            logits,
            fixed,
            vocab: dec.config().vocab as u32,
        }
    }

    fn wrong(&self, id: u32) -> u32 {
        (id + 1) % self.vocab
    }

    fn restart(&self, dec: &mut GreedyDecoder) {
        dec.reset().unwrap();
        prefill(dec, &self.head);
    }

    /// Token vào bước `step` (0 là token cuối prompt).
    fn input(&self, step: usize) -> u32 {
        if step == 0 {
            self.last
        } else {
            self.want[step - 1]
        }
    }

    /// Một lượt kiểm ở bước `step` với `draft`; `accept` là số token đoán phải được nhận.
    fn pass(&self, dec: &mut GreedyDecoder, step: usize, draft: &[u32], accept: usize, tag: &str) {
        let out = dec.generate_verified(self.input(step), draft).unwrap();
        let want = &self.want[step..step + accept + 1];
        eprintln!(
            "{tag}: bước {step} đoán {} nhận {}",
            draft.len(),
            out.len() - 1
        );
        if self.fixed {
            assert_eq!(out, want, "{tag}");
        } else if out != want {
            eprintln!("{tag}: ID lệch đường từng token: {out:?} so với {want:?}");
        }
        assert_eq!(
            dec.tokens_seen() as usize,
            self.head.len() + step + out.len(),
            "{tag}: số token đã nạp"
        );
    }

    /// Logits của bước `step` phải trùng đường từng token.
    fn same(&self, dec: &mut GreedyDecoder, step: usize, tag: &str) {
        let row = dec.next_logits(self.input(step)).unwrap();
        eprintln!(
            "{tag}: bước {step} max|Δlogit|={:.6}",
            max_diff(&row, &self.logits[step])
        );
        if self.fixed {
            assert_eq!(argmax_greedy(&row), self.want[step], "{tag}");
            assert_eq!(bits(&row), bits(&self.logits[step]), "{tag}");
        }
    }
}

/// Đủ cả ba điều kiện của chính sách expert cố định (nơi tính mỗi expert không đổi giữa hai lượt); thiếu biến nào thì in ra.
fn fixed_policy() -> bool {
    let missing: Vec<&str> = [
        (
            "LLMK_GPU_INSERT",
            llmk_env::GPU_INSERT.raw().as_deref() == Some("0"),
        ),
        ("LLMK_PREFILL_GPU", !llmk_env::PREFILL_GPU.on()),
        (
            "LLMK_PREFILL_WARM",
            llmk_env::PREFILL_WARM.raw().as_deref() == Some("0"),
        ),
    ]
    .into_iter()
    .filter(|&(_, ok)| !ok)
    .map(|(name, _)| name)
    .collect();
    if !missing.is_empty() {
        eprintln!(
            "chính sách expert không cố định (cần {}=0): chỉ in độ lệch, không so từng bit",
            missing.join("=0, ")
        );
    }
    missing.is_empty()
}

/// Mở decoder có state cho `positions` vị trí (`open_mode` với 0 chỉ dự trù 4.096).
fn open(positions: usize) -> (GreedyDecoder, bool) {
    let model = PathBuf::from(llmk_env::GGUF.os().unwrap());
    let fixed = fixed_policy();
    let index = llmk_core::open(&model).unwrap();
    let state = runtime_state_bytes(&index, positions as u64, false);
    (
        GreedyDecoder::open_mode(&model, 8 << 30, state, true).unwrap(),
        fixed,
    )
}

/// Tham chiếu từng token trên một decoder riêng, đóng lại trước khi chạy lượt kiểm. Dùng chung
/// decoder thì KV trên card đã được cấp vượt các mốc mà chuỗi kiểm cần chạm tới.
fn reference(prompt: &[u32], steps: usize) -> Reference {
    let (mut dec, fixed) = open(prompt.len() + steps + 16);
    Reference::build(&mut dec, prompt, steps, fixed)
}

/// Prompt ngắn (attention dense): từng tình huống chạy riêng từ cùng một điểm đầu.
#[test]
#[ignore = "LLMK_GGUF, CUDA, LLMK_GPU_INSERT=0 LLMK_PREFILL_GPU=0 LLMK_PREFILL_WARM=0"]
fn verified_decode_matches_single_steps() {
    let (mut dec, fixed) = open(0);
    let prompt: Vec<u32> = include_str!("../../../ref/fixtures/d0/vi.txt")
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let r = Reference::build(&mut dec, &prompt, 16, fixed);
    let w = &r.want;
    eprintln!("greedy={w:?}");

    // Không có token đoán: như một bước thường.
    r.restart(&mut dec);
    r.pass(&mut dec, 0, &[], 0, "không đoán");
    r.same(&mut dec, 1, "không đoán");

    // Sai ngay token đầu: chỉ nhận token greedy đầu tiên, chuỗi về đúng sau token cuối prompt.
    r.restart(&mut dec);
    r.pass(&mut dec, 0, &[r.wrong(w[0]), w[1], w[2]], 0, "sai ngay");
    for step in 1..4 {
        r.same(&mut dec, step, "sai ngay");
    }

    // Sai ở giữa: nhận hai token đoán, phần đúng nạp lại một lượt theo lô.
    r.restart(&mut dec);
    r.pass(
        &mut dec,
        0,
        &[w[0], w[1], r.wrong(w[2]), w[3]],
        2,
        "sai giữa",
    );
    // Lượt kế lại sai ngay: hai lần khôi phục liên tiếp không được lệch trạng thái.
    r.pass(&mut dec, 3, &[r.wrong(w[3])], 0, "sai giữa");
    for step in 4..7 {
        r.same(&mut dec, step, "sai giữa");
    }

    // Khớp hết với 1, 3, 7 rồi 14 token đoán mỗi lượt.
    for width in [1usize, 3, 7, 14] {
        r.restart(&mut dec);
        let mut step = 0;
        while step + 1 < w.len() {
            let take = width.min(w.len() - 2 - step);
            r.pass(&mut dec, step, &w[step..step + take], take, "khớp hết");
            step += take + 1;
        }
        r.same(&mut dec, step, "khớp hết");
    }
}

/// Context dài: các lượt kiểm nối nhau trên một chuỗi, gồm lượt vắt qua mốc 2.048 vị trí
/// (attention chuyển từ dense sang sparse, indexer bắt đầu có khoá) và lượt bị khôi phục ở đó.
#[test]
#[ignore = "LLMK_GGUF, CUDA, LLMK_GPU_INSERT=0 LLMK_PREFILL_GPU=0 LLMK_PREFILL_WARM=0"]
fn verified_decode_crosses_sparse_boundary() {
    let base = fixture();
    for len in [2_044usize, 2_100] {
        let prompt: Vec<u32> = base.iter().copied().cycle().take(len).collect();
        let r = reference(&prompt, 34);
        let w = &r.want;
        eprintln!("len={len} greedy={w:?}");
        let (mut dec, _) = open(len + 34 + 16);
        r.restart(&mut dec);
        // Bước 0..: sai ngay (3 token đoán), rồi sai giữa (nhận 2 trên 5), rồi hai lượt khớp
        // hết 7 và 14 token đoán, rồi sai ở token đoán cuối của lượt 4.
        let tag = format!("len={len}");
        r.pass(&mut dec, 0, &[r.wrong(w[0]), w[1], w[2]], 0, &tag);
        r.pass(
            &mut dec,
            1,
            &[w[1], w[2], r.wrong(w[3]), w[4], w[5]],
            2,
            &tag,
        );
        r.pass(&mut dec, 4, &w[4..11], 7, &tag);
        r.pass(&mut dec, 12, &w[12..26], 14, &tag);
        r.pass(
            &mut dec,
            27,
            &[w[27], w[28], w[29], r.wrong(w[30])],
            3,
            &tag,
        );
        for step in 31..34 {
            r.same(&mut dec, step, &tag);
        }
    }
}

/// Số bước tham chiếu của `chain`: 4 + 1 + 119 + 65 + 14 + 64 = 267, cộng dư.
const CHAIN_STEPS: usize = 280;

/// Một chuỗi lượt kiểm qua `boundary` (bội của 256: KV trên card tăng nấc ở đó):
/// lượt đầu đoán 10 token từ `boundary - 6` và sai ở token đoán thứ tư, nên phần bị cuộn lại
/// vắt qua `boundary` và `boundary + 1`; rồi với mỗi độ dài đoán 1–14 một lượt khớp hết, một
/// lượt sai ở đầu, giữa hoặc cuối, một bước thường; cuối cùng 64 bước thường. Mọi lượt so ID,
/// mọi bước thường so logits từng bit. Lượt nhận ít nhất một token đoán chứng tỏ lượt kiểm đã
/// chạy thật (đường dự phòng chỉ trả một token).
fn chain(boundary: usize) {
    // Kiểm trước khi prefill: ở mốc 32.768 một lần prefill mất khoảng 17 phút.
    assert!(fixed_policy(), "test chuỗi cần chính sách expert cố định");
    let head = boundary - 6;
    let prompt: Vec<u32> = fixture().into_iter().cycle().take(head + 1).collect();
    let r = reference(&prompt, CHAIN_STEPS);
    let (mut dec, _) = open(prompt.len() + CHAIN_STEPS + 16);
    r.restart(&mut dec);
    let w = &r.want;
    let tag = format!("mốc {boundary}");

    let mut draft = w[..10].to_vec();
    draft[3] = r.wrong(draft[3]);
    r.pass(&mut dec, 0, &draft, 3, &tag);
    r.same(&mut dec, 4, &tag);
    let mut step = 5;
    for width in 1..=14usize {
        r.pass(&mut dec, step, &w[step..step + width], width, &tag);
        step += width + 1;
        let bad = [0, width / 2, width - 1][width % 3];
        let mut draft = w[step..step + width].to_vec();
        draft[bad] = r.wrong(draft[bad]);
        r.pass(&mut dec, step, &draft, bad, &tag);
        step += bad + 1;
        r.same(&mut dec, step, &tag);
        step += 1;
    }
    for _ in 0..64 {
        r.same(&mut dec, step, &tag);
        step += 1;
    }
    assert!(step <= CHAIN_STEPS);
    assert_eq!(
        dec.tokens_seen() as usize,
        head + step,
        "{tag}: số token đã nạp"
    );
}

/// Mốc 4.096/4.097: KV trên card tăng nấc trong lượt kiểm rồi bị cuộn lại. Khoảng 5 phút.
#[test]
#[ignore = "LLMK_GGUF, CUDA, LLMK_GPU_INSERT=0 LLMK_PREFILL_GPU=0 LLMK_PREFILL_WARM=0"]
fn verified_decode_chain_crosses_4096() {
    chain(4_096);
}

/// Như trên ở mốc 32.768. Chính sách cố định prefill trên CPU, nên khoảng 35 phút.
#[test]
#[ignore = "LLMK_GGUF, CUDA, khoảng 35 phút, LLMK_GPU_INSERT=0 LLMK_PREFILL_GPU=0 LLMK_PREFILL_WARM=0"]
fn verified_decode_chain_crosses_32768() {
    chain(32_768);
}
