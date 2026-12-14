//! D5: lượt kiểm nhiều token phải trả đúng chuỗi greedy và khôi phục đúng trạng thái chuỗi.
//!
//! Chạy với chính sách expert cố định (`LLMK_GPU_INSERT=0`, `LLMK_PREFILL_GPU=0`,
//! `LLMK_PREFILL_WARM=0`): mọi expert routed tính trên CPU, nên ID và logits sau lượt kiểm phải
//! trùng từng bit với đường từng token. Ở cấu hình khác nơi tính expert đổi theo cache, hai
//! lượt chạy của cùng một đường đã có thể lệch làm tròn, nên test chỉ in độ lệch.
#![cfg(windows)]
use llmk_qwen4::{GreedyDecoder, argmax_greedy};
use std::path::PathBuf;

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
    assert!(dec.prefill_batch(prompt).unwrap());
    dec.prefill_warm().unwrap();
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

fn open() -> (GreedyDecoder, bool) {
    let model = PathBuf::from(std::env::var_os("LLMK_GGUF").unwrap());
    let fixed = llmk_env::GPU_INSERT.raw().as_deref() == Some("0");
    if !fixed {
        eprintln!("chính sách expert không cố định: chỉ in độ lệch, không so từng bit");
    }
    (
        GreedyDecoder::open_mode(&model, 8 << 30, 0, true).unwrap(),
        fixed,
    )
}

/// Prompt ngắn (attention dense): từng tình huống chạy riêng từ cùng một điểm đầu.
#[test]
#[ignore = "LLMK_GGUF, CUDA (see docs/D5.md)"]
fn verified_decode_matches_single_steps() {
    let (mut dec, fixed) = open();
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
#[ignore = "LLMK_GGUF, CUDA (see docs/D5.md)"]
fn verified_decode_crosses_sparse_boundary() {
    let (mut dec, fixed) = open();
    let base = fixture();
    for len in [2_044usize, 2_100] {
        let prompt: Vec<u32> = base.iter().copied().cycle().take(len).collect();
        let r = Reference::build(&mut dec, &prompt, 34, fixed);
        let w = &r.want;
        eprintln!("len={len} greedy={w:?}");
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
