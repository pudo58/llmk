//! Nhường RAM trên model thật: kết quả vẫn đúng, và expert đã trả không bị đọc lại từ đĩa.

use super::*;
use crate::decoder::share::GiveRam;
use llmk_core::{ExpertKey, ShareRam};

fn prompt(len: usize) -> Vec<u32> {
    let ids = include_str!("../../../../ref/fixtures/d0/vi.txt").split_whitespace();
    let ids: Vec<u32> = ids.map(|id| id.parse::<u32>().unwrap() % 150_000).collect();
    ids.into_iter().cycle().take(len).collect()
}

/// Logits sau `ids`, đọc lại từ đầu.
fn read(session: &mut DecodeSession, ids: &[u32]) -> Vec<f32> {
    session.whole = false;
    let watch = Watch {
        stop: &|| false,
        token: &mut |_| true,
        mold: None,
    };
    session
        .run_next(ids, ids.len() - 1, 4096, 1, None, watch)
        .unwrap();
    session.dec.next_logits(7).unwrap()
}

/// Số expert không còn trong RAM.
fn out(session: &DecodeSession) -> usize {
    let (layers, experts) = session.dec.model.moe_shape().unwrap();
    let keys = (0..layers as u32)
        .flat_map(|layer| (0..experts as u32).map(move |expert| ExpertKey { layer, expert }));
    keys.filter(|&key| !session.dec.session().in_ram(key))
        .count()
}

/// Lệch lớn nhất giữa hai bộ logits, khi cùng token đứng đầu.
fn gap(a: &[f32], b: &[f32]) -> f32 {
    let top = |row: &[f32]| (0..row.len()).max_by(|&i, &j| row[i].total_cmp(&row[j]));
    assert_eq!(top(a), top(b));
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max)
}

#[test]
#[ignore = "LLMK_GGUF MoE vừa RAM, LLMK_TEST_GPU"]
fn giving_ram_keeps_answers_and_leaves_the_disk_alone() {
    let model = std::path::PathBuf::from(llmk_env::GGUF.os().unwrap());
    let index = llmk_core::open(&model).unwrap();
    let state = crate::runtime_state_bytes(&index, 4096, false);
    let mut session = DecodeSession::open(&model, 22 << 30, state, true).unwrap();
    assert!(session.share_machine());
    session.finish_load().unwrap();
    // Lô dài, lô ngắn có phần CPU tính hộ, và từng token.
    let lens = [1500, 500, 100, 12];
    let before: Vec<_> = lens.map(|n| read(&mut session, &prompt(n))).into();
    assert_eq!(out(&session), 0);
    let given = session.dec.give_ram(1 << 30).unwrap();
    let gone = out(&session);
    assert!(given >= 1 << 30 && gone > 0);
    let mut gaps = Vec::new();
    for (n, want) in lens.iter().zip(&before).rev() {
        let got = read(&mut session, &prompt(*n));
        let gap = gap(want, &got);
        eprintln!(
            "{n} token: lệch {gap}, ngoài RAM {} của {gone}",
            out(&session)
        );
        gaps.push(gap);
        // Lô dài đẩy gần hết expert khỏi card nên được đọc lại; lô ngắn thì không.
        assert!(*n > 1024 || out(&session) * 10 >= gone * 9);
    }
    session.dec.settle_out().unwrap();
    assert!(out(&session) * 4 >= gone * 3);
    // Expert đổi chỗ giữa card và CPU thì làm tròn khác. Ngưỡng này chỉ bắt lỗi nặng.
    assert!(gaps.iter().all(|&gap| gap < 2.), "{gaps:?}");
}
