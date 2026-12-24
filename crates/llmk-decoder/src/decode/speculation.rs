//! D5: đoán nhiều token từ lịch sử (khớp hậu tố dài nhất) và quyết định khi nào đoán.

use super::*;

/// D5: khi nào thử đoán và đoán bao nhiêu token. Mỗi token sinh ra đều được so miễn phí với
/// token bộ đoán n-gram đưa ra trước đó; `streak` đếm số lần đúng liên tiếp. Lượt đoán sai
/// tốn hơn một bước thường, nên chỉ đoán khi `streak` đạt ngưỡng, và về 0 ngay khi có token sai.
pub(super) struct Speculation {
    pub(super) width: usize,
    streak: usize,
    pub(super) passes: u32,
    pub(super) drafted: u32,
    pub(super) accepted: u32,
    pub(super) rejected: u32,
}

impl Speculation {
    /// `auto` là độ rộng khi người dùng không đặt `LLMK_VERIFY`.
    pub(super) fn for_turn(turn: &Turn<'_>, auto: usize) -> Self {
        // Dump cần đúng một hàng logits mỗi token sinh ra; lượt kiểm ghi cả hàng của token bị loại.
        if turn.forced.is_some() || !turn.use_gpu || llmk_env::LOGITS_DUMP.is_set() {
            return Self::new(0);
        }
        let width = llmk_env::VERIFY.parse::<usize>().unwrap_or(auto);
        Self::new(width.min(VERIFY_MAX))
    }

    fn new(width: usize) -> Self {
        Self {
            width,
            streak: 0,
            passes: 0,
            drafted: 0,
            accepted: 0,
            rejected: 0,
        }
    }

    pub(super) fn draft(&self, history: &[u32], room: usize) -> Vec<u32> {
        let cap = self.width.min(room);
        if cap == 0 {
            return Vec::new();
        }
        if self.streak < VERIFY_MIN_STREAK {
            return Vec::new();
        }
        predict_many(history, cap, VERIFY_MIN_MATCH)
    }

    /// Token `next` vừa sinh bằng một bước thường sau `history`.
    pub(super) fn observe(&mut self, history: &[u32], next: u32) {
        if self.width == 0 {
            return;
        }
        if predict_many(history, 1, VERIFY_MIN_MATCH) == [next] {
            self.streak += 1;
        } else {
            self.streak = 0;
        }
    }

    pub(super) fn note(&mut self, drafted: usize, accepted: usize) {
        self.passes += 1;
        self.drafted += drafted as u32;
        self.accepted += accepted as u32;
        if accepted == drafted {
            self.streak += accepted;
        } else {
            self.rejected += 1;
            self.streak = 0;
        }
    }
}

/// D5: tối đa `count` token tiếp theo sau lần xuất hiện gần nhất của hậu tố khớp dài nhất,
/// nếu hậu tố đó dài ít nhất `min_match`. Đoạn chép chạm cuối lịch sử thì chép tiếp từ chính
/// phần vừa đoán (chuỗi lặp theo chu kỳ).
pub(super) fn predict_many(history: &[u32], count: usize, min_match: usize) -> Vec<u32> {
    let h = &history[history.len().saturating_sub(8192)..];
    let Some((end, len)) = longest_match(h) else {
        return Vec::new();
    };
    if len < min_match {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = end + i;
        out.push(if at < h.len() {
            h[at]
        } else {
            out[at - h.len()]
        });
    }
    out
}

/// Vị trí ngay sau lần khớp và độ dài khớp (2–16 ID) của hậu tố dài nhất.
pub(super) fn longest_match(h: &[u32]) -> Option<(usize, usize)> {
    let mut best = 1;
    let mut token = None;
    for end in (2..h.len()).rev() {
        if end <= best {
            break;
        }
        if h[end - 1] != h[h.len() - 1] {
            continue;
        }
        let len = h[..end]
            .iter()
            .rev()
            .zip(h.iter().rev())
            .take(16)
            .take_while(|(a, b)| a == b)
            .count();
        if len > best {
            best = len;
            token = Some((end, len));
            if best == 16 {
                break;
            }
        }
    }
    token
}

#[test]
fn predict_many_copies_after_longest_match() {
    let h = [1, 2, 3, 4, 5, 6, 7, 9, 1, 2, 3, 4, 5];
    assert_eq!(predict_many(&h, 3, 4), [6, 7, 9]);
    assert_eq!(predict_many(&h, 3, 6), []);
    assert_eq!(predict_many(&[1, 2, 3], 2, 2), []);
    // Chu kỳ 3 lặp tới cuối lịch sử: đoạn chép đi tiếp qua chính phần vừa đoán.
    let periodic = [7, 8, 9, 7, 8, 9, 7, 8, 9];
    assert_eq!(predict_many(&periodic, 5, 4), [7, 8, 9, 7, 8]);
    assert_eq!(
        longest_match(&periodic).map(|(end, _)| periodic[end]),
        Some(7)
    );
}

#[test]
fn speculation_waits_for_a_streak_and_resets_on_a_miss() {
    // Chu kỳ 6, đủ dài để hậu tố khớp chạm `VERIFY_MIN_MATCH`: bộ đoán đúng mọi token sau đó.
    let mut h: Vec<u32> = (0..24).map(|i| i % 6).collect();
    let mut spec = Speculation::new(14);
    assert_eq!(spec.draft(&h, 8), []);
    for _ in 0..VERIFY_MIN_STREAK {
        let next = h[h.len() - 6];
        spec.observe(&h, next);
        h.push(next);
    }
    assert_eq!(spec.streak, VERIFY_MIN_STREAK);
    // Đoán đủ độ rộng, trong phần context và `max_new` còn lại.
    let next: Vec<u32> = (0..14).map(|i| h[h.len() - 6 + i % 6]).collect();
    assert_eq!(spec.draft(&h, 99), next);
    assert_eq!(spec.draft(&h, 2), next[..2]);
    assert_eq!(spec.draft(&h, 0), []);
    spec.note(4, 4);
    assert_eq!(spec.streak, VERIFY_MIN_STREAK + 4);
    assert_eq!(spec.draft(&h, 14), next);
    // Sai giữa lượt hay sai ở bước thường đều đưa về 0.
    spec.note(6, 3);
    assert_eq!((spec.streak, spec.rejected), (0, 1));
    assert_eq!(spec.draft(&h, 14), []);
    spec.observe(&h, h[h.len() - 6]);
    assert_eq!(spec.streak, 1);
    spec.observe(&h, 99);
    assert_eq!(spec.streak, 0);
    let mut off = Speculation::new(0);
    off.observe(&h, h[h.len() - 6]);
    assert_eq!(off.streak, 0);
}

#[test]
fn draft_matches_longest_recent_suffix() {
    let predict = |h: &[u32]| longest_match(h).map(|(end, _)| h[end]);
    assert_eq!(predict(&[]), None);
    assert_eq!(predict(&[1, 2, 1]), None);
    assert_eq!(predict(&[1, 1, 1]), Some(1));
    assert_eq!(predict(&[1, 2, 3, 4, 2, 3, 5, 1, 2, 3]), Some(4));
    assert_eq!(predict(&[1, 2, 3, 1, 2, 4, 1, 2]), Some(4));
}
