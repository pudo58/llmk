//! D5: đoán nhiều token từ lịch sử (khớp hậu tố dài nhất) và quyết định khi nào đoán.

use super::*;

/// D5: khi nào thử đoán và đoán bao nhiêu token. Mỗi token sinh ra đều được so miễn phí với
/// token bộ đoán n-gram đưa ra trước đó; `streak` đếm số lần đúng liên tiếp. Đoán sai tốn
/// một lượt theo lô rồi một lượt nạp lại, nên chỉ đoán khi `streak` đạt ngưỡng, mỗi lượt
/// tối đa nửa `streak`, và về 0 ngay khi có token sai.
pub(super) struct Speculation {
    pub(super) width: usize,
    streak: usize,
    pub(super) passes: u32,
    pub(super) drafted: u32,
    pub(super) accepted: u32,
    pub(super) rejected: u32,
    oracle: Option<Oracle>,
}

struct Oracle {
    ids: Vec<u32>,
    prompt_len: usize,
    wrong: Option<usize>,
    vocab: usize,
}

impl Oracle {
    /// Chỉ đếm số ID đã sinh, kể cả khi tiền tố khác chuỗi tham chiếu.
    fn draft(&self, generated: usize, cap: usize) -> Vec<u32> {
        let rest = self.ids.get(generated..).unwrap_or_default();
        let mut ids = rest[..cap.min(rest.len())].to_vec();
        if let Some(id) = self.wrong.and_then(|j| ids.get_mut(j)) {
            *id = ((*id as usize + 1) % self.vocab) as u32;
        }
        ids
    }
}

impl Speculation {
    pub(super) fn for_turn(turn: &Turn<'_>, vocab: usize) -> Result<Self, DecodeError> {
        // Dump cần đúng một hàng logits mỗi token sinh ra; lượt kiểm ghi cả hàng của token bị loại.
        if turn.forced.is_some() || !turn.use_gpu || llmk_env::LOGITS_DUMP.is_set() {
            return Ok(Self::new(0));
        }
        let width = llmk_env::VERIFY
            .parse::<usize>()
            .unwrap_or(0)
            .min(VERIFY_MAX);
        let mut spec = Self::new(width);
        if width > 0
            && let Some(path) = llmk_env::VERIFY_ORACLE.os()
        {
            let path = Path::new(&path);
            let text = std::fs::read_to_string(path)
                .map_err(|err| DecoderError::Layout(format!("{}: {err}", path.display())))?;
            let ids = text
                .trim_start_matches('\u{feff}')
                .split_whitespace()
                .map(|s| {
                    s.parse::<u32>()
                        .map_err(|_| DecoderError::Layout(format!("ID oracle không hợp lệ: {s}")))
                })
                .collect::<Result<Vec<_>, _>>()?;
            check_vocab(&ids, vocab, "oracle")?;
            let wrong = llmk_env::VERIFY_WRONG.parse();
            if llmk_env::VERIFY_WRONG.is_set() && (wrong.is_none() || vocab < 2) {
                return Err(DecoderError::Layout(
                    "LLMK_VERIFY_WRONG cần chỉ số không âm và vocab ≥ 2".into(),
                )
                .into());
            }
            spec.oracle = Some(Oracle {
                ids,
                prompt_len: turn.ids.len(),
                wrong,
                vocab,
            });
        }
        Ok(spec)
    }

    fn new(width: usize) -> Self {
        Self {
            width,
            oracle: None,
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
        if let Some(oracle) = &self.oracle {
            return oracle.draft(history.len() - oracle.prompt_len, cap);
        }
        let count = if self.streak >= VERIFY_LONG_STREAK && long_match(history) {
            cap
        } else if self.streak >= VERIFY_MIN_STREAK {
            cap.min(self.streak / 2)
        } else {
            0
        };
        if count == 0 {
            return Vec::new();
        }
        predict_many(history, count, VERIFY_MIN_MATCH)
    }

    /// Token `next` vừa sinh bằng một bước thường sau `history`.
    pub(super) fn observe(&mut self, history: &[u32], next: u32) {
        if self.width == 0 || self.oracle.is_some() {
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

/// D5: tại chỗ `predict_many` chép, hậu tố khớp có dài ít nhất `VERIFY_LONG_MATCH` token không.
pub(super) fn long_match(history: &[u32]) -> bool {
    let h = &history[history.len().saturating_sub(8192)..];
    let Some((end, _)) = longest_match(h) else {
        return false;
    };
    h[..end]
        .iter()
        .rev()
        .zip(h.iter().rev())
        .take(VERIFY_LONG_MATCH)
        .take_while(|(a, b)| a == b)
        .count()
        >= VERIFY_LONG_MATCH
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
    // Chu kỳ 6: bộ đoán đúng mọi token sau chu kỳ đầu.
    let mut h: Vec<u32> = (0..12).map(|i| i % 6).collect();
    let mut spec = Speculation::new(14);
    assert_eq!(spec.draft(&h, 8), []);
    for _ in 0..VERIFY_MIN_STREAK {
        let next = h[h.len() - 6];
        spec.observe(&h, next);
        h.push(next);
    }
    assert_eq!(spec.streak, VERIFY_MIN_STREAK);
    // Mỗi lượt đoán tối đa nửa chuỗi đúng, trong phần context và `max_new` còn lại.
    let next: Vec<u32> = (0..14).map(|i| h[h.len() - 6 + i % 6]).collect();
    assert_eq!(spec.draft(&h, 14), next[..VERIFY_MIN_STREAK / 2]);
    assert_eq!(spec.draft(&h, 2), next[..2]);
    assert_eq!(spec.draft(&h, 0), []);
    spec.note(8, 8);
    assert_eq!(spec.streak, VERIFY_MIN_STREAK + 8);
    assert_eq!(spec.draft(&h, 14).len(), (VERIFY_MIN_STREAK + 8) / 2);
    spec.note(12, 12);
    assert_eq!(spec.draft(&h, 99), next);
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
fn speculation_drafts_early_on_a_long_copy() {
    // 40 token khác nhau rồi chép lại 34 token đầu: hậu tố khớp dài 34.
    let mut h: Vec<u32> = (0..40).collect();
    h.extend(0..34);
    assert!(long_match(&h));
    assert!(!long_match(&h[..40 + 31]));
    let mut spec = Speculation::new(14);
    assert_eq!(
        spec.draft(&h, 14),
        [],
        "chưa có token nào được bộ đoán xác nhận"
    );
    spec.streak = VERIFY_LONG_STREAK;
    assert_eq!(
        spec.draft(&h, 14),
        (34..40).chain(0..8).collect::<Vec<u32>>()
    );
    assert_eq!(spec.draft(&h, 3), [34, 35, 36]);
    // Khớp ngắn hơn ngưỡng thì vẫn phải đợi đủ `VERIFY_MIN_STREAK`.
    assert_eq!(spec.draft(&h[..40 + 31], 14), []);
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

#[test]
fn oracle_uses_generated_position_even_after_divergence() {
    let mut spec = Speculation::new(3);
    spec.oracle = Some(Oracle {
        ids: vec![2, 3, 9, 5],
        prompt_len: 2,
        wrong: None,
        vocab: 10,
    });
    assert_eq!(spec.draft(&[7, 8], 9), [2, 3, 9]);
    assert_eq!(spec.draft(&[7, 8], 0), []);
    assert_eq!(spec.draft(&[7, 8, 0], 1), [3]);
    assert_eq!(spec.draft(&[7, 8, 0, 1], 4), [9, 5]);
    spec.oracle.as_mut().unwrap().wrong = Some(1);
    assert_eq!(spec.draft(&[7, 8, 0], 3), [3, 0, 5]);
    assert_eq!(spec.draft(&[7, 8, 0], 1), [3]);
    assert_eq!(spec.draft(&[7, 8, 0, 1], 2), [9, 6]);
    spec.streak = VERIFY_LONG_STREAK;
    assert!(spec.draft(&[1; 6], 3).is_empty());
    assert!(spec.draft(&[1; 50], 3).is_empty());
}
