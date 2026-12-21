//! D5: đoán nhiều token từ lịch sử (khớp hậu tố dài nhất) và quyết định khi nào đoán.

use super::*;

/// D5: khi nào thử đoán và đoán bao nhiêu token. Mỗi token sinh ra đều được so miễn phí với
/// token bộ đoán n-gram đưa ra trước đó; `streak` đếm số lần đúng liên tiếp. Đoán sai tốn
/// một lượt theo lô rồi một lượt nạp lại, nên chỉ đoán khi `streak` đạt ngưỡng, mỗi lượt
/// tối đa nửa `streak`, và về 0 ngay khi có token sai.
pub(super) struct Speculation {
    pub(super) width: usize,
    pub(super) streak: usize,
    pub(super) passes: u32,
    pub(super) drafted: u32,
    pub(super) accepted: u32,
    pub(super) rejected: u32,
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

#[cfg(any(windows, target_os = "linux", test))]
pub(super) fn predict(history: &[u32]) -> Option<u32> {
    let h = &history[history.len().saturating_sub(8192)..];
    longest_match(h).map(|(end, _)| h[end])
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
    assert_eq!(predict(&periodic), Some(7));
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
    assert_eq!(predict(&[]), None);
    assert_eq!(predict(&[1, 2, 1]), None);
    assert_eq!(predict(&[1, 1, 1]), Some(1));
    assert_eq!(predict(&[1, 2, 3, 4, 2, 3, 5, 1, 2, 3]), Some(4));
    assert_eq!(predict(&[1, 2, 3, 1, 2, 4, 1, 2]), Some(4));
}
