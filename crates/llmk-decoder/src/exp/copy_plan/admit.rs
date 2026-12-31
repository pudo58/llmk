//! Nhận expert trượt lên card: ngân sách mỗi lớp mỗi token và bộ lọc ghost.

use llmk_consts::decoder::exp::ffn::ADMIT_DEFAULT;
use llmk_core::ExpertKey;

/// Lịch sử trượt chỉ thuộc chuỗi đang chạy, độc lập với các slot expert đã nạp.
#[derive(Default)]
pub(crate) struct Admission {
    pub(in crate::exp) clock: u64,
    /// gpt-oss: tần suất dùng của từng expert.
    pub(in crate::exp) heat: crate::exp::ffn::Heat,
    ghosts: std::collections::HashMap<ExpertKey, u64>,
    verifying: bool,
    before: std::collections::HashMap<ExpertKey, u64>,
    events: Vec<(usize, ExpertKey, bool)>,
}

impl Admission {
    pub(in crate::exp) fn record(&mut self, row: usize, key: ExpertKey, room: bool) {
        if self.verifying {
            self.events.push((row, key, room));
        }
    }

    pub(in crate::exp) fn verify_begin(&mut self, g1: bool) {
        self.verifying = !g1 && admit_window() > 0;
        if self.verifying {
            self.before.clone_from(&self.ghosts);
            self.events.clear();
        }
    }

    pub(in crate::exp) fn verify_end(&mut self, n: usize, keep: usize) {
        self.clock -= (n - keep) as u64;
        if self.verifying && keep < n {
            std::mem::swap(&mut self.ghosts, &mut self.before);
            let window = admit_window();
            for i in 0..self.events.len() {
                let (t, key, room) = self.events[i];
                if t < keep {
                    ghost(self, key, window, room);
                }
            }
        }
        self.verifying = false;
    }
}

/// Kết quả xét một expert trượt, theo thứ tự trượt của token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::exp) enum Decision {
    /// Chép lên card; caller tăng số đã nhận rồi giữ ngay.
    Take,
    /// Bỏ khoá này, xét khoá kế.
    Skip,
    /// Hết ngân sách: dừng vòng của token này.
    Stop,
}

/// Số expert miss mỗi lớp được chép lên card: `LLMK_GPU_INSERT`, mặc định 2.
/// Đo 512 token trên RTX 4060: 1 → 14,5, 2 → 20,3, 4 → 17,9 token/s.
pub(in crate::exp) fn insert_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| llmk_env::GPU_INSERT.parse().unwrap_or(2))
}

/// Cửa sổ (token) của bộ lọc nhận: expert trượt chỉ được chép lên card nếu đã trượt một
/// lần trong `LLMK_GPU_ADMIT` token gần nhất. 0 = nhận mọi expert trượt (như trước).
pub(in crate::exp) fn admit_window() -> u64 {
    static WINDOW: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *WINDOW.get_or_init(|| llmk_env::GPU_ADMIT.parse().unwrap_or(ADMIT_DEFAULT))
}

/// Đường không G1: có cửa sổ thì hỏi ghost (ghi lịch sử cả khi hết ngân sách), không có thì
/// nhận theo thứ tự tới khi `inserted` chạm `budget`.
pub(in crate::exp) fn admit(
    admission: &mut Admission,
    key: ExpertKey,
    window: u64,
    inserted: usize,
    budget: usize,
) -> Decision {
    if window > 0 {
        if ghost(admission, key, window, inserted < budget) {
            Decision::Take
        } else {
            Decision::Skip
        }
    } else if inserted == budget {
        Decision::Stop
    } else {
        Decision::Take
    }
}

/// `try_admit`: có nhận `key` không (xoá khỏi danh sách ma khi nhận). Không thử thì chỉ ghi.
fn ghost(admission: &mut Admission, key: ExpertKey, window: u64, try_admit: bool) -> bool {
    let now = admission.clock;
    let map = &mut admission.ghosts;
    let recent = map
        .get(&key)
        .is_some_and(|&seen| now.saturating_sub(seen) <= window);
    if try_admit && recent {
        map.remove(&key);
        return true;
    }
    map.insert(key, now);
    if map.len() > 1 << 16 {
        map.retain(|_, seen| now.saturating_sub(*seen) <= window);
    }
    false
}

#[cfg(test)]
mod tests;
