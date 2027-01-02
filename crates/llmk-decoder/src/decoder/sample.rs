//! Chọn token ngẫu nhiên theo xác suất của model.

use llmk_consts::decoder::gpu::sketch::TOP_MAX;

use super::*;

/// Cách chọn token. Không có thì luôn lấy token có điểm cao nhất.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Lớn thì câu trả lời đa dạng hơn. 0 là lấy token điểm cao nhất.
    pub temperature: f32,
    /// Chỉ giữ nhóm token đứng đầu có tổng xác suất vừa đạt mức này. 1 là giữ hết.
    pub top_p: f32,
    /// Chỉ giữ chừng này token đứng đầu. 0 là giữ hết.
    pub top_k: usize,
    pub seed: u64,
    /// Các nhóm chữ viết đang khoá, theo bit của `DecodeSession::set_scripts`. 0 là không khoá.
    pub lock: u8,
}

/// `Sampling` cho các token bắt đầu từ vị trí `at` của chuỗi.
#[derive(Clone, Copy)]
pub(crate) struct Dice {
    pub how: Sampling,
    pub at: usize,
}

/// Điểm cao trước, bằng điểm thì ID nhỏ trước.
pub(super) fn by_score(a: &(f32, u32), b: &(f32, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// `k` token đứng đầu, đã xếp. Hầu hết đoạn không có token nào vượt mức hiện tại nên được bỏ qua cả đoạn.
pub(super) fn leaders(logits: &[f32], k: usize) -> Vec<(f32, u32)> {
    const BLOCK: usize = 64;
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    let mut cut = f32::NEG_INFINITY;
    for (block, chunk) in logits.chunks(BLOCK).enumerate() {
        if !chunk.iter().fold(false, |any, &v| any | (v > cut)) {
            continue;
        }
        for (i, &v) in chunk.iter().enumerate() {
            if v > cut {
                let at = best.partition_point(|b| b.0 >= v);
                best.insert(at, (v, (block * BLOCK + i) as u32));
                best.truncate(k);
                if best.len() == k {
                    cut = best[k - 1].0;
                }
            }
        }
    }
    best
}

impl Sampling {
    /// Số trong `[0, 1)` cho vị trí `at`. Chỉ phụ thuộc seed và vị trí, nên sinh từng token hay kiểm
    /// cả loạt token đoán trước đều ra cùng số.
    fn draw(&self, at: usize) -> f64 {
        let step = (at as u64).wrapping_add(1);
        let mut x = self
            .seed
            .wrapping_add(step.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Token cho vị trí `at`. Chia nhiệt độ trước, rồi mới lọc `top_k` và `top_p`.
    pub(crate) fn pick(&self, logits: &[f32], scripts: &[u8], at: usize) -> u32 {
        // Dưới mức này xác suất nhỏ hơn e^-30 lần token đứng đầu, bỏ qua không đổi kết quả.
        const REACH: f32 = 30.0;
        const SHORT: usize = 1024;
        let reach = self.reach();
        let kept = if (1..=SHORT).contains(&reach) {
            leaders(logits, reach)
        } else {
            let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let floor = top - REACH * self.temperature;
            let scored = logits.iter().copied().zip(0u32..);
            let mut all: Vec<_> = scored.filter(|t| t.0 >= floor).collect();
            if (1..all.len()).contains(&reach) {
                all.select_nth_unstable_by(reach - 1, by_score);
                all.truncate(reach);
            }
            all
        };
        self.choose(kept, scripts, at)
    }

    /// Số token đứng đầu phải lấy: `top_k`, và đủ để khoá chữ viết còn token khác mà chọn. 0 là lấy hết.
    pub(super) fn reach(&self) -> usize {
        const SPARE: usize = 20;
        match (self.lock, self.top_k) {
            (0, k) | (_, k @ 0) => k,
            (_, k) => k.max(SPARE),
        }
    }

    /// `reach` khi card tự lọc được nhóm đứng đầu.
    pub(super) fn card_top(&self) -> Option<usize> {
        Some(self.reach()).filter(|k| (1..=TOP_MAX).contains(k))
    }

    /// Như `pick`, từ danh sách chứa đủ `card_top` token đứng đầu.
    pub(super) fn pick_from(&self, mut list: Vec<(f32, u32)>, scripts: &[u8], at: usize) -> u32 {
        list.sort_unstable_by(by_score);
        let reach = self.reach();
        if reach != 0 {
            list.truncate(reach);
        }
        self.choose(list, scripts, at)
    }

    /// Bỏ token thuộc nhóm chữ đang khoá, trừ khi model gần như chắc chắn muốn viết chữ đó. Đo trên
    /// Qwen4: khi người dùng thật sự cần chữ Hán, các token chữ Hán chiếm trên 90% xác suất; khi bị lẫn
    /// vào câu tiếng Việt thì thường dưới 20%.
    fn hold(&self, kept: &mut Vec<(f32, u32)>, scripts: &[u8]) {
        const SURE: f64 = 0.8;
        let locked = |id: u32| {
            let script = scripts.get(id as usize).copied().unwrap_or(0);
            script & self.lock != 0
        };
        let top = kept.iter().map(|t| t.0).fold(f32::NEG_INFINITY, f32::max);
        let (mut all, mut strange) = (0.0, 0.0);
        for &(score, id) in kept.iter() {
            let share = f64::from(score - top).exp();
            all += share;
            strange += if locked(id) { share } else { 0.0 };
        }
        if strange > 0.0 && strange < SURE * all {
            kept.retain(|t| !locked(t.1));
        }
    }

    /// Lọc theo khoá chữ viết, `top_k` và `top_p`, rồi bốc một token trong `kept`.
    fn choose(&self, mut kept: Vec<(f32, u32)>, scripts: &[u8], at: usize) -> u32 {
        const SHORT: usize = 1024;
        if self.lock != 0 {
            self.hold(&mut kept, scripts);
            if (1..kept.len()).contains(&self.top_k) {
                kept.select_nth_unstable_by(self.top_k - 1, by_score);
                kept.truncate(self.top_k);
            }
        }
        if self.temperature <= 0.0 {
            return kept.iter().min_by(|a, b| by_score(a, b)).map_or(0, |t| t.1);
        }
        let top = kept.iter().map(|t| t.0).fold(f32::NEG_INFINITY, f32::max);
        let weight = |score: f32| f64::from((score - top) / self.temperature).exp();
        let mass = |group: &[(f32, u32)]| group.iter().map(|t| weight(t.0)).sum::<f64>();
        let mut total = mass(&kept);
        if self.top_p < 1.0 && !kept.is_empty() {
            let goal = total * f64::from(self.top_p);
            // Nhóm cần giữ thường ngắn: chỉ xếp phần đầu, thiếu thì nới dần.
            let mut head = SHORT.min(kept.len());
            loop {
                if head < kept.len() {
                    kept.select_nth_unstable_by(head - 1, by_score);
                }
                if head == kept.len() || mass(&kept[..head]) >= goal {
                    break;
                }
                head = (head * 4).min(kept.len());
            }
            kept.truncate(head);
            kept.sort_unstable_by(by_score);
            total = 0.0;
            let enough = kept.iter().position(|t| {
                total += weight(t.0);
                total >= goal
            });
            kept.truncate(enough.map_or(head, |last| last + 1));
        }
        let mut left = self.draw(at) * total;
        for &(score, id) in &kept {
            left -= weight(score);
            if left < 0.0 {
                return id;
            }
        }
        kept.last().map_or(0, |t| t.1)
    }
}

impl DecoderModel {
    /// Như `select`, nhưng chọn theo `dice`. `skip` là số token đã sinh kể từ `dice.at`.
    pub(super) fn sample(
        &self,
        hidden: &[f32],
        dice: Dice,
        skip: usize,
    ) -> Result<u32, DecoderError> {
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(k) = dice.how.card_top()
            && !llmk_env::LOGITS_DUMP.is_set()
        {
            let x = self.normalize_output(hidden)?;
            let list =
                crate::gpu::try_leaders(&self.session, self.output, self.output_rows, &x, k)?;
            if let Some(list) = list {
                return Ok(dice.how.pick_from(list, &self.scripts, dice.at + skip));
            }
        }
        let logits = self.lm_head(hidden)?;
        dump_logits(&logits)?;
        check_logits(&logits)?;
        Ok(dice.how.pick(&logits, &self.scripts, dice.at + skip))
    }
}

#[cfg(test)]
mod tests;
