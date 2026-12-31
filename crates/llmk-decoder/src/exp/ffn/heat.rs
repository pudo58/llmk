//! Tần suất dùng của từng expert, giảm dần theo thời gian: chọn expert nào nằm trên card.

use llmk_consts::decoder::exp::ffn::{HEAT_GAIN, HEAT_HALF};
use llmk_core::ExpertKey;

/// Điểm của mỗi expert là số lần được chọn, mỗi lần giảm một nửa sau `HEAT_HALF` token.
#[derive(Default)]
pub(crate) struct Heat {
    now: u32,
    experts: usize,
    /// Điểm và token của lần cộng cuối, theo lớp rồi ID.
    marks: Vec<(f32, u32)>,
}

impl Heat {
    /// Thêm `n` token sắp chạy. Gọi ở lớp đầu, trước mọi `note` của các token đó.
    pub(super) fn advance(&mut self, n: usize, layers: usize, experts: usize) {
        self.experts = experts;
        self.marks.resize(layers * experts, (0.0, 0));
        self.now += n as u32;
    }

    fn at(&self, key: ExpertKey) -> usize {
        key.layer as usize * self.experts + key.expert as usize
    }

    /// Token đứng trước token mới nhất `ago` chỗ đã dùng `key`.
    pub(super) fn note(&mut self, key: ExpertKey, ago: usize) {
        let score = self.score(key) + fade(ago as u32);
        let (at, now) = (self.at(key), self.now);
        self.marks[at] = (score, now);
    }

    pub(super) fn score(&self, key: ExpertKey) -> f32 {
        let (score, then) = self.marks.get(self.at(key)).copied().unwrap_or_default();
        score * fade(self.now - then)
    }

    /// `key` có đáng thay expert điểm `coldest` trên card không: phải hơn hẳn, vì mỗi lần thay là một lần chép.
    pub(super) fn beats(&self, key: ExpertKey, coldest: f32) -> bool {
        self.score(key) > HEAT_GAIN * coldest + 0.5
    }
}

fn fade(tokens: u32) -> f32 {
    (-(tokens as f32) / HEAT_HALF).exp2()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_fade_and_only_clear_winners_replace() {
        let key = |expert| ExpertKey { layer: 1, expert };
        let mut heat = Heat::default();
        assert_eq!(heat.score(key(3)), 0.0);
        heat.advance(1, 2, 4);
        heat.note(key(3), 0);
        heat.note(key(3), 0);
        heat.note(key(2), HEAT_HALF as usize);
        assert_eq!((heat.score(key(3)), heat.score(key(2))), (2.0, 0.5));
        heat.advance(HEAT_HALF as usize, 2, 4);
        assert_eq!((heat.score(key(3)), heat.score(key(2))), (1.0, 0.25));
        assert!(heat.beats(key(3), 0.2) && !heat.beats(key(3), 0.25));
        assert_eq!(
            heat.score(ExpertKey {
                layer: 9,
                expert: 0
            }),
            0.0
        );
    }
}
