//! G1: admission cho decode top-8. Chỉ thay vị trí lưu expert.
//! Router thật vẫn quyết định đủ 8 ID và trọng số của mỗi lớp.

use llmk_consts::decoder::exp::copy_plan::g1::{HISTORY, LIKELY_WINDOW};

struct Layer {
    /// Expert được đoán là câu trả lời sẽ dùng (`exp/habit.rs`): nhận từ lần trượt thứ hai.
    likely: [bool; 256],
    // Hai lần trượt mới nhất cho mỗi ID. Đồng hồ bắt đầu sau HISTORY.
    missed: [[u64; 2]; 256],
    recent: u32,
    repeats: u32,
}

impl Default for Layer {
    fn default() -> Self {
        Self {
            likely: [false; 256],
            missed: [[0; 2]; 256],
            recent: 0,
            repeats: 0,
        }
    }
}

impl Layer {
    // Ba lần trượt trong một cửa sổ. Lớp ít tái sử dụng expert
    // phải có ba lần gần nhau hơn để lấy chỗ của expert đã nóng.
    fn eligible(&self, id: usize, now: u64) -> bool {
        let [last, _] = self.missed[id];
        if self.likely[id] && last != 0 && now - last <= LIKELY_WINDOW {
            return true;
        }
        let window = if self.recent >= 8 && 8 * self.repeats < self.recent {
            8
        } else {
            16
        };
        now - self.missed[id][1] <= window
    }

    fn miss(&mut self, id: usize, now: u64, room: bool) -> bool {
        let take = room && self.eligible(id, now);
        let last = self.missed[id][0];
        self.recent += 1;
        self.repeats += u32::from(now - last <= 4);
        if self.recent >= 64 {
            self.recent /= 2;
            self.repeats /= 2;
        }
        self.missed[id] = if take { [0; 2] } else { [now, last] };
        take
    }
}

pub(in crate::exp) struct DecodeCache {
    layers: Vec<Layer>,
    token: u64,
    journal: Vec<MissUndo>,
    verifying: bool,
}

struct MissUndo {
    layer: usize,
    id: usize,
    ahead: usize,
    missed: [u64; 2],
    recent: u32,
    repeats: u32,
}

impl DecodeCache {
    pub fn configured(n: usize, warm: bool) -> Option<Self> {
        let mode = llmk_env::GPU_G1.raw();
        let manual = llmk_env::GPU_ADMIT.is_set();
        Self::select(n, mode.as_deref(), warm && !manual)
    }

    fn select(n: usize, mode: Option<&str>, auto: bool) -> Option<Self> {
        match mode {
            Some("1") => Some(Self::new(n)),
            None if auto => Some(Self::new(n)),
            _ => None,
        }
    }

    fn new(n: usize) -> Self {
        Self {
            layers: (0..n).map(|_| Layer::default()).collect(),
            token: HISTORY as u64,
            journal: Vec::new(),
            verifying: false,
        }
    }

    pub fn expect(&mut self, keys: &[llmk_core::ExpertKey]) {
        for key in keys {
            if let Some(layer) = self.layers.get_mut(key.layer as usize) {
                layer.likely[key.expert as usize & 255] = true;
            }
        }
    }

    pub fn miss(&mut self, layer: usize, id: u32, room: bool) -> bool {
        self.layers[layer].miss(id as usize, self.token, room)
    }

    /// D5: như `miss` cho token thứ `ahead` (từ 0) của một lô chạy theo lớp, trước khi
    /// `advance` đưa đồng hồ qua cả lô.
    pub fn miss_ahead(&mut self, layer: usize, id: u32, ahead: usize, room: bool) -> bool {
        let slot = &mut self.layers[layer];
        let id = id as usize;
        if self.verifying {
            self.journal.push(MissUndo {
                layer,
                id,
                ahead,
                missed: slot.missed[id],
                recent: slot.recent,
                repeats: slot.repeats,
            });
        }
        slot.miss(id, self.token + 1 + ahead as u64, room)
    }

    pub fn verify_begin(&mut self) {
        self.journal.clear();
        self.verifying = true;
    }

    /// Mỗi lớp ghi theo thứ tự token. Hoàn tác ngược các lần trượt ở đuôi.
    pub fn verify_end(&mut self, n: usize, keep: usize) {
        self.verifying = false;
        if keep < n {
            self.token -= (n - keep) as u64;
            for old in self.journal.iter().rev().filter(|m| m.ahead >= keep) {
                let slot = &mut self.layers[old.layer];
                slot.missed[old.id] = old.missed;
                slot.recent = old.recent;
                slot.repeats = old.repeats;
            }
        }
        self.journal.clear();
    }

    /// D5: lô `n` token đã chạy xong mọi lớp.
    pub fn advance(&mut self, n: usize) {
        self.token += n as u64;
    }

    pub fn begin_token(&mut self) {
        self.token += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_rolls_back_only_rejected_misses() {
        let run = |n, keep| {
            let mut c = DecodeCache::new(2);
            c.verify_begin();
            for layer in 0..2 {
                for t in 0..n {
                    for id in [1, 2, 1, 3, 7] {
                        c.miss_ahead(layer, id, t, t % 2 == 0);
                    }
                }
            }
            c.advance(n);
            c.verify_end(n, keep);
            c
        };
        for keep in [0, 1, 2, 13, 15] {
            let got = run(15, keep);
            let want = run(keep, keep);
            assert_eq!(got.token, want.token);
            for (a, b) in got.layers.iter().zip(want.layers) {
                assert_eq!(a.missed, b.missed);
                assert_eq!((a.recent, a.repeats), (b.recent, b.repeats));
            }
        }
    }

    #[test]
    fn automatic_mode_respects_explicit_controls() {
        assert!(DecodeCache::select(2, None, false).is_none());
        assert!(DecodeCache::select(2, Some("0"), true).is_none());
        assert!(DecodeCache::select(2, Some("invalid"), true).is_none());
        assert!(DecodeCache::select(2, Some("2"), true).is_none());
        assert!(DecodeCache::select(2, None, true).is_some());
        assert!(DecodeCache::select(2, Some("1"), false).is_some());
    }

    #[test]
    fn admission_is_local_and_budget_preserves_evidence() {
        let mut c = DecodeCache::new(2);
        for _ in 0..2 {
            c.begin_token();
            assert!(!c.miss(0, 255, true));
        }
        c.begin_token();
        assert!(!c.miss(1, 255, true));
        assert!(!c.miss(0, 255, false));
        c.begin_token();
        assert!(c.miss(0, 255, true));
        c.begin_token();
        assert!(!c.miss(0, 255, true));
        assert!(!c.miss(1, 255, true));
    }

    #[test]
    fn an_expected_expert_is_taken_at_its_second_miss() {
        let mut c = DecodeCache::new(2);
        c.expect(&[llmk_core::ExpertKey {
            layer: 1,
            expert: 9,
        }]);
        c.begin_token();
        assert!(!c.miss(0, 9, true) && !c.miss(1, 9, true) && !c.miss(1, 8, true));
        for _ in 0..20 {
            c.begin_token();
        }
        assert!(!c.miss(0, 9, true) && !c.miss(1, 8, true));
        assert!(c.miss(1, 9, true));
        // Vừa nhận xong thì đếm lại từ đầu.
        assert!(!c.miss(1, 9, true));
    }

    #[test]
    fn low_reuse_shortens_the_window_without_affecting_other_layers() {
        let mut c = DecodeCache::new(2);
        c.begin_token();
        for id in 0..8 {
            assert!(!c.miss(0, id, true));
        }
        for layer in 0..2 {
            assert!(!c.miss(layer, 99, true));
        }
        for _ in 0..5 {
            c.begin_token();
        }
        for layer in 0..2 {
            assert!(!c.miss(layer, 99, true));
        }
        for _ in 0..5 {
            c.begin_token();
        }
        assert!(!c.miss(0, 99, true));
        assert!(c.miss(1, 99, true));
    }
}
