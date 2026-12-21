//! G1: admission và dự báo route cho decode top-8. Chỉ thay vị trí lưu expert.
//! Router thật vẫn quyết định đủ 8 ID và trọng số của mỗi lớp.

use llmk_consts::decoder::exp::copy_plan::g1::HISTORY;

#[derive(Clone, Copy, Default)]
struct Route {
    token: u64,
    ids: [u8; 8],
    /// Số ô có nghĩa trong `ids` (`top_k`); đuôi không được tính là phiếu cho expert 0.
    len: u8,
    mask: [u64; 4],
}

impl Route {
    fn new(token: u64, ids: &[u32]) -> Self {
        let mut row = Self {
            token,
            ..Self::default()
        };
        for (dst, &id) in row.ids.iter_mut().zip(ids) {
            *dst = id as u8;
            row.mask[id as usize / 64] |= 1 << (id % 64);
            row.len += 1;
        }
        row
    }

    fn ids(&self) -> &[u8] {
        &self.ids[..usize::from(self.len)]
    }

    fn overlap(&self, old: &Self) -> u32 {
        self.mask
            .iter()
            .zip(old.mask)
            .map(|(a, b)| (a & b).count_ones())
            .sum()
    }
}

struct Layer {
    // Hai lần trượt mới nhất cho mỗi ID. Đồng hồ bắt đầu sau HISTORY.
    missed: [[u64; 2]; 256],
    recent: u32,
    repeats: u32,
    routes: [Route; HISTORY],
    predicted: Option<(u64, u8)>,
}

impl Default for Layer {
    fn default() -> Self {
        Self {
            missed: [[0; 2]; 256],
            recent: 0,
            repeats: 0,
            routes: [Route::default(); HISTORY],
            predicted: None,
        }
    }
}

impl Layer {
    // Ba lần trượt trong một cửa sổ. Lớp ít tái sử dụng expert
    // phải có ba lần gần nhau hơn để lấy chỗ của expert đã nóng.
    fn eligible(&self, id: usize, now: u64) -> bool {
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
    lookahead: bool,
    pub uploads: usize,
    pub hits: usize,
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
            Some("2") => Some(Self::new(n, true)),
            Some("1") => Some(Self::new(n, false)),
            None if auto => Some(Self::new(n, false)),
            _ => None,
        }
    }

    pub fn mode(&self) -> u8 {
        if self.lookahead { 2 } else { 1 }
    }

    fn new(n: usize, lookahead: bool) -> Self {
        Self {
            layers: (0..n).map(|_| Layer::default()).collect(),
            token: HISTORY as u64,
            lookahead,
            uploads: 0,
            hits: 0,
            journal: Vec::new(),
            verifying: false,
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
        self.uploads = 0;
        self.hits = 0;
    }

    pub fn prefetched(&self, layer: usize) -> bool {
        self.layers[layer]
            .predicted
            .is_some_and(|(when, _)| when == self.token)
    }

    pub fn uploaded(&mut self, layer: usize, id: u8) {
        self.layers[layer].predicted = Some((self.token, id));
        self.layers[layer].missed[id as usize] = [0; 2];
        self.uploads += 1;
    }

    pub fn begin_token(&mut self) {
        self.token += 1;
        self.uploads = 0;
        self.hits = 0;
    }

    pub fn observe(&mut self, layer: usize, route: crate::exp::ffn::Routed<'_>) -> Option<u8> {
        if !self.lookahead {
            return None;
        }
        let (past, future) = self.layers.split_at_mut(layer + 1);
        let here = &mut past[layer];
        if let Some((when, id)) = here.predicted.take()
            && when == self.token
        {
            self.hits += usize::from(
                (route.ids().iter().enumerate()).any(|(i, &r)| r == id as u32 && route.hit(i)),
            );
        }
        let current = Route::new(self.token, route.ids());
        let at = self.token as usize % HISTORY;
        let mut guess = None;
        if let Some(next) = future.first() {
            // Hai route của cùng token cũ phải còn nguyên trước khi ghi đè vòng.
            // Chỉ xét ID vừa trượt, có ít nhất hai phiếu từ các lần
            // lớp hiện tại chọn >= 6/8 expert giống nhau.
            let mut seen = [0u64; 4];
            'search: for back in 1..=HISTORY {
                let i = (at + HISTORY - back) % HISTORY;
                let old = self.token - back as u64;
                if here.routes[i].token != old
                    || next.routes[i].token != old
                    || current.overlap(&here.routes[i]) < 6
                {
                    continue;
                }
                for &id in next.routes[i].ids() {
                    let k = id as usize;
                    if !next.eligible(k, self.token) {
                        continue;
                    }
                    let bit = 1 << (k % 64);
                    if seen[k / 64] & bit != 0 {
                        guess = Some(id);
                        break 'search;
                    }
                    seen[k / 64] |= bit;
                }
            }
        }
        here.routes[at] = current;
        guess
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exp::ffn::Routed;

    fn route(first: u32) -> [u32; 25] {
        let mut rb = [0; 25];
        for (i, id) in rb[..8].iter_mut().enumerate() {
            *id = (first + i as u32) % 256;
        }
        rb
    }

    #[test]
    fn verify_rolls_back_only_rejected_misses() {
        let run = |n, keep| {
            let mut c = DecodeCache::new(2, true);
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
        assert_eq!(DecodeCache::select(2, None, true).unwrap().mode(), 1);
        assert_eq!(DecodeCache::select(2, Some("2"), false).unwrap().mode(), 2);
    }

    #[test]
    fn admission_is_local_and_budget_preserves_evidence() {
        let mut c = DecodeCache::new(2, false);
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
    fn low_reuse_shortens_the_window_without_affecting_other_layers() {
        let mut c = DecodeCache::new(2, false);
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

    #[test]
    fn short_route_does_not_vote_for_expert_zero() {
        let row = Route::new(7, &[5, 9, 200, 255]);
        assert_eq!(row.ids(), &[5, 9, 200, 255]);
        assert_eq!(row.overlap(&Route::new(8, &[0, 9, 255])), 2);
        assert_eq!(Route::new(9, &[3; 8]).ids().len(), 8);
    }

    #[test]
    fn next_layer_prediction_needs_two_matches_and_an_actual_gpu_hit() {
        for hit in [false, true] {
            let mut c = DecodeCache::new(2, true);
            for _ in 0..2 {
                c.begin_token();
                assert_eq!(c.observe(0, Routed::new(&route(0), 8)), None);
                assert_eq!(c.observe(1, Routed::new(&route(255), 8)), None);
                assert!(!c.miss(1, 255, true));
            }
            c.begin_token();
            assert_eq!(c.observe(0, Routed::new(&route(2), 8)), Some(255));
            c.uploaded(1, 255);
            assert!(c.prefetched(1));
            assert!(!c.prefetched(0));
            let mut rb = route(255);
            rb[16] = u32::from(hit);
            assert_eq!(c.observe(1, Routed::new(&rb, 8)), None);
            assert_eq!((c.uploads, c.hits), (1, usize::from(hit)));
            c.begin_token();
            assert_eq!((c.uploads, c.hits), (0, 0));
            assert_eq!(c.observe(0, Routed::new(&route(0), 8)), None);
        }
    }

    #[test]
    fn expired_history_and_unrelated_routes_do_not_prefetch() {
        let mut c = DecodeCache::new(2, true);
        for _ in 0..2 {
            c.begin_token();
            c.observe(0, Routed::new(&route(20), 8));
            c.observe(1, Routed::new(&route(100), 8));
            assert!(!c.miss(1, 100, true));
        }
        c.begin_token();
        assert_eq!(c.observe(0, Routed::new(&route(23), 8)), None);
        for _ in 0..HISTORY {
            c.begin_token();
            c.observe(0, Routed::new(&route(200), 8));
            c.observe(1, Routed::new(&route(180), 8));
        }
        c.begin_token();
        assert_eq!(c.observe(0, Routed::new(&route(20), 8)), None);
        assert!(!c.miss(1, 100, true));
    }
}
