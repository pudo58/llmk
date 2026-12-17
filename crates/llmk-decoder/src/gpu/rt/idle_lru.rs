//! R8e: chỉ mục LRU của expert rảnh (`users == 0`) theo lần dùng gần nhất.
//!
//! `Runtime.experts` vẫn là sổ chính; cây chỉ giữ `last -> key` của expert rảnh để chọn nạn nhân
//! mà không quét cả cache. Đặc tả: astra, `gpt/plan-24.md` mục F.
//!
//! Đáp án phải trùng `lru_victim` (quét sổ, `last` nhỏ nhất trong expert rảnh đủ chỗ, hoà thì
//! phần tử gặp trước trong `HashMap`). Đồng hồ LRU tăng một mỗi lần đóng dấu nên `last` không
//! trùng nhau; khi có trùng (đồng hồ quay vòng, hay sổ lệch) chỉ mục tự tắt và runtime quay về
//! quét, không tự phân xử hoà theo khoá.
use llmk_consts::decoder::gpu::rt::idle_lru::PROBES;
use std::collections::BTreeMap;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Pick<K> {
    Found(K),
    /// Không expert rảnh nào đủ chỗ (đã xét hết cây).
    Empty,
    /// Chỉ mục không trả lời được: caller quét như cũ.
    Scan,
}

/// Trạng thái của một expert trong sổ chính, đủ để kiểm entry của cây.
#[derive(Clone, Copy)]
pub(super) struct SlotView {
    pub users: u32,
    pub bytes: usize,
    pub last: u64,
}

pub(super) struct IdleLru<K> {
    by_last: BTreeMap<u64, K>,
    enabled: bool,
    /// Đã gặp trùng `last` hay sổ lệch: từ đây mọi lần chọn đều quét.
    fallback: bool,
    pub(super) probes: u64,
    pub(super) adds: u64,
    pub(super) dels: u64,
}

impl<K: Copy + Eq + std::fmt::Debug> IdleLru<K> {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            by_last: BTreeMap::new(),
            enabled,
            fallback: false,
            probes: 0,
            adds: 0,
            dels: 0,
        }
    }

    /// Có cần duy trì cây không. Tắt (hay đã fallback) thì caller khỏi gọi `insert`/`remove`.
    pub(super) fn live(&self) -> bool {
        self.enabled && !self.fallback
    }

    pub(super) fn is_fallback(&self) -> bool {
        self.fallback
    }

    /// Expert `key` vừa rảnh với dấu `last`.
    pub(super) fn insert(&mut self, last: u64, key: K) {
        if !self.live() {
            return;
        }
        self.adds += 1;
        if let Some(prev) = self.by_last.insert(last, key)
            && prev != key
        {
            self.disable();
        }
    }

    /// Expert `key` (dấu `last`) thôi rảnh hoặc rời cache.
    pub(super) fn remove(&mut self, last: u64, key: K) {
        if !self.live() {
            return;
        }
        self.dels += 1;
        match self.by_last.remove(&last) {
            Some(prev) if prev == key => {}
            other => {
                debug_assert!(
                    false,
                    "chỉ mục LRU lệch sổ: {last} có {other:?}, cần {key:?}"
                );
                self.disable();
            }
        }
    }

    /// Bỏ cây, từ đây chọn bằng quét. Trả `true` nếu đây là lần tắt đầu.
    pub(super) fn disable(&mut self) -> bool {
        let first = self.live();
        self.fallback = true;
        self.by_last.clear();
        first
    }

    /// Nạn nhân: expert rảnh `last` nhỏ nhất có ít nhất `bytes` byte. `lookup` đọc sổ chính.
    /// Không đổi cây; entry không khớp sổ thì tắt chỉ mục và trả `Scan`.
    pub(super) fn pick(
        &mut self,
        bytes: usize,
        lookup: impl Fn(&K) -> Option<SlotView>,
    ) -> Pick<K> {
        if !self.live() {
            return Pick::Scan;
        }
        for (seen, (&last, key)) in self.by_last.iter().enumerate() {
            if seen == PROBES {
                return Pick::Scan;
            }
            self.probes += 1;
            match lookup(key) {
                Some(s) if s.users == 0 && s.last == last => {
                    if s.bytes >= bytes {
                        return Pick::Found(*key);
                    }
                }
                _ => {
                    debug_assert!(false, "chỉ mục LRU lệch sổ ở {key:?}");
                    self.disable();
                    return Pick::Scan;
                }
            }
        }
        Pick::Empty
    }

    /// Test: cây chứa đúng các expert rảnh của sổ, mỗi expert một entry với dấu hiện tại.
    #[cfg(test)]
    pub(super) fn check(&self, slots: impl Iterator<Item = (K, SlotView)>) {
        if !self.live() {
            assert!(self.by_last.is_empty());
            return;
        }
        let mut idle = 0;
        for (key, s) in slots {
            if s.users == 0 {
                idle += 1;
                assert_eq!(self.by_last.get(&s.last), Some(&key), "thiếu expert rảnh");
            }
        }
        assert_eq!(self.by_last.len(), idle, "cây có expert không rảnh");
    }
}

#[cfg(test)]
mod tests {
    use super::super::{LruEntry, lru_victim};
    use super::*;
    use std::collections::{BTreeMap, HashMap};

    const SLOT: usize = 1 << 20;

    /// Mô hình sổ chính theo đúng các chuyển trạng thái của `Runtime` (giữ, thả, đóng dấu,
    /// chèn, đẩy), duy trì cây qua cùng các helper như runtime.
    struct Book {
        experts: HashMap<u32, LruEntry>,
        idle: IdleLru<u32>,
        clock: u64,
        /// Đột biến: bỏ một loại cập nhật cây để chắc test bắt được.
        skip: Option<&'static str>,
    }

    impl Book {
        fn new(skip: Option<&'static str>) -> Self {
            Self {
                experts: HashMap::new(),
                idle: IdleLru::new(true),
                clock: 0,
                skip,
            }
        }
        fn tick(&mut self) -> u64 {
            self.clock = self.clock.wrapping_add(1);
            if self.clock == 0 {
                self.idle.disable();
            }
            self.clock
        }
        fn view(&self) -> impl Iterator<Item = (u32, SlotView)> + '_ {
            self.experts.iter().map(|(k, e)| {
                (
                    *k,
                    SlotView {
                        users: e.users,
                        bytes: e.bytes,
                        last: e.last,
                    },
                )
            })
        }
        fn acquire(&mut self, key: u32) {
            let last = self.tick();
            let e = self.experts.get_mut(&key).unwrap();
            if e.users == 0 && self.skip != Some("acquire") {
                self.idle.remove(e.last, key);
            }
            e.last = last;
            e.users += 1;
        }
        fn release(&mut self, key: u32) {
            let e = self.experts.get_mut(&key).unwrap();
            let before = e.users;
            e.users = e.users.saturating_sub(1);
            if before == 1 && self.skip != Some("release") {
                self.idle.insert(e.last, key);
            }
        }
        fn stamp(&mut self, key: u32) {
            if !self.experts.contains_key(&key) {
                return;
            }
            let last = self.tick();
            let e = self.experts.get_mut(&key).unwrap();
            if e.users == 0 && self.skip != Some("stamp") {
                self.idle.remove(e.last, key);
                self.idle.insert(last, key);
            }
            e.last = last;
        }
        fn detach(&mut self, key: u32) -> LruEntry {
            let e = self.experts.remove(&key).unwrap();
            if e.users == 0 && self.skip != Some("detach") {
                self.idle.remove(e.last, key);
            }
            e
        }
        /// Nạn nhân theo chỉ mục, quét khi chỉ mục không trả lời; luôn so với quét.
        fn victim(&mut self, bytes: usize) -> Option<u32> {
            let experts = &self.experts;
            let pick = self.idle.pick(bytes, |k| {
                experts.get(k).map(|e| SlotView {
                    users: e.users,
                    bytes: e.bytes,
                    last: e.last,
                })
            });
            let scan = lru_victim(self.experts.iter().map(|(k, e)| (*k, *e)), bytes);
            let got = match pick {
                Pick::Found(k) => Some(k),
                Pick::Empty => None,
                Pick::Scan => scan,
            };
            assert_eq!(got, scan, "chỉ mục chọn khác quét");
            got
        }
        /// Giữ `key`: trúng thì đóng dấu và tăng người giữ; trượt thì chèn, đẩy nạn nhân khi đầy.
        fn hold(&mut self, key: u32, cap: usize, bytes: usize) -> bool {
            if self.experts.contains_key(&key) {
                self.acquire(key);
                return true;
            }
            if self.experts.len() >= cap {
                let Some(v) = self.victim(bytes) else {
                    return false;
                };
                self.detach(v);
            }
            let last = self.tick();
            self.experts.insert(
                key,
                LruEntry {
                    users: 1,
                    bytes,
                    last,
                    backing: super::super::Backing::Own,
                },
            );
            true
        }
    }

    /// Oracle độc lập (như `expert_arena_preserves_logical_lru`): cây expert rảnh riêng.
    #[derive(Default)]
    struct Oracle {
        users: BTreeMap<u32, (u64, u32)>,
        idle: BTreeMap<u64, u32>,
        clock: u64,
    }
    impl Oracle {
        // Đồng hồ chỉ tăng khi expert thật sự được đóng dấu, như `Runtime::tick`.
        fn hold(&mut self, key: u32, cap: usize) -> bool {
            if let Some(s) = self.users.get_mut(&key) {
                self.clock += 1;
                if s.1 == 0 {
                    self.idle.remove(&s.0);
                }
                s.0 = self.clock;
                s.1 += 1;
                return true;
            }
            if self.users.len() >= cap {
                let Some((&last, &victim)) = self.idle.iter().next() else {
                    return false;
                };
                self.idle.remove(&last);
                self.users.remove(&victim);
            }
            self.clock += 1;
            self.users.insert(key, (self.clock, 1));
            true
        }
        fn release(&mut self, key: u32) {
            let s = self.users.get_mut(&key).unwrap();
            s.1 -= 1;
            if s.1 == 0 {
                self.idle.insert(s.0, key);
            }
        }
        fn stamp(&mut self, key: u32) {
            self.clock += 1;
            if let Some(s) = self.users.get_mut(&key) {
                if s.1 == 0 {
                    self.idle.remove(&s.0);
                    self.idle.insert(self.clock, key);
                }
                s.0 = self.clock;
            }
        }
    }

    /// Chuỗi ngẫu nhiên giữ/thả/đóng dấu: oracle, quét của runtime và chỉ mục phải trùng.
    fn random_run(seed: u64, cap: usize, ops: usize, skip: Option<&'static str>) {
        let mut seed = seed;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut oracle = Oracle::default();
        let mut book = Book::new(skip);
        let mut held: Vec<u32> = Vec::new();
        for _ in 0..ops {
            let roll = next() % 6;
            if roll < 3 || held.is_empty() {
                let key = (next() % (cap as u64 * 3 + 5)) as u32;
                let a = oracle.hold(key, cap);
                assert_eq!(a, book.hold(key, cap, SLOT));
                if a {
                    held.push(key);
                }
            } else if roll < 5 {
                let key = held.swap_remove((next() % held.len() as u64) as usize);
                oracle.release(key);
                book.release(key);
            } else {
                // touch/restamp: trúng hay không, đồng hồ của oracle vẫn tăng như runtime chỉ
                // tăng khi trúng; giữ hai đồng hồ khớp bằng cách chỉ đóng dấu expert có trong sổ.
                let key = (next() % (cap as u64 * 3 + 5)) as u32;
                if book.experts.contains_key(&key) {
                    oracle.stamp(key);
                    book.stamp(key);
                }
            }
            let want: Vec<(u32, u64, u32)> =
                oracle.users.iter().map(|(k, s)| (*k, s.0, s.1)).collect();
            let mut got: Vec<(u32, u64, u32)> = book
                .experts
                .iter()
                .map(|(k, e)| (*k, e.last, e.users))
                .collect();
            got.sort_unstable();
            assert_eq!(want, got);
            assert_eq!(oracle.idle.len(), book.idle.by_last.len(), "số expert rảnh");
            book.idle.check(book.view());
        }
        assert!(!book.idle.is_fallback(), "chỉ mục tự tắt khi không có hoà");
    }

    #[test]
    fn idle_lru_matches_oracle_and_scan() {
        for (i, cap) in [1usize, 2, 7, 31, 32, 33, 63, 64, 65, 128, 300, 2048]
            .into_iter()
            .enumerate()
        {
            for seed in [0x9e37_79b9_7f4a_7c15u64, 0x1234_5678_9abc_def1] {
                random_run(seed ^ i as u64, cap, 10_000, None);
            }
        }
    }

    /// Bỏ từng loại cập nhật cây thì test ngẫu nhiên phải hỏng (đột biến, astra F9 test 6).
    #[test]
    fn idle_lru_mutations_are_caught() {
        for skip in ["acquire", "release", "stamp", "detach"] {
            let caught = std::panic::catch_unwind(|| {
                for cap in [7usize, 64] {
                    random_run(0x9e37_79b9_7f4a_7c15, cap, 4_000, Some(skip));
                }
            });
            assert!(caught.is_err(), "đột biến `{skip}` không bị bắt");
        }
    }

    /// Chuỗi chuyển trạng thái khó (astra F9 test 2), kiểm cây sau từng bước.
    #[test]
    fn idle_lru_hard_transitions() {
        let mut b = Book::new(None);
        let check = |b: &Book, users: u32, idle: bool| {
            assert_eq!(b.experts[&1].users, users);
            assert_eq!(b.idle.by_last.get(&b.experts[&1].last) == Some(&1), idle);
            b.idle.check(b.view());
        };
        assert!(b.hold(1, 4, SLOT));
        check(&b, 1, false);
        b.acquire(1);
        check(&b, 2, false);
        b.release(1);
        check(&b, 1, false);
        b.release(1);
        check(&b, 0, true);
        // Thả thừa: `saturating_sub` giữ 0, không thêm entry lần hai.
        b.release(1);
        check(&b, 0, true);
        let before = b.experts[&1].last;
        b.stamp(1);
        assert!(b.experts[&1].last > before);
        check(&b, 0, true);
        b.acquire(1);
        check(&b, 1, false);
        b.stamp(1);
        check(&b, 1, false);
        b.release(1);
        check(&b, 0, true);
        assert_eq!(b.victim(SLOT), Some(1));
        b.detach(1);
        assert!(b.idle.by_last.is_empty());
        assert_eq!(b.victim(SLOT), None);
    }

    /// Slot nhỏ cũ hơn và một slot lớn mới hơn: yêu cầu cỡ lớn quá tám lần xét thì quét, vẫn
    /// đúng; ít hơn tám slot nhỏ thì chỉ mục tự trả đúng (astra F9 test 3).
    #[test]
    fn idle_lru_mixed_sizes() {
        for small in [3usize, 10] {
            let mut b = Book::new(None);
            for k in 0..small as u32 {
                b.hold(k, 64, SLOT / 2);
                b.release(k);
            }
            b.hold(100, 64, SLOT);
            b.release(100);
            let experts = &b.experts;
            let pick = b.idle.pick(SLOT, |k| {
                experts.get(k).map(|e| SlotView {
                    users: e.users,
                    bytes: e.bytes,
                    last: e.last,
                })
            });
            if small < PROBES {
                assert_eq!(pick, Pick::Found(100));
            } else {
                assert_eq!(pick, Pick::Scan);
            }
            assert_eq!(b.victim(SLOT), Some(100));
            assert_eq!(b.victim(SLOT / 2), Some(0));
            assert_eq!(b.victim(SLOT * 2), None);
        }
    }

    /// Hoà `last` (sổ lệch) và đồng hồ quay vòng: chỉ mục tự tắt, chọn bằng quét (F9 test 5).
    #[test]
    fn idle_lru_tie_and_wrap_fall_back_to_scan() {
        let mut idle = IdleLru::new(true);
        idle.insert(5, 1u32);
        idle.insert(5, 2u32);
        assert!(idle.is_fallback());
        assert_eq!(idle.pick(1, |_| None), Pick::Scan);

        let mut b = Book::new(None);
        b.clock = u64::MAX - 3;
        for k in 0..6u32 {
            b.hold(k, 64, SLOT);
            b.release(k);
        }
        assert!(b.idle.is_fallback());
        // Sau quay vòng, expert 4 và 5 có dấu nhỏ hơn; quét chọn chúng như runtime cũ.
        assert_eq!(
            b.victim(SLOT),
            lru_victim(b.experts.iter().map(|(k, e)| (*k, *e)), SLOT)
        );
    }

    /// Tắt chỉ mục thì không giữ gì và luôn trả `Scan`.
    #[test]
    fn idle_lru_disabled_keeps_nothing() {
        let mut idle = IdleLru::new(false);
        idle.insert(1, 7u32);
        assert_eq!(idle.pick(1, |_| None), Pick::Scan);
        assert_eq!(idle.adds, 0);
        assert!(!idle.is_fallback());
    }
}
