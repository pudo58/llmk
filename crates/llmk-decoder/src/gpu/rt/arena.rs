//! R8: VRAM cho cache expert cấp theo khối nhiều slot thay vì một `cuMemAlloc` mỗi expert.
//!
//! Module này chỉ giữ sổ địa chỉ, không gọi driver: `Runtime` cấp và trả khối, còn chọn expert
//! nào ở lại vẫn theo LRU của `Runtime`. Nhờ vậy test được không cần GPU.

pub(super) use llmk_consts::decoder::gpu::rt::arena::MAX_BLOCK;

/// Nguồn bộ nhớ của một slot expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Backing {
    /// Cấp riêng như R7; `free_ptr(slot.ptr)` khi bỏ.
    Own,
    /// Ô `index` của khối `block`; chỉ khối được trả driver, không bao giờ trả `slot.ptr`.
    Arena { block: u32, index: u32 },
}

/// Một lần `cuMemAlloc` chứa `slots` expert liền nhau, cách nhau `stride` byte.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Block {
    pub(super) base: u64,
    slots: u32,
    /// Bit `i` bật khi ô `i` đang gắn một expert.
    used: u64,
}

impl Block {
    fn full(&self) -> bool {
        self.used.count_ones() == self.slots
    }
}

pub(super) struct Arena {
    pub(super) stride: usize,
    /// Chỉ số khối ổn định: khối trả driver để lại `None`, không dời khối khác.
    blocks: Vec<Option<Block>>,
    capacity: usize,
    free: usize,
}

impl Arena {
    pub(super) fn new(stride: usize) -> Self {
        Self {
            stride,
            blocks: Vec::new(),
            capacity: 0,
            free: 0,
        }
    }

    /// Số slot vật lý đã cấp, kể cả slot trống.
    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    /// Slot đã cấp nhưng chưa gắn expert.
    pub(super) fn free(&self) -> usize {
        self.free
    }

    pub(super) fn block_count(&self) -> usize {
        self.blocks.iter().flatten().count()
    }

    /// Địa chỉ gốc của mọi khối còn sống: đúng những con trỏ cần `free_ptr`.
    pub(super) fn bases(&self) -> impl Iterator<Item = u64> + '_ {
        self.blocks.iter().flatten().map(|b| b.base)
    }

    /// Ghi nhận khối vừa cấp ở `base`, `slots` ô. Trả chỉ số khối.
    pub(super) fn add_block(&mut self, base: u64, slots: usize) -> u32 {
        assert!((1..=MAX_BLOCK).contains(&slots), "khối expert {slots} ô");
        let block = Block {
            base,
            slots: slots as u32,
            used: 0,
        };
        self.capacity += slots;
        self.free += slots;
        if let Some(at) = self.blocks.iter().position(Option::is_none) {
            self.blocks[at] = Some(block);
            at as u32
        } else {
            self.blocks.push(Some(block));
            (self.blocks.len() - 1) as u32
        }
    }

    /// Lấy một ô trống: khối dùng nhiều nhất mà chưa đầy, trong khối lấy bit thấp nhất. Gom
    /// expert vào ít khối để khối rỗng trả được driver khi thiếu VRAM.
    pub(super) fn take(&mut self) -> Option<(u64, Backing)> {
        let stride = self.stride as u64;
        let (at, block) = self
            .blocks
            .iter_mut()
            .enumerate()
            .filter_map(|(i, b)| b.as_mut().map(|b| (i, b)))
            .filter(|(_, b)| !b.full())
            .max_by_key(|(i, b)| (b.used.count_ones(), std::cmp::Reverse(*i)))?;
        let index = (!block.used).trailing_zeros();
        block.used |= 1 << index;
        self.free -= 1;
        let ptr = block.base + u64::from(index) * stride;
        Some((
            ptr,
            Backing::Arena {
                block: at as u32,
                index,
            },
        ))
    }

    /// Trả ô về khối. Khối vẫn giữ VRAM cho tới `take_block`/`take_empty`.
    pub(super) fn put(&mut self, backing: Backing) {
        let Backing::Arena { block, index } = backing else {
            return;
        };
        let b = self.blocks[block as usize]
            .as_mut()
            .expect("ô expert thuộc khối đã trả");
        let bit = 1u64 << index;
        assert!(b.used & bit != 0, "trả ô expert hai lần");
        b.used &= !bit;
        self.free += 1;
    }

    /// Chỉ số khối rỗng đầu tiên.
    pub(super) fn empty_block(&self) -> Option<u32> {
        self.blocks
            .iter()
            .position(|b| b.as_ref().is_some_and(|b| b.used == 0))
            .map(|at| at as u32)
    }

    /// Địa chỉ gốc của khối `block` khi nó còn sống và rỗng. Caller trả driver trước rồi mới
    /// `take_block`, để lỗi `cuMemFree` không làm sổ lệch driver.
    pub(super) fn empty_base(&self, block: u32) -> Option<u64> {
        self.blocks
            .get(block as usize)?
            .as_ref()
            .filter(|b| b.used == 0)
            .map(|b| b.base)
    }

    /// Gỡ khối `block`, phải rỗng.
    pub(super) fn take_block(&mut self, block: u32) -> Option<Block> {
        let slot = self.blocks.get_mut(block as usize)?;
        if slot.as_ref().is_none_or(|b| b.used != 0) {
            return None;
        }
        let b = slot.take()?;
        self.capacity -= b.slots as usize;
        self.free -= b.slots as usize;
        Some(b)
    }

    /// Kiểm sổ khớp với các backing đang gắn (test và `debug_assert`).
    #[cfg(test)]
    pub(super) fn check(&self, live: &[Backing]) {
        let mut seen = std::collections::HashSet::new();
        let mut used = 0usize;
        for &b in live {
            let Backing::Arena { block, index } = b else {
                continue;
            };
            assert!(seen.insert((block, index)), "hai expert cùng ô");
            let blk = self.blocks[block as usize].as_ref().expect("khối sống");
            assert!(index < blk.slots && blk.used & (1 << index) != 0);
            used += 1;
        }
        let bits: usize = self
            .blocks
            .iter()
            .flatten()
            .map(|b| b.used.count_ones() as usize)
            .sum();
        assert_eq!(bits, used);
        let cap: usize = self.blocks.iter().flatten().map(|b| b.slots as usize).sum();
        assert_eq!(cap, self.capacity);
        assert_eq!(self.free + used, self.capacity);
    }
}

/// Số ô của khối mới: `usable` là VRAM trống trừ phần dự phòng, `remaining` là số slot còn
/// được cấp dưới `cap`. Khối lớn chỉ khi còn dư nhiều, để thu hồi không quá thô khi gần đầy.
pub(super) fn block_slots(usable: u64, stride: usize, remaining: usize) -> usize {
    let stride = stride as u64;
    if stride == 0 {
        return 0;
    }
    let fit = usize::try_from(usable / stride).unwrap_or(usize::MAX);
    let want = if usable >= (256 << 20) + MAX_BLOCK as u64 * stride {
        MAX_BLOCK
    } else if usable >= (32 << 20) + 8 * stride {
        8
    } else {
        1
    };
    want.min(fit).min(remaining)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SLOT: usize = 2_039_808;

    #[test]
    fn expert_arena_layout_and_block_sizes() {
        assert_eq!(SLOT % 256, 0);
        assert_eq!(block_slots(4 << 30, SLOT, 2048), 32);
        assert_eq!(block_slots(4 << 30, SLOT, 12), 12);
        assert_eq!(block_slots(100 << 20, SLOT, 2048), 8);
        assert_eq!(block_slots(3 * SLOT as u64, SLOT, 2048), 1);
        assert_eq!(block_slots(SLOT as u64 - 1, SLOT, 2048), 0);
        assert_eq!(block_slots(4 << 30, SLOT, 0), 0);
        let mut a = Arena::new(SLOT);
        let b = a.add_block(0x1000_0000, 32);
        for i in 0..32u64 {
            let (ptr, back) = a.take().unwrap();
            assert_eq!(ptr, 0x1000_0000 + i * SLOT as u64);
            assert_eq!(
                back,
                Backing::Arena {
                    block: b,
                    index: i as u32
                }
            );
        }
        assert!(a.take().is_none());
        assert_eq!((a.capacity(), a.free()), (32, 0));
    }

    #[test]
    fn expert_arena_reuses_holes_without_aliasing() {
        let mut a = Arena::new(SLOT);
        a.add_block(1 << 32, 32);
        a.add_block(2 << 32, 32);
        a.add_block(3 << 32, 1);
        let mut live: Vec<Backing> = (0..65).map(|_| a.take().unwrap().1).collect();
        a.check(&live);
        for i in [64usize, 32, 31, 1, 0] {
            a.put(live.remove(i));
            a.check(&live);
        }
        assert_eq!(a.free(), 5);
        for _ in 0..5 {
            live.push(a.take().unwrap().1);
            a.check(&live);
        }
        assert!(a.take().is_none());
        // Trả hết khối 2 (1 ô) rồi thu hồi: chỉ khối rỗng được gỡ.
        let i = live
            .iter()
            .position(|b| matches!(b, Backing::Arena { block: 2, .. }))
            .unwrap();
        a.put(live.remove(i));
        let at = a.empty_block().unwrap();
        assert_eq!(a.empty_base(at), Some(3 << 32));
        assert_eq!(a.take_block(at).unwrap().base, 3 << 32);
        assert!(a.empty_block().is_none());
        assert_eq!(a.capacity(), 64);
        a.check(&live);
        // Khối mới dùng lại chỉ số trống.
        assert_eq!(a.add_block(4 << 32, 8), 2);
        assert_eq!(a.block_count(), 3);
    }

    #[test]
    fn expert_arena_take_block_refuses_used_block() {
        let mut a = Arena::new(SLOT);
        let b = a.add_block(1 << 32, 2);
        let (_, x) = a.take().unwrap();
        assert!(a.take_block(b).is_none());
        a.put(x);
        assert_eq!(a.take_block(b).unwrap().base, 1 << 32);
        assert_eq!((a.capacity(), a.free(), a.block_count()), (0, 0, 0));
        assert_eq!(a.bases().count(), 0);
    }

    #[test]
    #[should_panic(expected = "trả ô expert hai lần")]
    fn expert_arena_rejects_double_put() {
        let mut a = Arena::new(SLOT);
        a.add_block(1 << 32, 2);
        let (_, x) = a.take().unwrap();
        a.put(x);
        a.put(x);
    }

    /// Phía R8 dùng đúng `lru_victim` của runtime trên `HashMap` như `Runtime.experts`, cùng
    /// arena; phía R7 là oracle độc lập (cây theo `last` chỉ chứa expert rảnh, mỗi expert một
    /// allocation). Trên cùng chuỗi giữ/thả, tập expert, số người giữ và quyết định nhận phải trùng.
    #[test]
    fn expert_arena_preserves_logical_lru() {
        use super::super::{LruEntry, lru_victim};
        use std::collections::{BTreeMap, HashMap};

        #[derive(Default)]
        struct Oracle {
            users: BTreeMap<u32, (u64, u32)>,
            idle: BTreeMap<u64, u32>,
            clock: u64,
        }
        impl Oracle {
            fn hold(&mut self, key: u32, cap: usize) -> bool {
                self.clock += 1;
                if let Some(s) = self.users.get_mut(&key) {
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
        }

        #[derive(Default)]
        struct R8 {
            experts: HashMap<u32, LruEntry>,
            clock: u64,
        }
        impl R8 {
            fn hold(&mut self, key: u32, cap: usize, arena: &mut Arena) -> bool {
                self.clock += 1;
                if let Some(e) = self.experts.get_mut(&key) {
                    e.last = self.clock;
                    e.users += 1;
                    return true;
                }
                let backing = if self.experts.len() >= cap {
                    let view = self.experts.iter().map(|(k, e)| (*k, *e));
                    let Some(v) = lru_victim(view, SLOT) else {
                        return false;
                    };
                    self.experts.remove(&v).unwrap().backing
                } else if let Some((_, b)) = arena.take() {
                    b
                } else {
                    let n = block_slots(u64::MAX, SLOT, cap - arena.capacity());
                    arena.add_block(0x1_0000_0000 * (arena.block_count() as u64 + 1), n);
                    arena.take().unwrap().1
                };
                let entry = LruEntry {
                    users: 1,
                    bytes: SLOT,
                    last: self.clock,
                    backing,
                    sole: false,
                };
                self.experts.insert(key, entry);
                true
            }
        }

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for cap in [1usize, 2, 7, 31, 32, 33, 63, 64, 65, 128, 300, 2048] {
            let mut r7 = Oracle::default();
            let mut r8 = R8::default();
            let mut arena = Arena::new(SLOT);
            let mut held: Vec<u32> = Vec::new();
            for _ in 0..10_000 {
                if next() % 3 != 0 || held.is_empty() {
                    let key = (next() % (cap as u64 * 3 + 5)) as u32;
                    let a = r7.hold(key, cap);
                    assert_eq!(a, r8.hold(key, cap, &mut arena));
                    if a {
                        held.push(key);
                    }
                } else {
                    let key = held.swap_remove((next() % held.len() as u64) as usize);
                    r7.release(key);
                    r8.experts.get_mut(&key).unwrap().users -= 1;
                }
                let want: Vec<(u32, u64, u32)> =
                    r7.users.iter().map(|(k, s)| (*k, s.0, s.1)).collect();
                let mut got: Vec<(u32, u64, u32)> = r8
                    .experts
                    .iter()
                    .map(|(k, e)| (*k, e.last, e.users))
                    .collect();
                got.sort_unstable();
                assert_eq!(want, got);
                assert!(arena.capacity() <= cap);
                let live: Vec<Backing> = r8.experts.values().map(|e| e.backing).collect();
                arena.check(&live);
            }
        }
    }

    /// `reclaim_pick` của runtime: bỏ qua khối có expert đang giữ, chọn khối cũ nhất theo lần
    /// dùng gần nhất của cả khối, và trả `None` khi khối nào cũng có expert đang giữ.
    #[test]
    fn expert_arena_reclaim_skips_held_blocks() {
        use super::super::{LruEntry, lru_victim, reclaim_pick};
        let e = |block: u32, index: u32, last: u64, users: u32| LruEntry {
            users,
            bytes: SLOT,
            last,
            backing: Backing::Arena { block, index },
            sole: false,
        };
        let own = LruEntry {
            users: 0,
            bytes: SLOT,
            last: 0,
            backing: Backing::Own,
            sole: false,
        };
        // Khối 0 chứa expert cũ nhất nhưng có một expert đang giữ.
        let mut slots = vec![e(0, 0, 1, 0), e(0, 1, 2, 1), e(1, 0, 9, 0), e(1, 1, 5, 0)];
        slots.extend([e(2, 0, 7, 0), e(2, 1, 8, 0), own]);
        assert_eq!(reclaim_pick(slots.iter().copied()), Some(2));
        // Hoà lần dùng mới nhất: khối ít expert hơn.
        let tie = [e(3, 0, 4, 0), e(3, 1, 4, 0), e(4, 0, 4, 0)];
        assert_eq!(reclaim_pick(tie.iter().copied()), Some(4));
        // Bản duy nhất: khối của nó đi sau, và chính nó chỉ bị đẩy khi hết expert khác.
        let only = LruEntry {
            sole: true,
            ..e(5, 0, 1, 0)
        };
        assert_eq!(reclaim_pick([only, e(6, 0, 9, 0)].into_iter()), Some(6));
        let lone = |rest: &[(u32, LruEntry)]| lru_victim(rest.iter().copied(), SLOT);
        assert_eq!(lone(&[(1, only), (2, e(6, 0, 9, 0))]), Some(2));
        assert_eq!(lone(&[(1, only), (2, e(6, 0, 9, 1))]), Some(1));
        let held = [e(0, 0, 1, 1), e(1, 0, 2, 2), own];
        assert_eq!(reclaim_pick(held.iter().copied()), None);
    }
}
