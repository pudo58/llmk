mod order;
mod row_cache;

use std::collections::HashMap;
use std::fmt;

pub use order::sum_in_id_order;
pub use row_cache::{RowCache, RowKey, gather_rows_cached};

/// Khóa một routed expert. Cộng kết quả theo `expert` tăng dần, không theo thứ tự đĩa trả về.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

#[derive(Debug)]
pub enum CacheError {
    Io(String),
    NoFreeSlot,
    BadSlot,
    Overflow,
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "đọc expert: {msg}"),
            Self::NoFreeSlot => write!(f, "hết slot cache đang rảnh"),
            Self::BadSlot => write!(f, "slot không còn người giữ"),
            Self::Overflow => write!(f, "quá nhiều người giữ cùng một expert"),
        }
    }
}

impl std::error::Error for CacheError {}

pub trait RandomRead {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), CacheError>;
}

struct Slot {
    key: ExpertKey,
    data: Vec<u8>,
    users: u32,
    last_used: u64,
}

/// LRU nguyên expert. Slot có `users > 0` không bị thu hồi.
pub struct ExpertCache<R> {
    reader: R,
    slots: Vec<Option<Slot>>,
    index: HashMap<ExpertKey, usize>,
    clock: u64,
    reads: u64,
}

impl<R: RandomRead> ExpertCache<R> {
    pub fn new(reader: R, capacity: usize) -> Self {
        Self {
            reader,
            slots: (0..capacity).map(|_| None).collect(),
            index: HashMap::new(),
            clock: 0,
            reads: 0,
        }
    }

    pub fn read_count(&self) -> u64 {
        self.reads
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn reader_mut(&mut self) -> &mut R {
        &mut self.reader
    }

    /// Giữ expert đến khi `release`. Hai lần giữ cùng khóa chỉ gọi `fill` một lần.
    pub fn acquire_fill(
        &mut self,
        key: ExpertKey,
        len: usize,
        fill: impl FnOnce(&mut R, &mut [u8]) -> Result<(), CacheError>,
    ) -> Result<usize, CacheError> {
        if let Some(&slot) = self.index.get(&key) {
            let users = self.slots[slot]
                .as_ref()
                .expect("index trỏ tới slot sống")
                .users;
            let users = users.checked_add(1).ok_or(CacheError::Overflow)?;
            let last_used = self.tick();
            let held = self.slots[slot].as_mut().expect("index trỏ tới slot sống");
            held.users = users;
            held.last_used = last_used;
            return Ok(slot);
        }
        let slot = self.take_slot()?;
        let mut data = vec![0u8; len];
        self.reads += 1;
        fill(&mut self.reader, &mut data)?;
        let last_used = self.tick();
        self.slots[slot] = Some(Slot {
            key,
            data,
            users: 1,
            last_used,
        });
        self.index.insert(key, slot);
        Ok(slot)
    }

    /// Giữ expert đến khi `release`. Hai lần giữ cùng khóa chỉ đọc đĩa một lần.
    pub fn acquire(
        &mut self,
        key: ExpertKey,
        offset: u64,
        len: usize,
    ) -> Result<usize, CacheError> {
        self.acquire_fill(key, len, |reader, dst| reader.read_at(offset, dst))
    }

    pub fn bytes(&self, slot: usize) -> Result<&[u8], CacheError> {
        self.slots
            .get(slot)
            .and_then(|s| s.as_ref())
            .map(|s| s.data.as_slice())
            .ok_or(CacheError::BadSlot)
    }

    /// Đưa expert đã đọc xong vào slot, không giữ. Khóa đã có thì bỏ qua.
    pub(crate) fn store_idle(&mut self, key: ExpertKey, data: Vec<u8>) -> Result<bool, CacheError> {
        if self.index.contains_key(&key) {
            return Ok(false);
        }
        let slot = self.take_slot()?;
        let last_used = self.tick();
        self.reads += 1;
        self.slots[slot] = Some(Slot {
            key,
            data,
            users: 0,
            last_used,
        });
        self.index.insert(key, slot);
        Ok(true)
    }

    pub fn release(&mut self, slot: usize) -> Result<(), CacheError> {
        let users = self
            .slots
            .get(slot)
            .and_then(|s| s.as_ref())
            .map(|s| s.users)
            .ok_or(CacheError::BadSlot)?;
        if users == 0 {
            return Err(CacheError::BadSlot);
        }
        let last_used = self.tick();
        let held = self.slots[slot].as_mut().expect("slot vừa kiểm tra");
        held.users = users - 1;
        held.last_used = last_used;
        Ok(())
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn take_slot(&mut self) -> Result<usize, CacheError> {
        if let Some(slot) = self.slots.iter().position(|s| s.is_none()) {
            return Ok(slot);
        }
        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| {
                slot.as_ref()
                    .filter(|s| s.users == 0)
                    .map(|s| (s.last_used, i))
            })
            .min_by_key(|(used, index)| (*used, *index))
            .map(|(_, index)| index)
            .ok_or(CacheError::NoFreeSlot)?;
        let key = self.slots[victim]
            .as_ref()
            .expect("victim đang có dữ liệu")
            .key;
        self.index.remove(&key);
        self.slots[victim] = None;
        Ok(victim)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MemReader {
        data: Vec<u8>,
    }

    impl RandomRead for MemReader {
        fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), CacheError> {
            let start = offset as usize;
            let end = start + dst.len();
            let src = self
                .data
                .get(start..end)
                .ok_or_else(|| CacheError::Io("vượt file".into()))?;
            dst.copy_from_slice(src);
            Ok(())
        }
    }

    fn reader() -> MemReader {
        let mut data = vec![0u8; 8 * 16];
        for expert in 0..8u8 {
            data[expert as usize * 16] = expert;
        }
        MemReader { data }
    }

    #[test]
    fn one_slot_walks_eight_experts() {
        let mut cache = ExpertCache::new(reader(), 1);
        let mut got = Vec::new();
        for expert in 0..8u32 {
            let key = ExpertKey { layer: 3, expert };
            let slot = cache.acquire(key, expert as u64 * 16, 4).unwrap();
            got.push((expert, cache.bytes(slot).unwrap()[0]));
            cache.release(slot).unwrap();
        }
        assert_eq!(cache.read_count(), 8);
        assert_eq!(got, (0..8).map(|e| (e, e as u8)).collect::<Vec<_>>());
    }

    #[test]
    fn second_acquire_of_the_same_key_does_not_read() {
        let mut cache = ExpertCache::new(reader(), 1);
        let key = ExpertKey {
            layer: 0,
            expert: 2,
        };
        let first = cache.acquire(key, 2 * 16, 4).unwrap();
        let second = cache.acquire(key, 2 * 16, 4).unwrap();
        assert_eq!(first, second);
        assert_eq!(cache.read_count(), 1);
        cache.release(first).unwrap();
        cache.release(second).unwrap();
        let again = cache.acquire(key, 2 * 16, 4).unwrap();
        assert_eq!(cache.read_count(), 1);
        assert_eq!(cache.bytes(again).unwrap()[0], 2);
    }

    #[test]
    fn held_slot_is_not_evicted() {
        let mut cache = ExpertCache::new(reader(), 1);
        let held = cache
            .acquire(
                ExpertKey {
                    layer: 0,
                    expert: 0,
                },
                0,
                4,
            )
            .unwrap();
        let err = cache
            .acquire(
                ExpertKey {
                    layer: 0,
                    expert: 1,
                },
                16,
                4,
            )
            .unwrap_err();
        assert!(matches!(err, CacheError::NoFreeSlot));
        assert_eq!(cache.read_count(), 1);
        cache.release(held).unwrap();
    }

    #[test]
    fn store_idle_stays_until_acquire_and_does_not_reread() {
        let mut cache = ExpertCache::new(reader(), 2);
        let key = ExpertKey {
            layer: 1,
            expert: 2,
        };
        assert!(cache.store_idle(key, vec![7, 7, 7, 7]).unwrap());
        assert!(!cache.store_idle(key, vec![1, 1, 1, 1]).unwrap());
        assert_eq!(cache.read_count(), 1);
        let slot = cache.acquire(key, 0, 4).unwrap();
        assert_eq!(cache.bytes(slot).unwrap()[0], 7);
        assert_eq!(cache.read_count(), 1);
        cache.release(slot).unwrap();
    }

    #[test]
    fn acquire_fill_skips_disk_on_second_hit() {
        let mut cache = ExpertCache::new(reader(), 2);
        let key = ExpertKey {
            layer: 0,
            expert: 0,
        };
        let slot = cache
            .acquire_fill(key, 4, |r, dst| {
                r.read_at(0, dst)?;
                Ok(())
            })
            .unwrap();
        assert_eq!(cache.bytes(slot).unwrap()[0], 0);
        cache.release(slot).unwrap();
        let slot2 = cache
            .acquire_fill(key, 4, |_r, dst| {
                dst.fill(9);
                Ok(())
            })
            .unwrap();
        assert_eq!(cache.read_count(), 1);
        assert_eq!(cache.bytes(slot2).unwrap()[0], 0);
        cache.release(slot2).unwrap();
    }

    #[test]
    fn released_expert_is_evicted_when_the_only_slot_is_reused() {
        let mut cache = ExpertCache::new(reader(), 1);
        let slot = cache
            .acquire(
                ExpertKey {
                    layer: 0,
                    expert: 0,
                },
                0,
                4,
            )
            .unwrap();
        cache.release(slot).unwrap();
        let slot = cache
            .acquire(
                ExpertKey {
                    layer: 0,
                    expert: 1,
                },
                16,
                4,
            )
            .unwrap();
        cache.release(slot).unwrap();
        let _slot = cache
            .acquire(
                ExpertKey {
                    layer: 0,
                    expert: 0,
                },
                0,
                4,
            )
            .unwrap();
        assert_eq!(cache.read_count(), 3);
    }
}
