mod order;
mod row_cache;

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::time::Instant;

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

/// Bộ đếm cache expert RAM, cộng dồn tới lần `take_stats` kế. Số lần và byte luôn đếm;
/// thời gian chỉ đo khi `LLMK_PROFILE` bật lúc tạo cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Lần giữ expert đã có trong RAM.
    pub hits: u64,
    /// Lần giữ phải đọc đĩa.
    pub misses: u64,
    /// Byte expert đọc từ file.
    pub read_bytes: u64,
    /// Thời gian chọn slot và thu hồi expert cũ (ns).
    pub evict_ns: u64,
    /// Thời gian cấp buffer cho slot (ns).
    pub alloc_ns: u64,
    /// Thời gian đọc file (ns).
    pub io_ns: u64,
}

impl CacheStats {
    /// `ram_hit=.. ram_miss=.. ram_read_mib=.. ram_evict_ms=.. ram_alloc_ms=.. ram_io_ms=..`
    pub fn note(&self) -> String {
        format!(
            "ram_hit={} ram_miss={} ram_read_mib={:.2} ram_evict_ms={:.2} ram_alloc_ms={:.2} ram_io_ms={:.2}",
            self.hits,
            self.misses,
            self.read_bytes as f64 / (1024.0 * 1024.0),
            self.evict_ns as f64 / 1e6,
            self.alloc_ns as f64 / 1e6,
            self.io_ns as f64 / 1e6
        )
    }
}

fn elapsed_ns(start: Option<Instant>) -> u64 {
    start.map_or(0, |t| {
        u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX)
    })
}

/// M6: lô đã giữ chỗ bởi `ExpertCache::reserve_batch`, chưa đọc.
pub struct BatchReserve {
    /// Slot theo thứ tự khóa.
    pub slots: Vec<usize>,
    /// Vị trí trong khóa của từng expert trượt (cùng thứ tự `bufs`).
    pub miss_at: Vec<usize>,
    /// Buffer (có thể rỗng) của từng expert trượt.
    pub bufs: Vec<(ExpertKey, Vec<u8>)>,
    hits: Vec<usize>,
    pend: Vec<(usize, u64)>,
}

struct Slot {
    key: ExpertKey,
    data: Vec<u8>,
    users: u32,
    last_used: u64,
}

/// LRU nguyên expert. Slot có `users > 0` không bị thu hồi.
///
/// `idle` giữ `(last_used, slot)` của mọi slot có dữ liệu và `users == 0`, nên chọn nạn
/// nhân là `pop_first` thay vì quét mọi slot; thứ tự thu hồi giống hệt quét tuyến tính.
/// Buffer của expert bị thu hồi được dùng lại cho expert mới (không cấp/trả 2 MB mỗi lần trượt).
pub struct ExpertCache<R> {
    reader: R,
    slots: Vec<Option<Slot>>,
    index: HashMap<ExpertKey, usize>,
    idle: BTreeSet<(u64, usize)>,
    free: Vec<usize>,
    clock: u64,
    reads: u64,
    stats: CacheStats,
    profile: bool,
}

impl<R: RandomRead> ExpertCache<R> {
    pub fn new(reader: R, capacity: usize) -> Self {
        Self {
            reader,
            slots: (0..capacity).map(|_| None).collect(),
            index: HashMap::new(),
            idle: BTreeSet::new(),
            free: (0..capacity).rev().collect(),
            clock: 0,
            reads: 0,
            stats: CacheStats::default(),
            profile: std::env::var_os("LLMK_PROFILE").is_some(),
        }
    }

    /// Lấy bộ đếm từ lần gọi trước rồi đặt lại.
    pub fn take_stats(&mut self) -> CacheStats {
        std::mem::take(&mut self.stats)
    }

    pub fn reader(&self) -> &R {
        &self.reader
    }

    pub fn read_count(&self) -> u64 {
        self.reads
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Expert `key` đang nằm trong cache (không đọc, không đổi LRU).
    pub fn contains(&self, key: ExpertKey) -> bool {
        self.index.contains_key(&key)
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
            let (users, old_used) = {
                let held = self.slots[slot].as_ref().expect("index trỏ tới slot sống");
                (held.users, held.last_used)
            };
            let new_users = users.checked_add(1).ok_or(CacheError::Overflow)?;
            if users == 0 {
                self.idle.remove(&(old_used, slot));
            }
            let last_used = self.tick();
            let held = self.slots[slot].as_mut().expect("index trỏ tới slot sống");
            held.users = new_users;
            held.last_used = last_used;
            self.stats.hits += 1;
            return Ok(slot);
        }
        let t = self.profile.then(Instant::now);
        let (slot, recycled) = self.take_slot()?;
        self.stats.evict_ns += elapsed_ns(t);
        let t = self.profile.then(Instant::now);
        let mut data = recycled.unwrap_or_default();
        // `fill` ghi đủ `len` byte, nên buffer dùng lại không cần xoá về 0 khi đã đúng cỡ.
        if data.len() != len {
            data.clear();
            data.resize(len, 0);
        }
        self.stats.alloc_ns += elapsed_ns(t);
        self.reads += 1;
        self.stats.misses += 1;
        self.stats.read_bytes += len as u64;
        let t = self.profile.then(Instant::now);
        let filled = fill(&mut self.reader, &mut data);
        self.stats.io_ns += elapsed_ns(t);
        if let Err(err) = filled {
            self.free.push(slot);
            return Err(err);
        }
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

    /// M5: giữ cả lô khóa (không trùng nhau) đến khi `release`, trả slot đúng thứ tự `keys`.
    /// Slot và thứ tự LRU giống hệt gọi `acquire_fill` lần lượt; khác ở chỗ mọi expert trượt
    /// được đưa cho `fill` một lần (buffer có thể rỗng hoặc sai cỡ: `fill` tự cấp đủ `len`),
    /// để đọc song song. Lỗi: trả slot đã lấy, không giữ gì.
    pub fn acquire_batch(
        &mut self,
        keys: &[ExpertKey],
        len: usize,
        fill: impl FnOnce(&mut R, &mut [(ExpertKey, Vec<u8>)]) -> Result<(), CacheError>,
    ) -> Result<Vec<usize>, CacheError> {
        let mut batch = self.reserve_batch(keys, len)?;
        let mut bufs = std::mem::take(&mut batch.bufs);
        if !bufs.is_empty() {
            let t = self.profile.then(Instant::now);
            let filled = fill(&mut self.reader, &mut bufs);
            self.stats.io_ns += elapsed_ns(t);
            if let Err(err) = filled {
                self.abort_batch(batch);
                return Err(err);
            }
        }
        self.commit_batch(batch, bufs, len)
    }

    /// M6: phần đầu của `acquire_batch`: giữ slot (trúng) hoặc lấy slot trống (trượt) cho
    /// cả lô, đúng thứ tự LRU, nhưng chưa đọc. Buffer trượt nằm trong `bufs` (thứ tự trượt,
    /// `miss_at` là vị trí trong `keys`). Phải gọi `commit_batch` hoặc `abort_batch`.
    pub fn reserve_batch(
        &mut self,
        keys: &[ExpertKey],
        len: usize,
    ) -> Result<BatchReserve, CacheError> {
        let mut batch = BatchReserve {
            slots: Vec::with_capacity(keys.len()),
            miss_at: Vec::new(),
            bufs: Vec::new(),
            hits: Vec::new(),
            pend: Vec::new(),
        };
        for (pos, &key) in keys.iter().enumerate() {
            if self.index.contains_key(&key) {
                match self.acquire_fill(key, len, |_, _| Err(CacheError::BadSlot)) {
                    Ok(slot) => {
                        batch.hits.push(slot);
                        batch.slots.push(slot);
                    }
                    Err(err) => {
                        self.abort_batch(batch);
                        return Err(err);
                    }
                }
                continue;
            }
            let t = self.profile.then(Instant::now);
            let (slot, recycled) = match self.take_slot() {
                Ok(taken) => taken,
                Err(err) => {
                    self.abort_batch(batch);
                    return Err(err);
                }
            };
            self.stats.evict_ns += elapsed_ns(t);
            self.reads += 1;
            self.stats.misses += 1;
            self.stats.read_bytes += len as u64;
            let last_used = self.tick();
            batch.slots.push(slot);
            batch.pend.push((slot, last_used));
            batch.miss_at.push(pos);
            batch.bufs.push((key, recycled.unwrap_or_default()));
        }
        Ok(batch)
    }

    /// M6: đưa buffer đã đọc (đúng thứ tự `bufs` của `reserve_batch`) vào slot; trả slot theo
    /// thứ tự khóa. Thiếu hay sai cỡ: huỷ cả lô.
    pub fn commit_batch(
        &mut self,
        batch: BatchReserve,
        bufs: Vec<(ExpertKey, Vec<u8>)>,
        len: usize,
    ) -> Result<Vec<usize>, CacheError> {
        if bufs.len() != batch.pend.len() || bufs.iter().any(|(_, data)| data.len() != len) {
            self.abort_batch(batch);
            return Err(CacheError::Io("buffer expert thiếu byte".into()));
        }
        for (&(slot, last_used), (key, data)) in batch.pend.iter().zip(bufs) {
            self.slots[slot] = Some(Slot {
                key,
                data,
                users: 1,
                last_used,
            });
            self.index.insert(key, slot);
        }
        Ok(batch.slots)
    }

    /// M6: huỷ lô đã giữ: trả slot trượt, nhả slot trúng.
    pub fn abort_batch(&mut self, batch: BatchReserve) {
        for (slot, _) in batch.pend {
            self.free.push(slot);
        }
        for slot in batch.hits {
            let _ = self.release(slot);
        }
    }

    /// M6: cộng thời gian đọc đo bên ngoài (đọc song song chồng với tính toán).
    pub fn add_io_ns(&mut self, ns: u64) {
        if self.profile {
            self.stats.io_ns += ns;
        }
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
        let (slot, _) = self.take_slot()?;
        let last_used = self.tick();
        self.reads += 1;
        self.slots[slot] = Some(Slot {
            key,
            data,
            users: 0,
            last_used,
        });
        self.index.insert(key, slot);
        self.idle.insert((last_used, slot));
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
        if users == 1 {
            self.idle.insert((last_used, slot));
        }
        Ok(())
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Slot trống, hoặc thu hồi slot rảnh dùng lâu nhất; trả kèm buffer của expert bị thu hồi.
    fn take_slot(&mut self) -> Result<(usize, Option<Vec<u8>>), CacheError> {
        while let Some(slot) = self.free.pop() {
            if self.slots[slot].is_none() {
                return Ok((slot, None));
            }
        }
        let (_, victim) = self.idle.pop_first().ok_or(CacheError::NoFreeSlot)?;
        let old = self.slots[victim].take().expect("victim đang có dữ liệu");
        self.index.remove(&old.key);
        Ok((victim, Some(old.data)))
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

    #[test]
    fn acquire_batch_matches_sequential_acquire() {
        let mut seq = ExpertCache::new(reader(), 3);
        let mut bat = ExpertCache::new(reader(), 3);
        let key = |expert| ExpertKey { layer: 0, expert };
        let rounds: [&[u32]; 3] = [&[1, 2], &[2, 5, 6], &[7, 1]];
        for keys in rounds {
            let keys: Vec<ExpertKey> = keys.iter().map(|&e| key(e)).collect();
            let a: Vec<usize> = keys
                .iter()
                .map(|k| seq.acquire(*k, k.expert as u64 * 16, 16).unwrap())
                .collect();
            let b = bat
                .acquire_batch(&keys, 16, |r, bufs| {
                    for (k, buf) in bufs.iter_mut() {
                        buf.resize(16, 0);
                        r.read_at(k.expert as u64 * 16, buf)?;
                    }
                    Ok(())
                })
                .unwrap();
            assert_eq!(a, b);
            for (&sa, &sb) in a.iter().zip(&b) {
                assert_eq!(seq.bytes(sa).unwrap(), bat.bytes(sb).unwrap());
            }
            for (&sa, &sb) in a.iter().zip(&b) {
                seq.release(sa).unwrap();
                bat.release(sb).unwrap();
            }
            assert_eq!(seq.take_stats().misses, bat.take_stats().misses);
            assert_eq!(seq.idle, bat.idle);
        }
        // Không đủ slot: lỗi và không giữ gì.
        let keys: Vec<ExpertKey> = (0..4).map(key).collect();
        assert!(bat.acquire_batch(&keys, 16, |_, _| Ok(())).is_err());
        assert_eq!(bat.idle.len() + bat.free.len(), 3);
    }

    #[test]
    fn reserve_abort_then_commit_out_of_order_reads() {
        let mut cache = ExpertCache::new(reader(), 2);
        let key = |expert| ExpertKey { layer: 0, expert };
        let batch = cache.reserve_batch(&[key(3), key(4)], 16).unwrap();
        assert_eq!(batch.miss_at, vec![0, 1]);
        cache.abort_batch(batch);
        assert_eq!(cache.free.len(), 2);
        let mut batch = cache.reserve_batch(&[key(3), key(4)], 16).unwrap();
        let mut bufs = std::mem::take(&mut batch.bufs);
        // Đọc ngược thứ tự, như luồng đọc song song.
        for (k, buf) in bufs.iter_mut().rev() {
            buf.resize(16, 0);
            cache.reader.read_at(k.expert as u64 * 16, buf).unwrap();
        }
        let slots = cache.commit_batch(batch, bufs, 16).unwrap();
        assert_eq!(cache.bytes(slots[0]).unwrap()[0], 3);
        assert_eq!(cache.bytes(slots[1]).unwrap()[0], 4);
        for slot in slots {
            cache.release(slot).unwrap();
        }
        assert_eq!(cache.idle.len(), 2);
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
