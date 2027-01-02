mod duplicates;
mod lazy;
mod order;
mod row_cache;

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

pub(crate) use lazy::{Hush, LayerSource, LazyExperts, LoadJob};
pub use order::sum_in_id_order;
pub use row_cache::{RowCache, RowKey, gather_rows_cached};
pub(crate) use row_cache::{RowWant, gather_rows_cached_by};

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
            Self::Io(msg) => llmk_env::put!(f, "đọc expert: {msg}", "reading expert: {msg}"),
            Self::NoFreeSlot => {
                llmk_env::put!(f, "hết slot cache đang rảnh", "no free cache slot left")
            }
            Self::BadSlot => {
                llmk_env::put!(f, "slot không còn người giữ", "slot is no longer held")
            }
            Self::Overflow => llmk_env::put!(
                f,
                "quá nhiều người giữ cùng một expert",
                "too many holders of the same expert"
            ),
        }
    }
}

impl std::error::Error for CacheError {}

pub trait RandomRead {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), CacheError>;

    /// Đọc ít nhất `need` byte vào đầu `dst`. Chỗ trong file, `dst` và độ dài của nó đều căn `DIRECT_ALIGN`.
    fn read_aligned(&mut self, offset: u64, dst: &mut [u8], need: usize) -> Result<(), CacheError> {
        self.read_at(offset, &mut dst[..need])
    }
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

/// Byte của một expert: buffer riêng (LRU dùng lại), hoặc chỗ cố định của nó ở chế độ preload, có thể
/// còn đang nạp. Expert liền nhau trong một lớp preload thì card chép được nhiều expert bằng một lệnh.
#[derive(Debug)]
pub(crate) enum Blob {
    Own(Vec<u8>),
    Lazy {
        all: Arc<LazyExperts>,
        expert: usize,
    },
}

impl Blob {
    /// Byte của expert, đợi nếu còn đang nạp.
    pub(crate) fn bytes(&self) -> Result<&[u8], CacheError> {
        match self {
            Self::Own(data) => Ok(data),
            Self::Lazy { all, expert } => all.get(*expert),
        }
    }

    /// Buffer dùng lại được cho expert khác; chỗ cố định thì không.
    fn recycle(self) -> Option<Vec<u8>> {
        match self {
            Self::Own(data) => Some(data),
            Self::Lazy { .. } => None,
        }
    }
}

struct Slot {
    key: ExpertKey,
    data: Blob,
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
    /// Expert preload đang nạp dần (`fill_lazy`).
    lazy: Option<Arc<LazyExperts>>,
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
            profile: llmk_env::PROFILE.on(),
            lazy: None,
        }
    }

    /// Expert `keys` đang rảnh thành nạn nhân trước tiên của LRU.
    pub fn cool(&mut self, keys: &[ExpertKey]) {
        for key in keys {
            let Some(&at) = self.index.get(key) else {
                continue;
            };
            let slot = self.slots[at].as_mut().expect("index trỏ tới slot sống");
            if slot.users == 0 {
                self.idle.remove(&(slot.last_used, at));
                slot.last_used = 0;
                self.idle.insert((0, at));
            }
        }
    }

    /// Chỉ dùng cho LRU sau khi đã thả mọi lượt mượn và chép GPU.
    pub(crate) fn clear_idle(&mut self) -> Result<(), CacheError> {
        if self.idle.len() + self.free.len() != self.capacity() {
            return Err(CacheError::NoFreeSlot);
        }
        self.slots.fill_with(|| None);
        self.index.clear();
        self.idle.clear();
        self.free = (0..self.capacity()).rev().collect();
        self.clock = 0;
        Ok(())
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

    /// Số ô có thể mượn ngay: ô trống cộng ô đang nằm trong LRU, không tính ô đang bị giữ.
    pub fn available(&self) -> usize {
        self.idle.len() + self.free.len()
    }

    /// Byte của mọi expert đang nằm trong cache, theo khóa tăng dần. Expert preload chỉ tính khi cả
    /// lớp của nó đã vào RAM.
    pub(crate) fn resident(&self) -> Vec<&[u8]> {
        let mut all: Vec<(ExpertKey, &[u8])> = self
            .slots
            .iter()
            .flatten()
            .filter(|slot| match &slot.data {
                Blob::Own(_) => true,
                Blob::Lazy { all, expert } => all.layer_full(*expert),
            })
            .filter_map(|slot| Some((slot.key, slot.data.bytes().ok()?)))
            .collect();
        all.sort_by_key(|(key, _)| *key);
        all.into_iter().map(|(_, data)| data).collect()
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
            data: Blob::Own(data),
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
            let taken = duplicates::check(&batch, key).and_then(|()| self.take_slot());
            let (slot, recycled) = match taken {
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
            return Err(CacheError::Io(
                llmk_env::tr!(
                    "buffer expert thiếu byte",
                    "expert buffer is short of bytes"
                )
                .into(),
            ));
        }
        for (&(slot, last_used), (key, data)) in batch.pend.iter().zip(bufs) {
            self.slots[slot] = Some(Slot {
                key,
                data: Blob::Own(data),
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

    /// Byte của expert `key` nếu đang có trong cache, không giữ và không đổi LRU. Ở chế độ preload
    /// không slot nào bị thu hồi nên byte sống cùng cache.
    pub fn peek(&self, key: ExpertKey) -> Option<&[u8]> {
        self.bytes(*self.index.get(&key)?).ok()
    }

    pub fn bytes(&self, slot: usize) -> Result<&[u8], CacheError> {
        self.slots
            .get(slot)
            .and_then(|s| s.as_ref())
            .ok_or(CacheError::BadSlot)?
            .data
            .bytes()
    }

    /// Báo trước các expert sắp dùng, để expert preload chưa nạp được đọc song song.
    pub fn want(&self, keys: &[ExpertKey]) {
        let Some(all) = self.lazy.as_ref().filter(|all| all.left() > 0) else {
            return;
        };
        all.want(
            keys.iter()
                .filter_map(|key| match self.blob(*self.index.get(key)?)? {
                    Blob::Lazy { expert, .. } => Some(*expert),
                    Blob::Own(_) => None,
                }),
        );
    }

    /// Đưa expert đã đọc xong vào slot, không giữ. Khóa đã có thì bỏ qua.
    pub(crate) fn store_idle(&mut self, key: ExpertKey, data: Blob) -> Result<bool, CacheError> {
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
        Ok((victim, old.data.recycle()))
    }
}

/// Chọn expert để trả RAM (`ExpertLoad::pick`).
pub struct GivePlan<'a> {
    /// Expert card đang giữ bản khác: trả trước, theo thứ tự này, tối đa `most` expert.
    pub first: &'a [ExpertKey],
    pub most: usize,
    /// Chọn tới khi đủ chừng này byte.
    pub bytes: u64,
    /// Vùng RAM (địa chỉ, số byte) không ghim với CUDA. Expert đang ghim thì không trả được.
    pub loose: &'a dyn Fn(usize, usize) -> bool,
}

/// Các expert sẽ trả RAM.
#[derive(Debug, Default)]
pub struct Given {
    pub(crate) experts: Vec<usize>,
    /// Phần lấy từ `GivePlan::first`: sau khi trả, bản trên card là bản duy nhất.
    pub twins: Vec<ExpertKey>,
    pub bytes: u64,
}

impl Given {
    /// Có expert không lấy từ `GivePlan::first`: ai cần nó thì phải đọc đĩa.
    pub fn cold(&self) -> bool {
        self.twins.len() < self.experts.len()
    }
}

/// Expert preload đang nạp dần (`LazyExperts`).
pub(crate) trait LazySlots {
    /// Đưa mọi expert của `all` vào cache, dù byte của chúng còn đang nạp.
    fn fill_lazy(&mut self, all: &Arc<LazyExperts>) -> Result<(), CacheError>;

    /// Giữ ổ đĩa rảnh cho lần đọc khác trong lúc expert còn đang nạp.
    fn hush(&self) -> Option<Hush>;

    /// Như `ExpertCache::bytes` nhưng chưa đợi expert đang nạp.
    fn blob(&self, slot: usize) -> Option<&Blob>;

    /// Đang nhường RAM.
    fn giving(&self) -> bool;

    /// Chỗ của expert preload `key`: (khối RAM, số thứ tự, đang có ai giữ không).
    fn place(&self, key: ExpertKey) -> Option<(&Arc<LazyExperts>, usize, bool)>;

    /// Các expert preload đang nằm trong RAM mà không ai giữ, chọn theo `plan`.
    fn to_give(&self, plan: &GivePlan<'_>) -> Given;
}

impl<R: RandomRead> LazySlots for ExpertCache<R> {
    fn fill_lazy(&mut self, all: &Arc<LazyExperts>) -> Result<(), CacheError> {
        for (expert, key) in all.keys() {
            let all = all.clone();
            self.store_idle(key, Blob::Lazy { all, expert })?;
        }
        self.lazy = Some(all.clone());
        Ok(())
    }

    fn hush(&self) -> Option<Hush> {
        self.lazy
            .as_ref()
            .filter(|all| all.left() > 0)
            .map(LazyExperts::hush)
    }

    fn blob(&self, slot: usize) -> Option<&Blob> {
        self.slots.get(slot)?.as_ref().map(|s| &s.data)
    }

    fn giving(&self) -> bool {
        self.lazy.as_ref().is_some_and(|all| all.holding())
    }

    fn place(&self, key: ExpertKey) -> Option<(&Arc<LazyExperts>, usize, bool)> {
        let held = self.slots[*self.index.get(&key)?].as_ref()?;
        match &held.data {
            Blob::Lazy { all, expert } => Some((all, *expert, held.users > 0)),
            Blob::Own(_) => None,
        }
    }

    fn to_give(&self, plan: &GivePlan<'_>) -> Given {
        let first = plan.first.iter().filter_map(|key| self.index.get(key));
        let first = first.map(|&slot| (slot, true));
        let slots = first.chain(self.idle.iter().map(|&(_, slot)| (slot, false)));
        let twin: std::collections::HashSet<_> = plan.first.iter().collect();
        let mut out = Given::default();
        for (slot, copied) in slots {
            if out.bytes >= plan.bytes {
                break;
            }
            let Some(held) = self.slots[slot].as_ref().filter(|held| held.users == 0) else {
                continue;
            };
            // Expert card đang giữ chỉ được chọn ở lượt đầu, trong hạn mức `most`.
            if copied != twin.contains(&held.key)
                || (copied && duplicates::skip(plan, &out, twin.len(), held.key))
            {
                continue;
            }
            let Blob::Lazy { all, expert } = &held.data else {
                continue;
            };
            let (at, len) = lazy::span(all, *expert);
            if all.held(*expert) > 0 && (plan.loose)(at, len) {
                out.bytes += len as u64;
                out.experts.push(*expert);
                if copied {
                    out.twins.push(held.key);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests;
