use std::collections::{BTreeMap, HashMap};

use super::{CacheError, RandomRead};
use llmk_consts::engine::cache::ROW_OVERHEAD_BYTES;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowKey {
    pub table_base: u64,
    pub row: u32,
}

struct Entry {
    data: Vec<u8>,
    last_used: u64,
}

/// RAM thật của một hàng: byte dữ liệu cộng khối heap riêng và hai mục trong `map`, `order`.
fn row_cost(data: &[u8]) -> u64 {
    data.len() as u64 + ROW_OVERHEAD_BYTES
}

/// LRU theo byte cho hàng bảng gather/n-gram. Ngân sách từ `Decision::ngram_cache_bytes`.
pub struct RowCache {
    budget_bytes: u64,
    used_bytes: u64,
    clock: u64,
    map: HashMap<RowKey, Entry>,
    /// `last_used` → khoá, để tìm hàng cũ nhất trong O(log n) thay vì quét cả `map`.
    order: BTreeMap<u64, RowKey>,
}

impl RowCache {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            clock: 0,
            map: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    fn evict_until(&mut self, need: u64) {
        while self.used_bytes.saturating_add(need) > self.budget_bytes {
            let Some((_, key)) = self.order.pop_first() else {
                break;
            };
            if let Some(entry) = self.map.remove(&key) {
                self.used_bytes = self.used_bytes.saturating_sub(row_cost(&entry.data));
            }
        }
    }

    /// Hàng đang nằm trong cache (không đổi LRU).
    pub(crate) fn contains(&self, key: RowKey) -> bool {
        self.map.contains_key(&key)
    }

    pub fn copy_row(&mut self, key: RowKey, dst: &mut [u8]) -> bool {
        let tick = self.tick();
        let Some(entry) = self.map.get_mut(&key) else {
            return false;
        };
        if entry.data.len() != dst.len() {
            return false;
        }
        self.order.remove(&entry.last_used);
        self.order.insert(tick, key);
        entry.last_used = tick;
        dst.copy_from_slice(&entry.data);
        true
    }

    pub fn insert_row(&mut self, key: RowKey, data: Vec<u8>) -> Result<(), CacheError> {
        let need = row_cost(&data);
        if need > self.budget_bytes && !self.map.contains_key(&key) {
            return Ok(());
        }
        if let Some(old) = self.map.remove(&key) {
            self.order.remove(&old.last_used);
            self.used_bytes = self.used_bytes.saturating_sub(row_cost(&old.data));
        }
        self.evict_until(need);
        if need > self.budget_bytes {
            return Ok(());
        }
        self.used_bytes = self
            .used_bytes
            .checked_add(need)
            .ok_or(CacheError::Overflow)?;
        let last_used = self.tick();
        self.order.insert(last_used, key);
        self.map.insert(key, Entry { data, last_used });
        Ok(())
    }
}

/// Giống `gather_rows`, nhưng tái sử dụng `RowCache` cho từng hàng phân biệt.
pub fn gather_rows_cached<R: RandomRead>(
    cache: &mut RowCache,
    reader: &mut R,
    table_base: u64,
    row_bytes: u64,
    indices: &[u32],
    dst: &mut [u8],
) -> Result<u64, CacheError> {
    gather_rows_cached_by(
        cache,
        table_base,
        row_bytes,
        indices,
        dst,
        |positions, buf| {
            let row = buf.len() / positions.len().max(1);
            for (&pos, out) in positions.iter().zip(buf.chunks_mut(row)) {
                reader.read_at(pos, out)?;
            }
            Ok(())
        },
    )
}

/// Như `gather_rows_cached`, nhưng mọi hàng thiếu của cả lời gọi được đọc một lần qua `read`:
/// mỗi hàng phân biệt chỉ đọc một lần, offset tăng dần, `buf` có `positions.len()` hàng liền
/// nhau theo đúng thứ tự `positions`. `read` có thể chia việc cho nhiều luồng.
///
/// Byte trả về giống hệt đọc tuần tự từng hàng. Hàng có sẵn trong cache được đánh dấu dùng
/// trước, hàng thiếu chèn sau (theo thứ tự xuất hiện đầu), nên khi cache đầy hàng bị đuổi có
/// thể khác đọc từng hàng; nội dung đọc ra không đổi.
pub(crate) fn gather_rows_cached_by<F>(
    cache: &mut RowCache,
    table_base: u64,
    row_bytes: u64,
    indices: &[u32],
    dst: &mut [u8],
    read: F,
) -> Result<u64, CacheError>
where
    F: FnOnce(&[u64], &mut [u8]) -> Result<(), CacheError>,
{
    let want = RowWant::look(cache, table_base, row_bytes, indices, dst)?;
    let mut buf = vec![0u8; want.positions.len() * want.row];
    if !want.positions.is_empty() {
        read(&want.positions, &mut buf)?;
    }
    want.place(&buf, dst);
    want.commit(&buf, cache)
}

/// Hàng của một lời gom sau khi tra cache: hàng còn thiếu và chỗ của chúng trong `dst`.
pub(crate) struct RowWant {
    table_base: u64,
    row: usize,
    /// `(hàng, chỗ xuất hiện đầu trong dst)`, tăng dần theo hàng.
    misses: Vec<(u32, usize)>,
    /// `(chỗ, chỗ xuất hiện đầu)` của các lần lặp.
    repeats: Vec<(usize, usize)>,
    /// Offset trong file của `misses`, tăng dần.
    pub positions: Vec<u64>,
}

impl RowWant {
    /// Chép hàng có sẵn vào `dst` và liệt kê hàng thiếu.
    pub fn look(
        cache: &mut RowCache,
        table_base: u64,
        row_bytes: u64,
        indices: &[u32],
        dst: &mut [u8],
    ) -> Result<Self, CacheError> {
        let row = usize::try_from(row_bytes).map_err(|_| CacheError::Overflow)?;
        let need = indices.len().checked_mul(row).ok_or(CacheError::Overflow)?;
        if dst.len() != need {
            return Err(CacheError::Io(
                llmk_env::tr!("độ dài gather không khớp", "gather length mismatch").into(),
            ));
        }
        let mut want = Self {
            table_base,
            row,
            misses: Vec::new(),
            repeats: Vec::new(),
            positions: Vec::new(),
        };
        if row == 0 {
            return Ok(want);
        }
        // Lần xuất hiện đầu của mỗi hàng trong `dst`; các lần sau chép lại từ đó ở cuối.
        let mut first: HashMap<u32, usize> = HashMap::new();
        for (i, index) in indices.iter().copied().enumerate() {
            let at = i * row;
            if let Some(&src) = first.get(&index) {
                want.repeats.push((at, src));
                continue;
            }
            first.insert(index, at);
            let key = RowKey {
                table_base,
                row: index,
            };
            if !cache.copy_row(key, &mut dst[at..at + row]) {
                want.misses.push((index, at));
            }
        }
        want.misses.sort_unstable_by_key(|&(index, _)| index);
        want.positions = want
            .misses
            .iter()
            .map(|&(index, _)| {
                u64::from(index)
                    .checked_mul(row_bytes)
                    .and_then(|off| table_base.checked_add(off))
                    .ok_or(CacheError::Overflow)
            })
            .collect::<Result<Vec<u64>, _>>()?;
        Ok(want)
    }

    /// Xếp các hàng vừa đọc (`buf`, theo thứ tự `positions`) và các lần lặp vào `dst`.
    pub fn place(&self, buf: &[u8], dst: &mut [u8]) {
        for (data, &(_, at)) in buf.chunks(self.row.max(1)).zip(&self.misses) {
            dst[at..at + self.row].copy_from_slice(data);
        }
        for &(at, src) in &self.repeats {
            dst.copy_within(src..src + self.row, at);
        }
    }

    /// Đưa các hàng vừa đọc vào cache; trả số byte đã đọc.
    pub fn commit(self, buf: &[u8], cache: &mut RowCache) -> Result<u64, CacheError> {
        let row = self.row;
        // Chèn cache theo thứ tự xuất hiện đầu trong lời gọi, như đọc từng hàng, để hàng của
        // token cuối lô là mới nhất trong LRU.
        let mut order: Vec<usize> = (0..self.misses.len()).collect();
        order.sort_unstable_by_key(|&k| self.misses[k].1);
        for k in order {
            let key = RowKey {
                table_base: self.table_base,
                row: self.misses[k].0,
            };
            cache.insert_row(key, buf[k * row..(k + 1) * row].to_vec())?;
        }
        (self.misses.len() as u64)
            .checked_mul(row as u64)
            .ok_or(CacheError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mem {
        data: Vec<u8>,
        moved: u64,
    }

    impl RandomRead for Mem {
        fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), CacheError> {
            let start = usize::try_from(offset).map_err(|_| CacheError::Overflow)?;
            dst.copy_from_slice(&self.data[start..start + dst.len()]);
            self.moved += dst.len() as u64;
            Ok(())
        }
    }

    #[test]
    fn second_gather_reuses_cached_row_without_disk() {
        let data: Vec<u8> = (0..4u8).flat_map(|row| [row; 4]).collect();
        let mut mem = Mem { data, moved: 0 };
        let mut cache = RowCache::new(1 << 10);
        let mut buf = [0u8; 4];
        let m1 = gather_rows_cached(&mut cache, &mut mem, 0, 4, &[1], &mut buf).unwrap();
        assert_eq!(m1, 4);
        assert_eq!(buf, [1, 1, 1, 1]);
        let m2 = gather_rows_cached(&mut cache, &mut mem, 0, 4, &[1], &mut buf).unwrap();
        assert_eq!(m2, 0);
        assert_eq!(mem.moved, 4);
    }

    /// Đọc theo lô (khử trùng, một lần `read` cho cả lời gọi, có thể chia luồng) phải cho
    /// đúng byte như đọc từng hàng, kể cả hàng lặp, hàng đã trong cache và cache bị đuổi.
    #[test]
    fn batched_gather_matches_rowwise_reads() {
        const ROW: usize = 5;
        let data: Vec<u8> = (0..64u32)
            .flat_map(|row| (0..ROW as u8).map(move |b| (row as u8).wrapping_mul(7) ^ b))
            .collect();
        let want = |rows: &[u32]| -> Vec<u8> {
            rows.iter()
                .flat_map(|&r| data[r as usize * ROW..(r as usize + 1) * ROW].to_vec())
                .collect()
        };
        for budget in [0u64, 3 * (ROW as u64 + ROW_OVERHEAD_BYTES), 1 << 20] {
            let mut cache = RowCache::new(budget);
            let calls: [&[u32]; 4] = [&[9, 3, 9, 40, 3, 0], &[3, 63, 9, 63], &[], &[1, 2, 1, 2, 9]];
            for rows in calls {
                let mut dst = vec![0u8; rows.len() * ROW];
                let mut seen = Vec::new();
                let moved =
                    gather_rows_cached_by(&mut cache, 0, ROW as u64, rows, &mut dst, |pos, buf| {
                        assert!(
                            pos.windows(2).all(|w| w[0] < w[1]),
                            "offset tăng dần, không lặp"
                        );
                        seen.extend_from_slice(pos);
                        // Đọc ngược thứ tự, như nhiều luồng xong không theo thứ tự.
                        for (i, &p) in pos.iter().enumerate().rev() {
                            let p = p as usize;
                            buf[i * ROW..(i + 1) * ROW].copy_from_slice(&data[p..p + ROW]);
                        }
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(dst, want(rows), "budget {budget}, hàng {rows:?}");
                assert_eq!(moved, (seen.len() * ROW) as u64);
            }
        }
    }

    #[test]
    fn lru_evicts_least_recently_used_row() {
        let mut cache = RowCache::new(2 * (4 + ROW_OVERHEAD_BYTES));
        let key = |row| RowKey { table_base: 0, row };
        cache.insert_row(key(0), vec![0; 4]).unwrap();
        cache.insert_row(key(1), vec![1; 4]).unwrap();
        let mut buf = [0u8; 4];
        assert!(cache.copy_row(key(0), &mut buf));
        cache.insert_row(key(2), vec![2; 4]).unwrap();
        assert!(cache.copy_row(key(0), &mut buf), "hàng vừa dùng phải còn");
        assert!(!cache.copy_row(key(1), &mut buf), "hàng cũ nhất bị đuổi");
        assert!(cache.copy_row(key(2), &mut buf));
        assert_eq!(cache.used_bytes(), cache.budget_bytes());
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn eviction_frees_space_for_new_rows() {
        let data: Vec<u8> = (0..8u8).flat_map(|row| [row; 4]).collect();
        let mut mem = Mem { data, moved: 0 };
        let mut cache = RowCache::new(4 + ROW_OVERHEAD_BYTES);
        let mut a = [0u8; 4];
        let mut b = [0u8; 4];
        gather_rows_cached(&mut cache, &mut mem, 0, 4, &[0], &mut a).unwrap();
        gather_rows_cached(&mut cache, &mut mem, 0, 4, &[1], &mut b).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(mem.moved, 8);
        assert_eq!(b, [1, 1, 1, 1]);
    }
}
