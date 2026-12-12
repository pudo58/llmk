use std::collections::HashMap;

use super::{CacheError, RandomRead};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowKey {
    pub table_base: u64,
    pub row: u32,
}

struct Entry {
    data: Vec<u8>,
    last_used: u64,
}

/// LRU theo byte cho hàng bảng gather/n-gram. Ngân sách từ `Decision::ngram_cache_bytes`.
pub struct RowCache {
    budget_bytes: u64,
    used_bytes: u64,
    clock: u64,
    map: HashMap<RowKey, Entry>,
}

impl RowCache {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            clock: 0,
            map: HashMap::new(),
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
            let victim = self
                .map
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(key, entry)| (*key, entry.data.len() as u64));
            let Some((key, size)) = victim else {
                break;
            };
            self.map.remove(&key);
            self.used_bytes = self.used_bytes.saturating_sub(size);
        }
    }

    pub fn copy_row(&mut self, key: RowKey, dst: &mut [u8]) -> bool {
        let tick = self.tick();
        let Some(entry) = self.map.get_mut(&key) else {
            return false;
        };
        if entry.data.len() != dst.len() {
            return false;
        }
        entry.last_used = tick;
        dst.copy_from_slice(&entry.data);
        true
    }

    pub fn insert_row(&mut self, key: RowKey, data: Vec<u8>) -> Result<(), CacheError> {
        let need = data.len() as u64;
        if need > self.budget_bytes && !self.map.contains_key(&key) {
            return Ok(());
        }
        if let Some(old) = self.map.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.data.len() as u64);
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
    let row = usize::try_from(row_bytes).map_err(|_| CacheError::Overflow)?;
    let need = indices.len().checked_mul(row).ok_or(CacheError::Overflow)?;
    if dst.len() != need {
        return Err(CacheError::Io("độ dài gather không khớp".into()));
    }
    if row == 0 || indices.is_empty() {
        return Ok(0);
    }
    let mut first = HashMap::new();
    let mut moved = 0u64;
    for (i, index) in indices.iter().copied().enumerate() {
        let at = i * row;
        if let Some(src) = first.get(&index).copied() {
            dst.copy_within(src..src + row, at);
            continue;
        }
        let key = RowKey {
            table_base,
            row: index,
        };
        if cache.copy_row(key, &mut dst[at..at + row]) {
            first.insert(index, at);
            continue;
        }
        let pos = table_base
            .checked_add(
                u64::from(index)
                    .checked_mul(row_bytes)
                    .ok_or(CacheError::Overflow)?,
            )
            .ok_or(CacheError::Overflow)?;
        reader.read_at(pos, &mut dst[at..at + row])?;
        moved = moved.checked_add(row_bytes).ok_or(CacheError::Overflow)?;
        let mut owned = vec![0u8; row];
        owned.copy_from_slice(&dst[at..at + row]);
        cache.insert_row(key, owned)?;
        first.insert(index, at);
    }
    Ok(moved)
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
        let mut cache = RowCache::new(64);
        let mut buf = [0u8; 4];
        let m1 = gather_rows_cached(&mut cache, &mut mem, 0, 4, &[1], &mut buf).unwrap();
        assert_eq!(m1, 4);
        assert_eq!(buf, [1, 1, 1, 1]);
        let m2 = gather_rows_cached(&mut cache, &mut mem, 0, 4, &[1], &mut buf).unwrap();
        assert_eq!(m2, 0);
        assert_eq!(mem.moved, 4);
    }

    #[test]
    fn eviction_frees_space_for_new_rows() {
        let data: Vec<u8> = (0..8u8).flat_map(|row| [row; 4]).collect();
        let mut mem = Mem { data, moved: 0 };
        let mut cache = RowCache::new(4);
        let mut a = [0u8; 4];
        let mut b = [0u8; 4];
        gather_rows_cached(&mut cache, &mut mem, 0, 4, &[0], &mut a).unwrap();
        gather_rows_cached(&mut cache, &mut mem, 0, 4, &[1], &mut b).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(mem.moved, 8);
        assert_eq!(b, [1, 1, 1, 1]);
    }
}
