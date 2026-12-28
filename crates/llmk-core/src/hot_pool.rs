//! Tensor `Resident` của GGUF: nạp một lần vào RAM, hoặc ánh xạ thẳng từ file khi card giữ bản
//! chính và host chỉ đọc lúc ghim và lúc lùi về CPU.

use std::collections::HashMap;
use std::ops::Range;

use crate::cache::CacheError;
use crate::gguf::{GgufIndex, TensorClass};
use crate::io::{FileReader, Piece, read_pieces};
use crate::map::FileMap;
use crate::plan::PlanError;

use crate::session::SessionError;
use llmk_consts::engine::io::PIECE_GAP;

/// Vị trí của một tensor resident trong `HotPool`. Tra tên một lần lúc nạp model, sau đó
/// đọc lại bằng `HotPool::get` mà không băm tên. Chỉ dùng với pool đã trả nó.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentId {
    start: usize,
    end: usize,
}

#[derive(Debug)]
enum Storage {
    Owned(Vec<u8>),
    Mapped(FileMap),
}

impl Default for Storage {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

/// `index` là khoảng byte trong `storage`: trong RAM thì các tensor nằm liền nhau, ánh xạ thì là
/// vị trí trong file.
#[derive(Debug, Default)]
pub struct HotPool {
    storage: Storage,
    index: HashMap<String, Range<usize>>,
}

impl HotPool {
    /// Đọc song song toàn bộ tensor resident của file `reader`; không gồm expert/gather/n-gram.
    pub fn load(reader: &FileReader, index: &GgufIndex) -> Result<Self, SessionError> {
        let mut residents: Vec<_> = index
            .tensors
            .iter()
            .filter(|t| t.class == TensorClass::Resident)
            .collect();
        residents.sort_by_key(|t| t.offset);

        let total: usize = residents
            .iter()
            .try_fold(0usize, |sum, t| {
                sum.checked_add(t.nbytes as usize)
                    .ok_or(PlanError::Overflow)
            })
            .map_err(SessionError::from)?;

        let mut storage = vec![0u8; total];
        let mut at = 0usize;
        let mut map = HashMap::with_capacity(residents.len());
        let mut pieces = Vec::with_capacity(residents.len());
        let mut rest = storage.as_mut_slice();
        for tensor in residents {
            let nbytes = tensor.nbytes as usize;
            let file_off = index
                .data_start
                .checked_add(tensor.offset)
                .ok_or(PlanError::Overflow)?;
            let (dst, tail) = rest.split_at_mut(nbytes);
            rest = tail;
            pieces.push(Piece {
                offset: file_off,
                dst,
            });
            map.insert(tensor.name.clone(), at..at + nbytes);
            at += nbytes;
        }
        let mut readers = reader
            .open_bulk(crate::io::load_reads(), total as u64)
            .map_err(|err| CacheError::Io(err.to_string()))?;
        read_pieces(&mut readers, pieces)?;
        Ok(Self {
            storage: Storage::Owned(storage),
            index: map,
        })
    }

    /// Như `load` nhưng đọc thẳng từ file đã ánh xạ, không giữ bản riêng trong RAM.
    pub(crate) fn map(file: std::fs::File, index: &GgufIndex) -> Result<Self, SessionError> {
        let map = FileMap::open(file)?;
        let mut ranges = HashMap::new();
        for tensor in &index.tensors {
            if tensor.class != TensorClass::Resident {
                continue;
            }
            let start = index
                .data_start
                .checked_add(tensor.offset)
                .and_then(|at| usize::try_from(at).ok())
                .ok_or(PlanError::Overflow)?;
            let end = usize::try_from(tensor.nbytes)
                .ok()
                .and_then(|n| start.checked_add(n))
                .filter(|&end| end <= map.bytes().len())
                .ok_or(PlanError::Overflow)?;
            ranges.insert(tensor.name.clone(), start..end);
        }
        Ok(Self {
            storage: Storage::Mapped(map),
            index: ranges,
        })
    }

    /// Trả RAM của các tensor đang ánh xạ mà `which` nhận tên; địa chỉ giữ nguyên và vẫn đọc được. Bản trong RAM thì
    /// không làm gì.
    pub(crate) fn release_pages(&self, which: impl Fn(&str) -> bool) {
        if let Storage::Mapped(map) = &self.storage {
            for (_, range) in self.index.iter().filter(|(name, _)| which(name)) {
                map.release(range.start, range.end);
            }
        }
    }

    /// Nạp trước mọi tensor đang ánh xạ, gọi ngay trước khi chép chúng lên card. Bản trong RAM thì
    /// không làm gì.
    pub fn prefetch(&self) {
        let Storage::Mapped(map) = &self.storage else {
            return;
        };
        let mut all: Vec<Range<usize>> = self.index.values().cloned().collect();
        all.sort_by_key(|range| range.start);
        let mut runs: Vec<Range<usize>> = Vec::new();
        for range in all {
            match runs.last_mut() {
                Some(last) if range.start <= last.end + PIECE_GAP as usize => {
                    last.end = last.end.max(range.end);
                }
                _ => runs.push(range),
            }
        }
        map.prefetch(runs);
    }

    fn bytes(&self) -> &[u8] {
        match &self.storage {
            Storage::Owned(bytes) => bytes,
            Storage::Mapped(map) => map.bytes(),
        }
    }

    /// Tổng byte của các tensor resident.
    pub fn len(&self) -> usize {
        self.index.values().map(Range::len).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    pub fn id(&self, name: &str) -> Option<ResidentId> {
        self.index.get(name).map(|range| ResidentId {
            start: range.start,
            end: range.end,
        })
    }

    /// Byte của tensor `id`. Panic nếu `id` không phải của pool này.
    pub fn get(&self, id: ResidentId) -> &[u8] {
        &self.bytes()[id.start..id.end]
    }

    pub fn tensor(&self, name: &str) -> Option<&[u8]> {
        self.index
            .get(name)
            .map(|range| &self.bytes()[range.start..range.end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, TensorOut, write_gguf};

    #[test]
    fn loads_only_resident_tensors() {
        let tensors = vec![
            TensorOut {
                name: "output.weight".into(),
                dims: vec![4],
                ty: GgmlType::F32,
                data: vec![1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0],
            },
            TensorOut {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![8],
                ty: GgmlType::F32,
                data: vec![9; 32],
            },
        ];
        let bytes = write_gguf(&[], &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-hotpool-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = crate::gguf::open(&path).unwrap();
        let pool = HotPool::load(&FileReader::open(&path).unwrap(), &index).unwrap();
        let mapped = HotPool::map(std::fs::File::open(&path).unwrap(), &index).unwrap();
        mapped.prefetch();
        assert_eq!(mapped.len(), pool.len());
        assert_eq!(mapped.tensor("output.weight"), pool.tensor("output.weight"));
        let at = mapped.tensor("output.weight").unwrap().as_ptr();
        mapped.release_pages(|_| true);
        let id = mapped.id("output.weight").unwrap();
        assert_eq!(mapped.get(id), pool.tensor("output.weight").unwrap());
        assert_eq!(mapped.get(id).as_ptr(), at);
        assert!(mapped.tensor("blk.0.ffn_gate_exps.weight").is_none());
        drop(mapped);
        let _ = std::fs::remove_file(&path);
        assert_eq!(pool.len(), 16);
        assert!(pool.tensor("blk.0.ffn_gate_exps.weight").is_none());
        let out = pool.tensor("output.weight").unwrap();
        assert_eq!(out[0], 1);
        assert_eq!(out[4], 2);
    }

    #[test]
    fn missing_name_returns_none() {
        let pool = HotPool::default();
        assert!(pool.tensor("nope").is_none());
    }
}
