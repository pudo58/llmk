use std::path::PathBuf;

use super::class::TensorClass;
use super::dtype::GgmlType;

#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    /// Mảng số. `bytes` rỗng khi payload lớn hơn giới hạn giữ lại hoặc không phải số.
    Array {
        elem: u32,
        len: u64,
        bytes: Vec<u8>,
    },
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    pub offset: u64,
    pub nbytes: u64,
    pub class: TensorClass,
}

#[derive(Debug)]
pub struct GgufIndex {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: u64,
    pub file_len: u64,
    pub data_start: u64,
    pub metadata: Vec<(String, MetaValue)>,
    pub tensors: Vec<TensorInfo>,
    /// Đọc một lần lúc mở, trước khi phân loại lớp MTP.
    pub(crate) spec: crate::ModelSpec,
}

impl GgufIndex {
    /// Hình dạng model theo bộ đọc của kiến trúc, đọc một lần lúc mở: sửa `metadata` sau đó
    /// không đổi giá trị này.
    pub fn spec(&self) -> &crate::ModelSpec {
        &self.spec
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .and_then(|(_, value)| value.as_u64())
    }

    pub fn meta_u64_any(&self, keys: &[&str]) -> Option<u64> {
        keys.iter().find_map(|key| self.meta_u64(key))
    }

    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .and_then(|(_, value)| match value {
                MetaValue::F64(v) => Some(*v),
                _ => None,
            })
    }

    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .and_then(|(_, value)| match value {
                MetaValue::String(text) => Some(text.as_str()),
                _ => None,
            })
    }

    pub fn meta_u32s(&self, key: &str) -> Option<Vec<u32>> {
        self.le_array(key, 4, |chunk| {
            let bytes: [u8; 4] = chunk.try_into().ok()?;
            Some(u32::from_le_bytes(bytes))
        })
    }

    pub fn meta_i32s(&self, key: &str) -> Option<Vec<i32>> {
        self.le_array(key, 5, |chunk| {
            let bytes: [u8; 4] = chunk.try_into().ok()?;
            Some(i32::from_le_bytes(bytes))
        })
    }

    pub fn meta_u64s(&self, key: &str) -> Option<Vec<u64>> {
        self.le_array(key, 10, |chunk| {
            let bytes: [u8; 8] = chunk.try_into().ok()?;
            Some(u64::from_le_bytes(bytes))
        })
    }

    pub fn meta_bools(&self, key: &str) -> Option<Vec<bool>> {
        let (elem, len, bytes) = self.array(key)?;
        if elem != 7 || bytes.len() as u64 != len {
            return None;
        }
        Some(bytes.iter().map(|b| *b != 0).collect())
    }

    fn array(&self, key: &str) -> Option<(u32, u64, &[u8])> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .and_then(|(_, value)| match value {
                MetaValue::Array { elem, len, bytes } => Some((*elem, *len, bytes.as_slice())),
                _ => None,
            })
    }

    fn le_array<T>(
        &self,
        key: &str,
        elem: u32,
        map: impl Fn(&[u8]) -> Option<T>,
    ) -> Option<Vec<T>> {
        let (got, len, bytes) = self.array(key)?;
        let width = match elem {
            4 | 5 => 4usize,
            10 | 11 => 8usize,
            _ => return None,
        };
        if got != elem || bytes.len() != usize::try_from(len).ok()?.checked_mul(width)? {
            return None;
        }
        bytes.chunks(width).map(map).collect()
    }
}
