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
    Array { elem: u32, len: u64 },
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
}

impl GgufIndex {
    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .and_then(|(_, value)| value.as_u64())
    }

    pub fn meta_u64_any(&self, keys: &[&str]) -> Option<u64> {
        keys.iter().find_map(|key| self.meta_u64(key))
    }
}
