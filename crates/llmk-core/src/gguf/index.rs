use std::path::PathBuf;

use super::class::TensorClass;
use super::dtype::GgmlType;
use super::error::GgufError;

#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    /// Mảng số nhỏ: payload LE. Mảng chuỗi có khoá được chọn khi mở: payload gốc, gồm cả
    /// tiền tố u64 LE của từng chuỗi. Rỗng khi bị bỏ qua.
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

#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// Chỗ ghi số hiệu kiểu của từng tensor trong file, cùng thứ tự với `tensors`.
    pub(crate) type_at: Vec<u64>,
}

impl GgufIndex {
    /// Hình dạng model theo bộ đọc của kiến trúc, đọc một lần lúc mở: sửa `metadata` sau đó
    /// không đổi giá trị này.
    pub fn spec(&self) -> &crate::ModelSpec {
        &self.spec
    }

    /// Vị trí 4 byte số hiệu kiểu của tensor `name` trong file. Ngay sau đó là 8 byte `offset`.
    pub fn type_offset(&self, name: &str) -> Option<u64> {
        let at = self.tensors.iter().position(|t| t.name == name)?;
        self.type_at.get(at).copied()
    }

    fn meta_value(&self, key: &str) -> Option<&MetaValue> {
        self.metadata
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta_value(key)?.as_u64()
    }

    /// Chỉ nhận giá trị bool vô hướng.
    pub fn meta_bool(&self, key: &str) -> Option<bool> {
        match self.meta_value(key)? {
            MetaValue::Bool(value) => Some(*value),
            _ => None,
        }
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

    /// Mượn chuỗi UTF-8 từ payload đã giữ, kiểm đủ số phần tử và hết đúng bộ đệm.
    pub fn meta_strings(&self, key: &str) -> Result<Vec<&str>, GgufError> {
        let (len, mut rest) = match self.meta_value(key) {
            None => return Err(GgufError::MissingMeta(key.into())),
            Some(MetaValue::Array {
                elem: 8,
                len,
                bytes,
            }) => (*len, bytes.as_slice()),
            _ => return Err(GgufError::ExpectedStringArray(key.into())),
        };
        if len > 0 && rest.is_empty() {
            return Err(GgufError::SkippedStringArray(key.into()));
        }

        // Mỗi chuỗi chiếm ít nhất 8 byte, kể cả chuỗi rỗng.
        let mut strings = Vec::new();
        let capacity = len.min((rest.len() / 8) as u64) as usize;
        strings.try_reserve_exact(capacity).map_err(|_| {
            GgufError::Limit(
                llmk_env::tr!(
                    "không đủ bộ nhớ cho danh sách chuỗi",
                    "not enough memory for the string list"
                )
                .into(),
            )
        })?;
        for index in 0..len {
            if rest.is_empty() {
                return Err(GgufError::StringCount {
                    key: key.into(),
                    expected: len,
                    got: index,
                });
            }
            let bad_len = || GgufError::StringLength {
                key: key.into(),
                index,
            };
            let (prefix, data) = rest.split_first_chunk::<8>().ok_or_else(bad_len)?;
            let size = usize::try_from(u64::from_le_bytes(*prefix)).map_err(|_| bad_len())?;
            let (text, tail) = data.split_at_checked(size).ok_or_else(bad_len)?;
            strings.push(std::str::from_utf8(text).map_err(|_| GgufError::Utf8)?);
            rest = tail;
        }
        if !rest.is_empty() {
            return Err(GgufError::TrailingBytes {
                key: key.into(),
                extra: rest.len(),
            });
        }
        Ok(strings)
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

    pub fn meta_f32s(&self, key: &str) -> Option<Vec<f32>> {
        self.le_array(key, 6, |chunk| {
            let bytes: [u8; 4] = chunk.try_into().ok()?;
            Some(f32::from_le_bytes(bytes))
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
            4..=6 => 4usize,
            10 | 11 => 8usize,
            _ => return None,
        };
        if got != elem || bytes.len() != usize::try_from(len).ok()?.checked_mul(width)? {
            return None;
        }
        bytes.chunks(width).map(map).collect()
    }
}
