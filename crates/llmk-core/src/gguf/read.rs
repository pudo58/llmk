use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use super::class::classify;
use super::dtype::{GgmlType, tensor_nbytes};
use super::error::GgufError;
use super::index::{GgufIndex, MetaValue, TensorInfo};
use super::layout::{align_up, alignment_of, validate_ranges};
use super::{MAGIC, VERSION};

const MAX_DIMS: usize = 16;
const MAX_STRING: u64 = 16 * 1024 * 1024;
const MAX_ARRAY: u64 = 50_000_000;
/// Tổng số phần tử mảng được duyệt trong toàn bộ metadata của một file.
const MAX_META_ELEMS: u64 = 100_000_000;
const MAX_META_DEPTH: u32 = 8;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_KV: u64 = 1_000_000;

struct Track<R> {
    inner: R,
    pos: u64,
    meta_elems_left: u64,
}

impl<R: Read> Read for Track<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl<R: Read> Track<R> {
    fn u32(&mut self) -> Result<u32, GgufError> {
        let mut buf = [0u8; 4];
        self.read_exact(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        let mut buf = [0u8; 8];
        self.read_exact(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, GgufError> {
        let mut buf = vec![0u8; n];
        self.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(GgufError::Limit(format!("chuỗi dài {len} byte")));
        }
        let bytes = self.bytes(len as usize)?;
        String::from_utf8(bytes).map_err(|_| GgufError::Utf8)
    }

    fn skip_string(&mut self) -> Result<(), GgufError> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(GgufError::Limit(format!("chuỗi dài {len} byte")));
        }
        self.discard(len)
    }

    fn discard(&mut self, mut n: u64) -> Result<(), GgufError> {
        let mut buf = [0u8; 8192];
        while n > 0 {
            let take = n.min(buf.len() as u64) as usize;
            self.read_exact(&mut buf[..take])?;
            n -= take as u64;
        }
        Ok(())
    }

    fn charge(&mut self, n: u64) -> Result<(), GgufError> {
        if n > self.meta_elems_left {
            return Err(GgufError::Limit(format!(
                "metadata vượt ngân sách {MAX_META_ELEMS} phần tử"
            )));
        }
        self.meta_elems_left -= n;
        Ok(())
    }

    /// Đọc một mảng. Mảng số nhỏ được giữ lại; chuỗi, mảng lồng và mảng quá dài chỉ bị bỏ.
    fn consume_array(&mut self, depth: u32) -> Result<(u32, u64, Vec<u8>), GgufError> {
        if depth >= MAX_META_DEPTH {
            return Err(GgufError::Limit(format!(
                "mảng lồng sâu hơn {MAX_META_DEPTH}"
            )));
        }
        let elem = self.u32()?;
        let len = self.u64()?;
        if len > MAX_ARRAY {
            return Err(GgufError::Limit(format!("mảng dài {len}")));
        }
        self.charge(len)?;
        let bytes = if let Some(size) = scalar_bytes(elem) {
            let nbytes = len.checked_mul(size).ok_or(GgufError::Overflow)?;
            if nbytes <= MAX_KEPT_ARRAY_BYTES {
                let n = usize::try_from(nbytes).map_err(|_| GgufError::Overflow)?;
                let mut buf = vec![0u8; n];
                self.read_exact(&mut buf)?;
                buf
            } else {
                self.discard(nbytes)?;
                Vec::new()
            }
        } else if elem == 8 {
            for _ in 0..len {
                self.skip_string()?;
            }
            Vec::new()
        } else if elem == 9 {
            for _ in 0..len {
                let _ = self.consume_array(depth + 1)?;
            }
            Vec::new()
        } else {
            return Err(GgufError::Limit(format!("metadata type {elem}")));
        };
        Ok((elem, len, bytes))
    }

    fn value(&mut self) -> Result<MetaValue, GgufError> {
        let ty = self.u32()?;
        self.read_typed(ty, 0)
    }

    fn read_typed(&mut self, ty: u32, depth: u32) -> Result<MetaValue, GgufError> {
        Ok(match ty {
            0 => MetaValue::U64(self.bytes(1)?[0] as u64),
            1 => MetaValue::I64(self.bytes(1)?[0] as i8 as i64),
            2 => MetaValue::U64(u16::from_le_bytes(self.fixed::<2>()?) as u64),
            3 => MetaValue::I64(i16::from_le_bytes(self.fixed::<2>()?) as i64),
            4 => MetaValue::U64(u32::from_le_bytes(self.fixed::<4>()?) as u64),
            5 => MetaValue::I64(i32::from_le_bytes(self.fixed::<4>()?) as i64),
            6 => MetaValue::F64(f32::from_le_bytes(self.fixed::<4>()?) as f64),
            7 => MetaValue::Bool(self.bytes(1)?[0] != 0),
            8 => MetaValue::String(self.string()?),
            10 => MetaValue::U64(u64::from_le_bytes(self.fixed::<8>()?)),
            11 => MetaValue::I64(i64::from_le_bytes(self.fixed::<8>()?)),
            12 => MetaValue::F64(f64::from_le_bytes(self.fixed::<8>()?)),
            9 => {
                let (elem, len, bytes) = self.consume_array(depth)?;
                MetaValue::Array { elem, len, bytes }
            }
            other => return Err(GgufError::Limit(format!("metadata type {other}"))),
        })
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut buf = [0u8; N];
        self.read_exact(&mut buf)?;
        Ok(buf)
    }
}

/// Giữ payload mảng số tới mức này. Bảng token lớn hơn thì chỉ còn độ dài.
const MAX_KEPT_ARRAY_BYTES: u64 = 4 * 1024 * 1024;

fn scalar_bytes(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

pub fn open(path: &Path) -> Result<GgufIndex, GgufError> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = Track {
        inner: BufReader::new(file),
        pos: 0,
        meta_elems_left: MAX_META_ELEMS,
    };
    let magic = reader.u32()?;
    if magic != MAGIC {
        return Err(GgufError::Magic);
    }
    let version = reader.u32()?;
    if version != VERSION {
        return Err(GgufError::Version(version));
    }
    let n_tensors = reader.u64()?;
    let n_kv = reader.u64()?;
    if n_tensors > MAX_TENSORS || n_kv > MAX_KV {
        return Err(GgufError::Limit("quá nhiều tensor hoặc metadata".into()));
    }
    let mut metadata = Vec::with_capacity(n_kv.min(4096) as usize);
    for _ in 0..n_kv {
        let key = reader.string()?;
        let value = reader.value()?;
        metadata.push((key, value));
    }
    let alignment = alignment_of(&metadata)?;
    let mut tensors = Vec::with_capacity(n_tensors.min(4096) as usize);
    for _ in 0..n_tensors {
        let name = reader.string()?;
        let n_dims = reader.u32()? as usize;
        if n_dims > MAX_DIMS {
            return Err(GgufError::BadShape {
                name,
                detail: format!("{n_dims} chiều"),
            });
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(reader.u64()?);
        }
        let type_id = reader.u32()?;
        let offset = reader.u64()?;
        let ty = GgmlType::from_u32(type_id).ok_or_else(|| GgufError::UnknownType {
            name: name.clone(),
            type_id,
        })?;
        let nbytes = tensor_nbytes(ty, &dims).map_err(|detail| GgufError::BadShape {
            name: name.clone(),
            detail,
        })?;
        let class = classify(&name);
        tensors.push(TensorInfo {
            name,
            dims,
            ty,
            offset,
            nbytes,
            class,
        });
    }
    let data_start = align_up(reader.pos, alignment).ok_or(GgufError::Overflow)?;
    validate_ranges(file_len, data_start, &tensors)?;
    let mut index = GgufIndex {
        path: path.to_path_buf(),
        version,
        alignment,
        file_len,
        data_start,
        metadata,
        tensors,
    };
    mark_mtp_blocks(&mut index);
    Ok(index)
}

/// `qwen4exp.nextn_predict_layers` lớp cuối, gồm expert của `blk.40`, là MTP.
fn mark_mtp_blocks(index: &mut GgufIndex) {
    let Some(blocks) = index.meta_u64("qwen4exp.block_count") else {
        return;
    };
    let Some(nextn) = index.meta_u64("qwen4exp.nextn_predict_layers") else {
        return;
    };
    if nextn == 0 || nextn >= blocks {
        return;
    }
    let first = u32::try_from(blocks - nextn).unwrap_or(u32::MAX);
    for tensor in &mut index.tensors {
        if super::block_layer(&tensor.name).is_some_and(|layer| layer >= first) {
            tensor.class = super::TensorClass::Mtp;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{self, Cursor, Read};

    use super::*;

    fn parse_value(reader: impl Read) -> Result<MetaValue, GgufError> {
        let mut track = Track {
            inner: reader,
            pos: 0,
            meta_elems_left: MAX_META_ELEMS,
        };
        track.value()
    }

    /// `head`, rồi đúng `zeros` byte 0, rồi `tail`.
    struct Sandwich {
        head: Vec<u8>,
        zeros: u64,
        tail: Vec<u8>,
        pos: u64,
    }

    impl Read for Sandwich {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if buf.is_empty() {
                return Ok(0);
            }
            let head = self.head.len() as u64;
            let mid_end = head + self.zeros;
            let total = mid_end + self.tail.len() as u64;
            if self.pos >= total {
                return Ok(0);
            }
            let mut filled = 0;
            while filled < buf.len() && self.pos < total {
                if self.pos < head {
                    buf[filled] = self.head[self.pos as usize];
                } else if self.pos < mid_end {
                    buf[filled] = 0;
                } else {
                    buf[filled] = self.tail[(self.pos - mid_end) as usize];
                }
                self.pos += 1;
                filled += 1;
            }
            Ok(filled)
        }
    }

    #[test]
    fn nested_array_past_depth_is_rejected() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&9u32.to_le_bytes());
        for _ in 0..MAX_META_DEPTH {
            raw.extend_from_slice(&9u32.to_le_bytes());
            raw.extend_from_slice(&1u64.to_le_bytes());
        }
        let err = parse_value(Cursor::new(raw)).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("sâu"), "{text}");
    }

    #[test]
    fn two_max_arrays_hit_element_budget_without_hanging() {
        let mut head = Vec::new();
        head.extend_from_slice(&9u32.to_le_bytes());
        head.extend_from_slice(&9u32.to_le_bytes());
        head.extend_from_slice(&2u64.to_le_bytes());
        head.extend_from_slice(&0u32.to_le_bytes());
        head.extend_from_slice(&MAX_ARRAY.to_le_bytes());
        let mut tail = Vec::new();
        tail.extend_from_slice(&0u32.to_le_bytes());
        tail.extend_from_slice(&MAX_ARRAY.to_le_bytes());
        let reader = Sandwich {
            head,
            zeros: MAX_ARRAY,
            tail,
            pos: 0,
        };
        let err = parse_value(reader).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("ngân sách"), "{text}");
    }
}
