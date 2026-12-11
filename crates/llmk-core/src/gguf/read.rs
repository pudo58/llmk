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
const MAX_TENSORS: u64 = 1_000_000;
const MAX_KV: u64 = 1_000_000;

struct Track<R> {
    inner: R,
    pos: u64,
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

    fn skip_typed(&mut self, ty: u32) -> Result<(), GgufError> {
        match ty {
            0 | 1 | 7 => self.discard(1),
            2 | 3 => self.discard(2),
            4..=6 => self.discard(4),
            10..=12 => self.discard(8),
            8 => self.skip_string(),
            9 => {
                let elem = self.u32()?;
                let len = self.u64()?;
                if len > MAX_ARRAY {
                    return Err(GgufError::Limit(format!("mảng dài {len}")));
                }
                for _ in 0..len {
                    self.skip_typed(elem)?;
                }
                Ok(())
            }
            other => Err(GgufError::Limit(format!("metadata type {other}"))),
        }
    }

    fn value(&mut self) -> Result<MetaValue, GgufError> {
        let ty = self.u32()?;
        self.read_typed(ty)
    }

    fn read_typed(&mut self, ty: u32) -> Result<MetaValue, GgufError> {
        Ok(match ty {
            0 => MetaValue::U64(self.bytes(1)?[0] as u64),
            1 => MetaValue::I64(self.bytes(1)?[0] as i8 as i64),
            2 => MetaValue::U64(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as u64),
            3 => MetaValue::I64(i16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as i64),
            4 => MetaValue::U64(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()) as u64),
            5 => MetaValue::I64(i32::from_le_bytes(self.bytes(4)?.try_into().unwrap()) as i64),
            6 => MetaValue::F64(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()) as f64),
            7 => MetaValue::Bool(self.bytes(1)?[0] != 0),
            8 => MetaValue::String(self.string()?),
            10 => MetaValue::U64(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap())),
            11 => MetaValue::I64(i64::from_le_bytes(self.bytes(8)?.try_into().unwrap())),
            12 => MetaValue::F64(f64::from_le_bytes(self.bytes(8)?.try_into().unwrap())),
            9 => {
                let elem = self.u32()?;
                let len = self.u64()?;
                if len > MAX_ARRAY {
                    return Err(GgufError::Limit(format!("mảng dài {len}")));
                }
                for _ in 0..len {
                    self.skip_typed(elem)?;
                }
                MetaValue::Array { elem, len }
            }
            other => return Err(GgufError::Limit(format!("metadata type {other}"))),
        })
    }
}

pub fn open(path: &Path) -> Result<GgufIndex, GgufError> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = Track {
        inner: BufReader::new(file),
        pos: 0,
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
    Ok(GgufIndex {
        path: path.to_path_buf(),
        version,
        alignment,
        file_len,
        data_start,
        metadata,
        tensors,
    })
}
