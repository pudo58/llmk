use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use super::class::classify;
use super::dtype::{GgmlType, tensor_nbytes};
use super::error::GgufError;
use super::index::{GgufIndex, MetaValue, TensorInfo};
use super::layout::{align_up, alignment_of, validate_ranges};
use super::{MAGIC, VERSION};
use llmk_consts::engine::gguf::read::{
    MAX_ARRAY, MAX_DIMS, MAX_KEPT_ARRAY_BYTES, MAX_KEPT_STRING_BYTES, MAX_KV, MAX_META_BYTES,
    MAX_META_DEPTH, MAX_META_ELEMS, MAX_STRING, MAX_TENSORS,
};

struct Track<R> {
    inner: R,
    pos: u64,
    file_len: u64,
    meta_bytes_left: u64,
    meta_elems_left: u64,
    string_bytes_left: u64,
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

    fn remaining(&self, n: u64) -> Result<(), GgufError> {
        if n > self.file_len.saturating_sub(self.pos) {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        }
        Ok(())
    }

    fn keep(&mut self, n: u64) -> Result<(), GgufError> {
        self.meta_bytes_left = self.meta_bytes_left.checked_sub(n).ok_or_else(|| {
            GgufError::Limit(llmk_env::text!(
                "metadata giữ lại vượt {MAX_META_BYTES} byte",
                "retained metadata exceeds {MAX_META_BYTES} bytes"
            ))
        })?;
        Ok(())
    }

    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, GgufError> {
        self.remaining(n as u64)?;
        self.keep(n as u64)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(n).map_err(|_| {
            GgufError::Limit(
                llmk_env::tr!(
                    "không đủ bộ nhớ cho metadata",
                    "not enough memory for metadata"
                )
                .into(),
            )
        })?;
        buf.resize(n, 0);
        self.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn string_len(&mut self) -> Result<u64, GgufError> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(GgufError::Limit(llmk_env::text!(
                "chuỗi dài {len} byte",
                "string is {len} bytes long"
            )));
        }
        Ok(len)
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.string_len()?;
        let bytes = self.bytes(len as usize)?;
        String::from_utf8(bytes).map_err(|_| GgufError::Utf8)
    }

    /// Trừ cả tiền tố và nội dung trước khi nới bộ đệm.
    fn string_array(&mut self, count: u64, keep: bool) -> Result<Vec<u8>, GgufError> {
        let mut bytes = Vec::new();
        for _ in 0..count {
            let len = self.string_len()?;
            if !keep {
                self.discard(len)?;
                continue;
            }
            let size = 8 + len;
            self.remaining(len)?;
            self.keep(size)?;
            self.string_bytes_left = self.string_bytes_left.checked_sub(size).ok_or_else(|| {
                GgufError::Limit(
                    llmk_env::tr!(
                        "tổng byte mảng chuỗi giữ lại",
                        "total bytes of kept string arrays"
                    )
                    .into(),
                )
            })?;
            bytes.try_reserve(size as usize).map_err(|_| {
                GgufError::Limit(
                    llmk_env::tr!(
                        "không đủ bộ nhớ cho mảng chuỗi",
                        "not enough memory for the string array"
                    )
                    .into(),
                )
            })?;
            bytes.extend_from_slice(&len.to_le_bytes());
            let start = bytes.len();
            bytes.resize(start + len as usize, 0);
            self.read_exact(&mut bytes[start..])?;
        }
        Ok(bytes)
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
            return Err(GgufError::Limit(llmk_env::text!(
                "metadata vượt ngân sách {MAX_META_ELEMS} phần tử",
                "metadata exceeds the budget of {MAX_META_ELEMS} elements"
            )));
        }
        self.meta_elems_left -= n;
        Ok(())
    }

    /// Chỉ giữ chuỗi ở mảng ngoài cùng có khoá được chọn.
    fn consume_array(
        &mut self,
        depth: u32,
        keep_strings: bool,
    ) -> Result<(u32, u64, Vec<u8>), GgufError> {
        if depth >= MAX_META_DEPTH {
            return Err(GgufError::Limit(llmk_env::text!(
                "mảng lồng sâu hơn {MAX_META_DEPTH}",
                "arrays nested deeper than {MAX_META_DEPTH}"
            )));
        }
        let elem = self.u32()?;
        let len = self.u64()?;
        if len > MAX_ARRAY {
            return Err(GgufError::Limit(llmk_env::text!(
                "mảng dài {len}",
                "array of length {len}"
            )));
        }
        self.charge(len)?;
        let bytes = if let Some(size) = scalar_bytes(elem) {
            let nbytes = len.checked_mul(size).ok_or(GgufError::Overflow)?;
            if nbytes <= MAX_KEPT_ARRAY_BYTES {
                let n = usize::try_from(nbytes).map_err(|_| GgufError::Overflow)?;
                if depth == 0 {
                    self.bytes(n)?
                } else {
                    self.discard(nbytes)?;
                    Vec::new()
                }
            } else {
                self.discard(nbytes)?;
                Vec::new()
            }
        } else if elem == 8 {
            self.string_array(len, keep_strings)?
        } else if elem == 9 {
            for _ in 0..len {
                self.consume_array(depth + 1, false)?;
            }
            Vec::new()
        } else {
            return Err(GgufError::Limit(format!("metadata type {elem}")));
        };
        Ok((elem, len, bytes))
    }

    fn value(&mut self, keep_strings: bool) -> Result<MetaValue, GgufError> {
        Ok(match self.u32()? {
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
                let (elem, len, bytes) = self.consume_array(0, keep_strings)?;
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
    open_with_strings(path, &[])
}

/// Mở GGUF và giữ nguyên payload mảng chuỗi cấp ngoài có khoá trong `keep`.
pub fn open_with_strings(path: &Path, keep: &[&str]) -> Result<GgufIndex, GgufError> {
    open_with_limit(path, keep, MAX_KEPT_STRING_BYTES)
}

pub(super) fn open_with_limit(
    path: &Path,
    keep: &[&str],
    string_bytes_left: u64,
) -> Result<GgufIndex, GgufError> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = Track {
        inner: BufReader::new(file),
        pos: 0,
        file_len,
        meta_bytes_left: MAX_META_BYTES,
        meta_elems_left: MAX_META_ELEMS,
        string_bytes_left,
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
        return Err(GgufError::Limit(
            llmk_env::tr!(
                "quá nhiều tensor hoặc metadata",
                "too many tensors or metadata entries"
            )
            .into(),
        ));
    }
    let mut metadata = Vec::with_capacity(n_kv.min(4096) as usize);
    for _ in 0..n_kv {
        let key = reader.string()?;
        let value = reader.value(keep.contains(&key.as_str()))?;
        metadata.push((key, value));
    }
    let alignment = alignment_of(&metadata)?;
    let mut tensors = Vec::with_capacity(n_tensors.min(4096) as usize);
    let mut type_at = Vec::with_capacity(tensors.capacity());
    for _ in 0..n_tensors {
        let name = reader.string()?;
        let n_dims = reader.u32()? as usize;
        if n_dims > MAX_DIMS {
            return Err(GgufError::BadShape {
                name,
                detail: llmk_env::text!("{n_dims} chiều", "{n_dims} dimensions"),
            });
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(reader.u64()?);
        }
        type_at.push(reader.pos);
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
        spec: crate::ModelSpec::default(),
        type_at,
    };
    index.spec = crate::ModelSpec::read(&index);
    tie_output(&mut index);
    mark_mtp_blocks(&mut index);
    Ok(index)
}

/// Model dense hay dùng chung bảng embedding làm LM head và không ghi `output.weight`: thêm một tên
/// thứ hai cho cùng vùng byte. Embedding vẫn đọc theo hàng, còn tên mới là tensor resident.
fn tie_output(index: &mut GgufIndex) {
    const OUTPUT: &str = "output.weight";
    if !index.spec.arch.is_some_and(crate::Arch::dense)
        || index.tensors.iter().any(|t| t.name == OUTPUT)
    {
        return;
    }
    if let Some(embed) = index.tensors.iter().find(|t| t.name == "token_embd.weight") {
        let mut output = embed.clone();
        output.name = OUTPUT.into();
        output.class = classify(OUTPUT);
        index.tensors.push(output);
    }
}

/// `nextn_predict_layers` lớp cuối (kiến trúc có MTP), gồm expert của `blk.40`, là MTP.
fn mark_mtp_blocks(index: &mut GgufIndex) {
    let Some(first) = index.spec.first_mtp() else {
        return;
    };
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
            file_len: u64::MAX,
            meta_bytes_left: MAX_META_BYTES,
            meta_elems_left: MAX_META_ELEMS,
            string_bytes_left: MAX_KEPT_STRING_BYTES,
        };
        track.value(false)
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
    fn strings_and_arrays_share_the_byte_budget() {
        let mut raw = 3u64.to_le_bytes().to_vec();
        raw.extend(b"key");
        raw.extend(4u32.to_le_bytes());
        raw.extend(1u64.to_le_bytes());
        raw.extend(7u32.to_le_bytes());
        raw.extend(1u64.to_le_bytes());
        raw.push(b'x');
        let mut track = Track {
            file_len: raw.len() as u64,
            inner: Cursor::new(raw),
            pos: 0,
            meta_bytes_left: 7,
            meta_elems_left: MAX_META_ELEMS,
            string_bytes_left: MAX_KEPT_STRING_BYTES,
        };
        assert_eq!(track.string().unwrap(), "key");
        assert_eq!(track.consume_array(0, false).unwrap().2, 7u32.to_le_bytes());
        assert!(matches!(track.string(), Err(GgufError::Limit(_))));
        assert_eq!(track.pos, track.file_len - 1);
        track.meta_bytes_left = MAX_META_BYTES;
        assert!(
            matches!(Track::bytes(&mut track, MAX_STRING as usize), Err(GgufError::Io(e)) if e.kind() == io::ErrorKind::UnexpectedEof)
        );
        assert_eq!(track.meta_bytes_left, MAX_META_BYTES);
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
