use super::dtype::tensor_nbytes;
use super::error::GgufError;
use super::layout::align_up;
use super::{MAGIC, VERSION};

#[derive(Clone, Debug)]
pub enum OutValue {
    U32(u32),
    U64(u64),
    Bool(bool),
    Str(String),
    StrArray(Vec<String>),
    U32Array(Vec<u32>),
    F32(f32),
    I32Array(Vec<i32>),
    BoolArray(Vec<bool>),
    F32Array(Vec<f32>),
}

#[derive(Clone, Debug)]
pub struct TensorOut {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: super::GgmlType,
    pub data: Vec<u8>,
}

pub fn write_gguf(
    meta: &[(String, OutValue)],
    tensors: &[TensorOut],
) -> Result<Vec<u8>, GgufError> {
    let alignment = meta
        .iter()
        .find(|(key, _)| key == "general.alignment")
        .map(|(_, value)| match value {
            OutValue::U32(v) => *v as u64,
            OutValue::U64(v) => *v,
            _ => 0,
        })
        .unwrap_or(32);
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 4096 {
        return Err(GgufError::Alignment(alignment));
    }
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut rel = 0u64;
    for tensor in tensors {
        let nbytes =
            tensor_nbytes(tensor.ty, &tensor.dims).map_err(|detail| GgufError::BadShape {
                name: tensor.name.clone(),
                detail,
            })?;
        if tensor.data.len() as u64 != nbytes {
            return Err(GgufError::DataLen {
                name: tensor.name.clone(),
                got: tensor.data.len(),
                expect: nbytes,
            });
        }
        rel = align_up(rel, alignment).ok_or(GgufError::Overflow)?;
        offsets.push(rel);
        rel = rel.checked_add(nbytes).ok_or(GgufError::Overflow)?;
    }
    let mut out = Vec::new();
    push_u32(&mut out, MAGIC);
    push_u32(&mut out, VERSION);
    push_u64(&mut out, tensors.len() as u64);
    push_u64(&mut out, meta.len() as u64);
    for (key, value) in meta {
        push_str(&mut out, key);
        match value {
            OutValue::U32(v) => {
                push_u32(&mut out, 4);
                push_u32(&mut out, *v);
            }
            OutValue::U64(v) => {
                push_u32(&mut out, 10);
                push_u64(&mut out, *v);
            }
            OutValue::Bool(v) => {
                push_u32(&mut out, 7);
                out.push(u8::from(*v));
            }
            OutValue::Str(text) => {
                push_u32(&mut out, 8);
                push_str(&mut out, text);
            }
            OutValue::StrArray(items) => {
                push_u32(&mut out, 9);
                push_u32(&mut out, 8);
                push_u64(&mut out, items.len() as u64);
                for item in items {
                    push_str(&mut out, item);
                }
            }
            OutValue::U32Array(items) => {
                push_u32(&mut out, 9);
                push_u32(&mut out, 4);
                push_u64(&mut out, items.len() as u64);
                for item in items {
                    push_u32(&mut out, *item);
                }
            }
            OutValue::F32(v) => {
                push_u32(&mut out, 6);
                push_u32(&mut out, v.to_bits());
            }
            OutValue::I32Array(items) => {
                push_u32(&mut out, 9);
                push_u32(&mut out, 5);
                push_u64(&mut out, items.len() as u64);
                for item in items {
                    push_u32(&mut out, *item as u32);
                }
            }
            OutValue::F32Array(items) => {
                push_u32(&mut out, 9);
                push_u32(&mut out, 6);
                push_u64(&mut out, items.len() as u64);
                for item in items {
                    push_u32(&mut out, item.to_bits());
                }
            }
            OutValue::BoolArray(items) => {
                push_u32(&mut out, 9);
                push_u32(&mut out, 7);
                push_u64(&mut out, items.len() as u64);
                out.extend(items.iter().map(|&b| u8::from(b)));
            }
        }
    }
    for (tensor, offset) in tensors.iter().zip(offsets.iter()) {
        push_str(&mut out, &tensor.name);
        push_u32(&mut out, tensor.dims.len() as u32);
        for dim in &tensor.dims {
            push_u64(&mut out, *dim);
        }
        push_u32(&mut out, tensor.ty.id());
        push_u64(&mut out, *offset);
    }
    let data_start = align_up(out.len() as u64, alignment).ok_or(GgufError::Overflow)?;
    out.resize(data_start as usize, 0);
    for (tensor, offset) in tensors.iter().zip(offsets.iter()) {
        let at = data_start + *offset;
        if out.len() < at as usize {
            out.resize(at as usize, 0);
        }
        out.extend_from_slice(&tensor.data);
    }
    Ok(out)
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_str(out: &mut Vec<u8>, text: &str) {
    push_u64(out, text.len() as u64);
    out.extend_from_slice(text.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{TensorClass, open};

    #[test]
    fn roundtrip_keeps_numeric_arrays_and_checks_bytes() {
        let meta = vec![
            ("general.alignment".into(), OutValue::U32(64)),
            ("llama.block_count".into(), OutValue::U32(2)),
            ("test.flags".into(), OutValue::U32Array(vec![1, 2, 3])),
        ];
        let weight = TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![2],
            ty: super::super::GgmlType::F32,
            data: 1.5f32
                .to_le_bytes()
                .into_iter()
                .chain(2.5f32.to_le_bytes())
                .collect(),
        };
        let bytes = write_gguf(&meta, &[weight]).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-gguf-roundtrip-{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let index = open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(index.alignment, 64);
        assert_eq!(index.data_start % 64, 0);
        assert_eq!(index.meta_u64("llama.block_count"), Some(2));
        assert_eq!(index.meta_u32s("test.flags"), Some(vec![1, 2, 3]));
        assert_eq!(index.tensors.len(), 1);
        assert_eq!(index.tensors[0].class, TensorClass::Gather);
        let at = index.type_offset("token_embd.weight").unwrap() as usize;
        assert_eq!(&bytes[at..at + 4], &0u32.to_le_bytes());
        assert_eq!(&bytes[at - 8..at], &2u64.to_le_bytes());
        assert_eq!(index.type_offset("w"), None);
        let start = index.data_start as usize;
        assert_eq!(&bytes[start..start + 4], &1.5f32.to_le_bytes());
    }

    #[test]
    fn rejects_unknown_dtype() {
        let mut raw = Vec::new();
        push_u32(&mut raw, MAGIC);
        push_u32(&mut raw, VERSION);
        push_u64(&mut raw, 1);
        push_u64(&mut raw, 0);
        push_str(&mut raw, "w");
        push_u32(&mut raw, 1);
        push_u64(&mut raw, 1);
        push_u32(&mut raw, 999);
        push_u64(&mut raw, 0);
        while raw.len() % 32 != 0 {
            raw.push(0);
        }
        raw.extend_from_slice(&[0, 0, 0, 0]);
        let path =
            std::env::temp_dir().join(format!("llmk-gguf-badtype-{}.gguf", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let err = open(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(
            err,
            crate::gguf::GgufError::UnknownType { type_id: 999, .. }
        ));
    }
}
