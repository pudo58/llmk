//! Gather một hàng embedding qua `Session` (mốc 6a).

use llmk_core::GgmlType;
use llmk_core::Session;
use llmk_core::SessionError;

#[derive(Debug)]
pub enum EmbedError {
    Session(SessionError),
    Shape,
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Session(err) => write!(f, "embedding: {err}"),
            Self::Shape => f.write_str(llmk_env::tr!(
                "embedding: hidden không khớp tensor",
                "embedding: hidden does not match the tensor"
            )),
        }
    }
}

impl std::error::Error for EmbedError {}

impl From<SessionError> for EmbedError {
    fn from(err: SessionError) -> Self {
        Self::Session(err)
    }
}

/// Đọc hàng `token_id` của `tensor_name` (thường `token_embd.weight`) vào `out` FP32.
pub fn gather_embedding_f32(
    session: &mut Session,
    tensor_name: &str,
    token_id: u32,
    hidden: usize,
    out: &mut [f32],
) -> Result<(), EmbedError> {
    let table = session.gather_plan(tensor_name)?;
    gather_bound(session, table, token_id, hidden, out)
}

pub(crate) fn gather_bound(
    session: &mut Session,
    table: llmk_core::GatherPlan,
    token_id: u32,
    hidden: usize,
    out: &mut [f32],
) -> Result<(), EmbedError> {
    if out.len() != hidden {
        return Err(EmbedError::Shape);
    }
    let (ty, row_bytes) = (table.ty(), table.row_bytes());
    let mut raw = vec![0u8; row_bytes];
    session.gather_rows(table, &[token_id], &mut raw)?;
    dequant_row(ty, &raw, out).map_err(|_| EmbedError::Shape)
}

/// Embedding FP32 của từng ID trong `ids`. Mọi hàng đi qua một lần `gather_rows`: hàng lặp
/// đọc một lần, hàng thiếu đọc song song. Byte giống hệt gọi `gather_bound` từng ID.
pub(crate) fn gather_bound_many(
    session: &mut Session,
    table: llmk_core::GatherPlan,
    ids: &[u32],
    hidden: usize,
) -> Result<Vec<Vec<f32>>, EmbedError> {
    let (ty, row_bytes) = (table.ty(), table.row_bytes());
    let mut raw = vec![0u8; row_bytes * ids.len()];
    session.gather_rows(table, ids, &mut raw)?;
    (0..ids.len())
        .map(|i| {
            let mut out = vec![0f32; hidden];
            dequant_row(ty, &raw[i * row_bytes..(i + 1) * row_bytes], &mut out)
                .map_err(|_| EmbedError::Shape)?;
            Ok(out)
        })
        .collect()
}

pub(crate) fn dequant_row(ty: GgmlType, raw: &[u8], out: &mut [f32]) -> Result<(), ()> {
    match ty {
        GgmlType::F32 => {
            if raw.len() != out.len() * 4 {
                return Err(());
            }
            for (slot, chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *slot = f32::from_le_bytes(*chunk);
            }
            Ok(())
        }
        GgmlType::F16 => half_row(raw, out, llmk_cpu::f16_to_f32),
        GgmlType::BF16 => half_row(raw, out, llmk_cpu::bf16_to_f32),
        GgmlType::Q8_0 => block_row(raw, out, 32, 34, dequant_q8_0),
        GgmlType::Q5_0 => block_row(raw, out, 32, 22, dequant_q5_0),
        GgmlType::Q4K => block_row(raw, out, 256, 144, |block, dst| {
            llmk_cpu::dequant_block_q4_k(block, dst).map_err(|_| ())
        }),
        GgmlType::Q6K => block_row(raw, out, 256, 210, |block, dst| {
            llmk_cpu::dequant_block_q6_k(block, dst).map_err(|_| ())
        }),
        _ => Err(()),
    }
}

fn half_row(raw: &[u8], out: &mut [f32], map: fn(u16) -> f32) -> Result<(), ()> {
    if raw.len() != out.len() * 2 {
        return Err(());
    }
    for (slot, chunk) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
        *slot = map(u16::from_le_bytes(*chunk));
    }
    Ok(())
}

fn block_row(
    raw: &[u8],
    out: &mut [f32],
    qk: usize,
    block_bytes: usize,
    dequant: impl Fn(&[u8], &mut [f32]) -> Result<(), ()>,
) -> Result<(), ()> {
    if !out.len().is_multiple_of(qk) || raw.len() != out.len() / qk * block_bytes {
        return Err(());
    }
    for (block, dst) in raw.chunks(block_bytes).zip(out.chunks_mut(qk)) {
        dequant(block, dst)?;
    }
    Ok(())
}

fn dequant_q8_0(block: &[u8], out: &mut [f32]) -> Result<(), ()> {
    if block.len() != 34 || out.len() != 32 {
        return Err(());
    }
    let d = llmk_cpu::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    for (slot, byte) in out.iter_mut().zip(&block[2..]) {
        *slot = d * f32::from(*byte as i8);
    }
    Ok(())
}

fn dequant_q5_0(block: &[u8], out: &mut [f32]) -> Result<(), ()> {
    if block.len() != 22 || out.len() != 32 {
        return Err(());
    }
    let d = llmk_cpu::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let qs = &block[6..];
    for j in 0..16 {
        let xh_0 = ((qh >> j) << 4) & 0x10;
        let xh_1 = (qh >> (j + 12)) & 0x10;
        let x0 = (((qs[j] & 0x0F) as u32) | xh_0).wrapping_sub(16) as i32;
        let x1 = (((qs[j] >> 4) as u32) | xh_1).wrapping_sub(16) as i32;
        out[j] = d * x0 as f32;
        out[j + 16] = d * x1 as f32;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmk_core::{TensorOut, write_gguf};
    use std::path::Path;

    #[test]
    fn gathers_row_by_token_id() {
        let mut data = vec![0u8; 16];
        for row in 0..4u8 {
            let v = (row as f32 + 1.0).to_le_bytes();
            data[row as usize * 4..row as usize * 4 + 4].copy_from_slice(&v);
        }
        let tensors = vec![TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![1, 4],
            ty: GgmlType::F32,
            data,
        }];
        let bytes = write_gguf(&[], &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-embed-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mut session = Session::open(Path::new(&path), 10_000, 0).unwrap();
        let mut out = [0f32; 1];
        gather_embedding_f32(&mut session, "token_embd.weight", 2, 1, &mut out).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!((out[0] - 3.0).abs() < 1e-6);
    }
}
