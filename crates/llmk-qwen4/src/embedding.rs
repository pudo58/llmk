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
            Self::Shape => f.write_str("embedding: hidden không khớp tensor"),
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
    if out.len() != hidden {
        return Err(EmbedError::Shape);
    }
    let tensor = session
        .index()
        .tensors
        .iter()
        .find(|t| t.name == tensor_name)
        .ok_or_else(|| {
            SessionError::ExpertLayout(format!("không thấy tensor {tensor_name}"))
        })?;
    if tensor.ty != GgmlType::F32 {
        return Err(EmbedError::Session(SessionError::ExpertLayout(
            "gather_embedding_f32 chỉ hỗ trợ F32 trong mốc 6a".into(),
        )));
    }
    let row_bytes = hidden * 4;
    let mut raw = vec![0u8; row_bytes];
    session.gather_tensor_rows(tensor_name, &[token_id], &mut raw)?;
    let rows = raw.as_chunks::<4>();
    debug_assert_eq!(rows.1.len(), 0);
    for (o, chunk) in out.iter_mut().zip(rows.0) {
        *o = f32::from_le_bytes(*chunk);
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
        let path =
            std::env::temp_dir().join(format!("llmk-embed-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let mut session = Session::open(Path::new(&path), 10_000, 0).unwrap();
        let mut out = [0f32; 1];
        gather_embedding_f32(&mut session, "token_embd.weight", 2, 1, &mut out).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!((out[0] - 3.0).abs() < 1e-6);
    }
}