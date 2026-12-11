use std::fmt;
use std::path::Path;

use crate::decoder::{DecoderError, GreedyDecoder};

pub struct DecodeRequest<'a> {
    pub model: &'a Path,
    pub ids: &'a [u32],
    pub ctx: u32,
    pub max_new: u32,
    pub ram_bytes: u64,
    pub state_bytes: u64,
}

#[derive(Debug)]
pub enum DecodeError {
    Decoder(DecoderError),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Decoder(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decoder(err) => Some(err),
        }
    }
}

impl From<DecoderError> for DecodeError {
    fn from(err: DecoderError) -> Self {
        Self::Decoder(err)
    }
}

/// Teacher-force prompt, rồi greedy `max_new` token (mốc 7).
pub fn decode(request: DecodeRequest<'_>) -> Result<Vec<u32>, DecodeError> {
    let ctx = usize::try_from(request.ctx).unwrap_or(usize::MAX);
    if request.ids.is_empty() {
        return Ok(Vec::new());
    }
    if request.ids.len() > ctx {
        return Err(DecodeError::Decoder(crate::decoder::DecoderError::Layout(
            "prompt dài hơn ctx".into(),
        )));
    }

    let mut dec = GreedyDecoder::open(request.model, request.ram_bytes, request.state_bytes)?;
    let mut out = request.ids.to_vec();
    if out.len() > 1 {
        for &tid in &out[..out.len() - 1] {
            if dec.tokens_seen() as usize >= ctx {
                break;
            }
            dec.step_token(tid, false)?;
        }
    }
    let mut cur = *out.last().expect("ids không rỗng");
    for _ in 0..request.max_new {
        if dec.tokens_seen() as usize >= ctx {
            break;
        }
        let next = dec.step_token(cur, true)?.expect("generate phải trả token");
        out.push(next);
        cur = next;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmk_core::{GgmlType, TensorOut, write_gguf};

    fn toy_identity_gguf(path: &std::path::Path) {
        let mut emb = vec![0u8; 64];
        let mut out_w = vec![0u8; 64];
        for t in 0..4usize {
            let one = 1f32.to_le_bytes();
            emb[t * 16 + t * 4..t * 16 + t * 4 + 4].copy_from_slice(&one);
            out_w[t * 16 + t * 4..t * 16 + t * 4 + 4].copy_from_slice(&one);
        }
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 4],
                ty: GgmlType::F32,
                data: emb,
            },
            TensorOut {
                name: "output.weight".into(),
                dims: vec![4, 4],
                ty: GgmlType::F32,
                data: out_w,
            },
        ];
        let bytes = write_gguf(&[], &tensors).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn greedy_decode_appends_tokens() {
        let path =
            std::env::temp_dir().join(format!("llmk-decode-greedy-{}.gguf", std::process::id()));
        toy_identity_gguf(&path);
        let out = decode(DecodeRequest {
            model: &path,
            ids: &[1],
            ctx: 128,
            max_new: 2,
            ram_bytes: 64 * 1024,
            state_bytes: 0,
        })
        .unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], 1);
        assert_eq!(out[1], 1);
        assert_eq!(out[2], 1);
    }

    #[test]
    fn decode_respects_ram_budget_from_request() {
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 4],
                ty: GgmlType::F32,
                data: vec![0; 64],
            },
            TensorOut {
                name: "output.weight".into(),
                dims: vec![1000, 4],
                ty: GgmlType::F32,
                data: vec![0; 16_000],
            },
        ];
        let bytes = write_gguf(&[], &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-decode-ram-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let err = decode(DecodeRequest {
            model: &path,
            ids: &[0],
            ctx: 64,
            max_new: 1,
            ram_bytes: 1000,
            state_bytes: 0,
        })
        .unwrap_err();
        let _ = std::fs::remove_file(&path);
        match err {
            DecodeError::Decoder(DecoderError::Session(llmk_core::SessionError::CannotRun { .. })) => {
            }
            other => panic!("kỳ vọng CannotRun, gặp {other}"),
        }
    }
}