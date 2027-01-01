//! Metadata stack Qwen4 từ GGUF (mốc 7).

use llmk_core::{GgufIndex, TensorClass};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QwenStackConfig {
    pub hidden: usize,
    pub vocab: usize,
    pub block_count: u32,
    /// Mỗi nhóm = 3×DeltaNet+MoE + 1×QSA+MoE → `ceil(block_count / 4)`.
    pub num_groups: u32,
    pub embed_tensor: String,
    pub output_tensor: String,
    pub ngram_tensor: Option<String>,
}

#[derive(Debug)]
pub enum ModelError {
    Layout(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Layout(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ModelError {}

pub fn stack_config_from_index(index: &GgufIndex) -> Result<QwenStackConfig, ModelError> {
    let embed = index
        .tensors
        .iter()
        .find(|t| t.class == TensorClass::Gather && t.name.contains("token_embd"))
        .ok_or_else(|| {
            ModelError::Layout(
                llmk_env::tr!(
                    "không thấy token_embd.weight",
                    "token_embd.weight not found"
                )
                .into(),
            )
        })?;
    let output = index
        .tensors
        .iter()
        .find(|t| t.name == "output.weight")
        .ok_or_else(|| {
            ModelError::Layout(
                llmk_env::tr!("không thấy output.weight", "output.weight not found").into(),
            )
        })?;
    let (hidden, vocab) = embed_dims(embed.dims.as_slice())?;
    let ngram_tensor = index
        .tensors
        .iter()
        .find(|t| t.class == TensorClass::Ngram)
        .map(|t| t.name.clone());
    let block_count = index
        .meta_u64_any(&[
            "llama.block_count",
            "qwen4.block_count",
            "qwen4exp.block_count",
            "qwen35moe.block_count",
            "qwen3moe.block_count",
            "qwen3.block_count",
            "qwen2.block_count",
        ])
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0);
    let num_groups = if block_count == 0 {
        0
    } else {
        block_count.div_ceil(4)
    };
    let _ = output;
    Ok(QwenStackConfig {
        hidden,
        vocab,
        block_count,
        num_groups,
        embed_tensor: embed.name.clone(),
        output_tensor: output.name.clone(),
        ngram_tensor,
    })
}

fn embed_dims(dims: &[u64]) -> Result<(usize, usize), ModelError> {
    if dims.len() < 2 {
        return Err(ModelError::Layout(
            llmk_env::tr!(
                "token_embd cần ít nhất hai chiều [hidden, vocab]",
                "token_embd needs at least two dimensions [hidden, vocab]"
            )
            .into(),
        ));
    }
    let hidden = usize::try_from(dims[0]).map_err(|_| {
        ModelError::Layout(llmk_env::tr!("hidden quá lớn", "hidden is too large").into())
    })?;
    let vocab = usize::try_from(dims[1]).map_err(|_| {
        ModelError::Layout(llmk_env::tr!("vocab quá lớn", "vocab is too large").into())
    })?;
    if hidden == 0 || vocab == 0 {
        return Err(ModelError::Layout(
            llmk_env::tr!("hidden/vocab phải > 0", "hidden/vocab must be > 0").into(),
        ));
    }
    Ok((hidden, vocab))
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmk_core::{GgmlType, TensorOut, write_gguf};

    #[test]
    fn derives_group_count_from_blocks() {
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 8],
                ty: GgmlType::F32,
                data: vec![0; 128],
            },
            TensorOut {
                name: "output.weight".into(),
                dims: vec![8, 4],
                ty: GgmlType::F32,
                data: vec![0; 128],
            },
        ];
        let meta = vec![("llama.block_count".into(), llmk_core::OutValue::U32(40))];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-model-meta-{}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = llmk_core::open(&path).unwrap();
        let cfg = stack_config_from_index(&index).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(cfg.num_groups, 10);
        assert_eq!(cfg.hidden, 4);
        assert_eq!(cfg.vocab, 8);
    }
}
