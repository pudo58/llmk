//! Phần PLE trong cấu hình `qwen4exp`: bảng n-gram và các lớp dùng nó.

use super::*;

/// Đọc metadata PLE. `n_layers`: số lớp của model, mọi lớp PLE phải nằm trong đó.
pub(super) fn load(index: &GgufIndex, n_layers: usize) -> Result<(PleMeta, Vec<usize>), String> {
    let ngram = need_usize(index, "qwen4exp.ple.ngram_size")?;
    let per_gram = need_usize(index, "qwen4exp.ple.heads_per_ngram")?;
    let conv_k = need_usize(index, "qwen4exp.ple.conv_kernel")?;
    let eos = u32::try_from(need_u64(index, "qwen4exp.ple.eos_token_id")?).map_err(|_| {
        llmk_env::tr!("ple.eos_token_id vượt u32", "ple.eos_token_id exceeds u32").to_string()
    })?;
    let head_dim_ple = need_usize(index, "qwen4exp.embedding_length_per_layer_input")?;
    let multipliers = index
        .meta_u64s("qwen4exp.ple.layer_multipliers")
        .ok_or_else(|| missing("qwen4exp.ple.layer_multipliers"))?;
    let offsets = index
        .meta_u64s("qwen4exp.ple.head_offsets")
        .ok_or_else(|| missing("qwen4exp.ple.head_offsets"))?;
    let vocabs = index
        .meta_u64s("qwen4exp.ple.head_vocab_sizes")
        .ok_or_else(|| missing("qwen4exp.ple.head_vocab_sizes"))?;
    let heads = per_gram * ngram.saturating_sub(1);
    if multipliers.len() < ngram || offsets.len() != heads || vocabs.len() != heads {
        return Err(llmk_env::tr!(
            "PLE multipliers/offsets/vocab không khớp số head",
            "PLE multipliers/offsets/vocab do not match the number of heads"
        )
        .into());
    }
    let ple_layers = index
        .meta_i32s("qwen4exp.ple.layers")
        .ok_or_else(|| missing("qwen4exp.ple.layers"))?
        .into_iter()
        .map(|v| {
            usize::try_from(v)
                .map_err(|_| llmk_env::tr!("ple.layers âm", "ple.layers is negative").to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    for layer in &ple_layers {
        if *layer >= n_layers {
            return Err(llmk_env::text!(
                "PLE lớp {layer} nằm ngoài 0..{n_layers}",
                "PLE layer {layer} is outside 0..{n_layers}"
            ));
        }
    }
    let ple = PleMeta {
        ngram,
        per_gram,
        heads,
        conv_k,
        eos,
        head_dim: head_dim_ple,
        multipliers,
        offsets,
        vocabs,
        table: "per_layer_token_embd.weight".into(),
    };
    Ok((ple, ple_layers))
}
