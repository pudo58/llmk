#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorClass {
    /// Đọc trọn mỗi token: attention, DeltaNet, router, shared expert, norm, LM head.
    Resident,
    Expert,
    /// Bảng tra theo hàng. Cả bảng ở trên SSD; mỗi token chỉ đọc một số hàng.
    Gather,
    Ngram,
    Mtp,
    Vision,
}

impl TensorClass {
    pub fn name(self) -> &'static str {
        match self {
            Self::Resident => "resident",
            Self::Expert => "expert",
            Self::Gather => "gather",
            Self::Ngram => "ngram",
            Self::Mtp => "mtp",
            Self::Vision => "vision",
        }
    }
}

/// Phân loại theo tên tensor của GGUF Qwen. MTP và vision không vào ngân sách resident.
pub fn classify(name: &str) -> TensorClass {
    let name = name.to_ascii_lowercase();
    if name.contains("per_layer_token_embd") || name.split('.').any(|part| part == "engram") {
        return TensorClass::Ngram;
    }
    if name
        .split('.')
        .any(|part| part == "vision" || part == "visual" || part == "mmproj")
    {
        return TensorClass::Vision;
    }
    if name.starts_with("mtp.") || name.split('.').any(|part| part == "mtp" || part == "nextn") {
        return TensorClass::Mtp;
    }
    if name.contains("shexp") || name.contains("shared_expert") || name.contains("shared.expert") {
        return TensorClass::Resident;
    }
    // Bias của expert (gpt-oss) nhỏ, nằm luôn trong RAM.
    if name.ends_with("_exps.bias") {
        return TensorClass::Resident;
    }
    if name.contains("exps") || name.contains("experts") || name.contains(".expert") {
        return TensorClass::Expert;
    }
    if name.split('.').any(|part| part == "token_embd") {
        return TensorClass::Gather;
    }
    TensorClass::Resident
}

/// Chỉ số lớp trong tên `blk.{n}.*`.
pub fn block_layer(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let end = rest.find(['.', '/'])?;
    rest[..end].parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_qwen_tensor_names() {
        assert_eq!(classify("blk.0.ffn_gate_exps.weight"), TensorClass::Expert);
        assert_eq!(classify("blk.0.ffn_up_exps.weight"), TensorClass::Expert);
        assert_eq!(classify("blk.0.mlp.experts.0.weight"), TensorClass::Expert);
        assert_eq!(
            classify("blk.0.ffn_gate_shexp.weight"),
            TensorClass::Resident
        );
        assert_eq!(
            classify("blk.0.shared_expert.weight"),
            TensorClass::Resident
        );
        assert_eq!(
            classify("blk.2.per_layer_token_embd.weight"),
            TensorClass::Ngram
        );
        assert_eq!(classify("mtp.fc.weight"), TensorClass::Mtp);
        assert_eq!(classify("blk.40.nextn.eh_proj.weight"), TensorClass::Mtp);
        assert_eq!(block_layer("blk.40.ffn_gate_exps.weight"), Some(40));
        assert_eq!(block_layer("blk.0.attn_q.weight"), Some(0));
        assert_eq!(classify("vision.blk.0.attn.weight"), TensorClass::Vision);
        assert_eq!(classify("token_embd.weight"), TensorClass::Gather);
        assert_eq!(classify("output.weight"), TensorClass::Resident);
        assert_eq!(classify("blk.0.attn_q.weight"), TensorClass::Resident);
        assert_eq!(classify("blk.0.ffn_gate_inp.weight"), TensorClass::Resident);
    }
}
