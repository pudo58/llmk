//! Ánh xạ nhóm lớp Qwen4 → chỉ số `blk.{N}` trong GGUF (mốc 7).

use llmk_core::GgufIndex;

use crate::moe::{MoeGeom, MoeResidentNames, ggml_gemv_dtype};
pub use llmk_consts::decoder::stack_map::SUBLAYERS_PER_GROUP;

/// Lớp MoE đầu tiên trong nhóm `group` (0..9 khi 40 lớp).
#[inline]
pub fn first_block_in_group(group: u32) -> u32 {
    group.saturating_mul(SUBLAYERS_PER_GROUP)
}

/// `sublayer` 0..3 trong một nhóm → `blk.{N}` tuyệt đối.
#[inline]
pub fn block_index(group: u32, sublayer: u32) -> u32 {
    first_block_in_group(group).saturating_add(sublayer.min(SUBLAYERS_PER_GROUP - 1))
}

#[derive(Clone, Debug)]
pub struct BlkMoeNames {
    pub router: String,
    pub shared_gate: String,
    pub shared_up: String,
    pub shared_down: String,
}

impl BlkMoeNames {
    pub fn layer(layer: u32) -> Self {
        Self {
            router: format!("blk.{layer}.ffn_gate_inp.weight"),
            shared_gate: format!("blk.{layer}.ffn_gate_shexp.weight"),
            shared_up: format!("blk.{layer}.ffn_up_shexp.weight"),
            shared_down: format!("blk.{layer}.ffn_down_shexp.weight"),
        }
    }

    pub fn resident<'a>(&'a self) -> MoeResidentNames<'a> {
        MoeResidentNames {
            router: &self.router,
            shared_gate: &self.shared_gate,
            shared_up: &self.shared_up,
            shared_down: &self.shared_down,
        }
    }
}

/// Có đủ router + shared cho mọi sublayer của nhóm `group`.
pub fn group_has_blk_moe(index: &GgufIndex, group: u32) -> bool {
    for s in 0..SUBLAYERS_PER_GROUP {
        let names = BlkMoeNames::layer(block_index(group, s));
        if !tensor_present(index, &names.router) {
            return false;
        }
    }
    true
}

pub fn model_has_moe_stack(index: &GgufIndex) -> bool {
    tensor_present(index, "blk.0.ffn_gate_inp.weight")
}

fn tensor_present(index: &GgufIndex, name: &str) -> bool {
    index.tensors.iter().any(|t| t.name == name)
}

/// Geometry MoE từ metadata + tensor router lớp 0.
pub fn moe_geom_from_index(index: &GgufIndex, hidden: usize) -> Option<MoeGeom> {
    let num_experts = index
        .meta_u64_any(&["llama.expert_count", "qwen4.expert_count"])
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n > 0)?;
    let top_k = index
        .meta_u64_any(&["llama.expert_used_count", "qwen4.expert_used_count"])
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n > 0)?;
    if !tensor_present(index, "blk.0.ffn_gate_inp.weight") {
        return None;
    }
    let intermediate = index
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ffn_gate_shexp.weight")
        .and_then(|t| t.dims.first())
        .and_then(|d| usize::try_from(*d).ok())
        .filter(|i| *i > 0)?;
    Some(MoeGeom {
        hidden,
        intermediate,
        num_experts,
        top_k,
    })
}

pub fn moe_router_dtype(index: &GgufIndex) -> Option<llmk_cpu::GemvDType> {
    let router = index
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ffn_gate_inp.weight")?;
    ggml_gemv_dtype(router.ty)
}

/// Tensor n-gram chuẩn Qwen: `blk.{L}.per_layer_token_embd.weight`.
pub fn ngram_tensor_for_block(layer: u32) -> String {
    format!("blk.{layer}.per_layer_token_embd.weight")
}

/// Lớp n-gram toàn stack (metadata hoặc mặc định lớp 2 → index 1).
pub fn global_ngram_block(index: &GgufIndex) -> u32 {
    index
        .meta_u64("llmk.block_group.ngram_blk")
        .or_else(|| index.meta_u64("qwen4.ngram_layer"))
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(1)
}

pub fn packed_bg_prefix(group: u32) -> String {
    format!("llmk.bg{group}.")
}

pub fn has_packed_block_group(index: &GgufIndex, group: u32) -> bool {
    let key = format!("{}mix_gates", packed_bg_prefix(group));
    index.tensors.iter().any(|t| t.name == key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmk_core::{GgmlType, OutValue, TensorOut, write_gguf};

    #[test]
    fn maps_ten_groups_to_forty_blocks() {
        assert_eq!(first_block_in_group(0), 0);
        assert_eq!(first_block_in_group(9), 36);
        assert_eq!(block_index(9, 3), 39);
        assert_eq!(block_index(2, 1), 9);
    }

    #[test]
    fn reads_moe_geom_from_meta_and_router() {
        let tensors = vec![
            TensorOut {
                name: "blk.0.ffn_gate_inp.weight".into(),
                dims: vec![8, 16],
                ty: GgmlType::F32,
                data: vec![0; 8 * 16 * 4],
            },
            TensorOut {
                name: "blk.0.ffn_gate_shexp.weight".into(),
                dims: vec![4, 16],
                ty: GgmlType::F32,
                data: vec![0; 4 * 16 * 4],
            },
        ];
        let meta = vec![
            ("llama.expert_count".into(), OutValue::U32(8)),
            ("llama.expert_used_count".into(), OutValue::U32(2)),
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-geom-{}", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = llmk_core::open(&path).unwrap();
        let geom = moe_geom_from_index(&index, 16).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(geom.num_experts, 8);
        assert_eq!(geom.top_k, 2);
        assert_eq!(geom.hidden, 16);
        assert_eq!(geom.intermediate, 4);
    }
}
