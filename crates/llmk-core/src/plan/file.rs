use crate::gguf::{GgufIndex, TensorClass};

use super::decide::{MemoryNeed, decide};
use super::error::PlanError;
use super::perf::{gathered_bytes, support_bytes};
use llmk_consts::engine::plan::file::{NGRAM_ROWS, TOKEN_ROWS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertUnit {
    PerTensor,
    PerExpert,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilePlan {
    pub decision: super::decide::Decision,
    pub unit: ExpertUnit,
    pub expert_read_if_all_miss: Option<u64>,
    /// Hàng embedding và hàng n-gram đọc từ SSD mỗi token. Không chiếm slot expert.
    pub row_bytes_per_token: u64,
    /// Byte lõi phải đọc mỗi token: resident + hàng đã chọn + expert đã chọn. Phần còn lại của bảng không có trong giá.
    pub support_bytes_per_token: Option<u64>,
    pub pinned_bytes: u64,
    pub expert_pool_bytes: u64,
}

pub fn plan_file(index: &GgufIndex, ram: u64, state_bytes: u64) -> Result<FilePlan, PlanError> {
    let mut pinned = state_bytes;
    let mut expert_bytes = 0u64;
    let mut expert_tensors = 0u64;
    let mut ngram_bytes = 0u64;
    let mut row_bytes_per_token = 0u64;
    for tensor in &index.tensors {
        match tensor.class {
            TensorClass::Resident => {
                pinned = pinned
                    .checked_add(tensor.nbytes)
                    .ok_or(PlanError::Overflow)?
            }
            TensorClass::Expert => {
                expert_bytes = expert_bytes
                    .checked_add(tensor.nbytes)
                    .ok_or(PlanError::Overflow)?;
                expert_tensors += 1;
            }
            TensorClass::Gather => {
                row_bytes_per_token = row_bytes_per_token
                    .checked_add(row_traffic(
                        tensor.nbytes,
                        tensor.dims.last().copied(),
                        TOKEN_ROWS,
                    ))
                    .ok_or(PlanError::Overflow)?;
            }
            TensorClass::Ngram => {
                ngram_bytes = ngram_bytes
                    .checked_add(tensor.nbytes)
                    .ok_or(PlanError::Overflow)?;
                row_bytes_per_token = row_bytes_per_token
                    .checked_add(row_traffic(
                        tensor.nbytes,
                        tensor.dims.last().copied(),
                        NGRAM_ROWS,
                    ))
                    .ok_or(PlanError::Overflow)?;
            }
            TensorClass::Mtp | TensorClass::Vision => {}
        }
    }
    let layers = moe_layer_count(index);
    let experts = index.meta_u64_any(&[
        "llama.expert_count",
        "qwen4.expert_count",
        "qwen4exp.expert_count",
        "qwen35moe.expert_count",
    ]);
    let top_k = index.meta_u64_any(&[
        "llama.expert_used_count",
        "qwen4.expert_used_count",
        "qwen4exp.expert_used_count",
        "qwen35moe.expert_used_count",
    ]);
    let mut expert_count = expert_tensors;
    let mut unit = ExpertUnit::PerTensor;
    let mut max_expert_bytes = 0u64;
    let mut expert_read_if_all_miss = None;
    if let (Some(layers), Some(experts)) = (layers, experts)
        && let Some(layout) = expert_layout(index, layers, experts, expert_bytes)
    {
        expert_count = layout.count;
        unit = ExpertUnit::PerExpert;
        max_expert_bytes = layout.max_one;
        if let Some(top_k) = top_k {
            expert_read_if_all_miss = top_k.checked_mul(layout.sum_one);
        }
    }
    let decision = decide(
        &MemoryNeed {
            pinned_bytes: pinned,
            expert_bytes,
            expert_count,
            ngram_bytes,
            max_expert_bytes,
        },
        ram,
    )?;
    let hot_weights = pinned.checked_sub(state_bytes).ok_or(PlanError::Overflow)?;
    let support_bytes_per_token = match expert_read_if_all_miss {
        Some(selected) => support_bytes(hot_weights, row_bytes_per_token, selected),
        None if expert_bytes == 0 => support_bytes(hot_weights, row_bytes_per_token, 0),
        None => None,
    };
    Ok(FilePlan {
        decision,
        unit,
        expert_read_if_all_miss,
        row_bytes_per_token,
        support_bytes_per_token,
        pinned_bytes: pinned,
        expert_pool_bytes: expert_bytes,
    })
}

/// Số lớp MoE. Với `qwen4exp` và `qwen35moe` thì trừ các lớp MTP cuối.
pub(crate) fn moe_layer_count(index: &GgufIndex) -> Option<u64> {
    let layers = index.meta_u64_any(&[
        "llama.block_count",
        "qwen4.block_count",
        "qwen4exp.block_count",
        "qwen35moe.block_count",
    ])?;
    let nextn = index
        .meta_u64_any(&[
            "qwen4exp.nextn_predict_layers",
            "qwen35moe.nextn_predict_layers",
        ])
        .unwrap_or(0);
    layers.checked_sub(nextn).filter(|n| *n > 0)
}

struct ExpertLayout {
    count: u64,
    /// Tổng byte một expert, cộng mọi lớp.
    sum_one: u64,
    max_one: u64,
}

/// Mỗi lớp một kích thước expert. `down` Q4_K và Q6_K không cùng số byte.
fn expert_layout(
    index: &GgufIndex,
    layers: u64,
    experts: u64,
    expert_bytes: u64,
) -> Option<ExpertLayout> {
    if layers == 0 || experts == 0 {
        return None;
    }
    let mut sizes: Vec<(u32, u64)> = Vec::new();
    for tensor in &index.tensors {
        if tensor.class != TensorClass::Expert {
            continue;
        }
        let layer = crate::gguf::block_layer(&tensor.name)?;
        if !tensor.nbytes.is_multiple_of(experts) {
            return None;
        }
        let part = tensor.nbytes / experts;
        if let Some(slot) = sizes.iter_mut().find(|(id, _)| *id == layer) {
            slot.1 = slot.1.checked_add(part)?;
        } else {
            sizes.push((layer, part));
        }
    }
    if sizes.len() as u64 != layers {
        return None;
    }
    let sum_one = sizes
        .iter()
        .try_fold(0u64, |sum, (_, n)| sum.checked_add(*n))?;
    let max_one = sizes.iter().map(|(_, n)| *n).max()?;
    let counted = sum_one.checked_mul(experts)?;
    if counted != expert_bytes || max_one == 0 {
        return None;
    }
    Some(ExpertLayout {
        count: layers.checked_mul(experts)?,
        sum_one,
        max_one,
    })
}

fn row_traffic(nbytes: u64, axis_len: Option<u64>, rows: u64) -> u64 {
    gathered_bytes(nbytes, axis_len.unwrap_or(1), rows).unwrap_or(nbytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgmlType, OutValue, TensorOut, open, write_gguf};
    use crate::plan::decide::ExpertMode;

    #[test]
    fn file_plan_counts_routed_experts_from_metadata() {
        let expert = vec![0u8; 800];
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(2)),
            ("llama.expert_count".into(), OutValue::U32(4)),
            ("llama.expert_used_count".into(), OutValue::U32(1)),
        ];
        let tensors = vec![
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![10],
                ty: GgmlType::F32,
                data: vec![0; 40],
            },
            TensorOut {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![200],
                ty: GgmlType::F32,
                data: expert.clone(),
            },
            TensorOut {
                name: "blk.1.ffn_gate_exps.weight".into(),
                dims: vec![200],
                ty: GgmlType::F32,
                data: expert,
            },
            TensorOut {
                name: "blk.2.per_layer_token_embd.weight".into(),
                dims: vec![4],
                ty: GgmlType::F32,
                data: vec![0; 16],
            },
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-plan-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let plan = plan_file(&index, 540, 0).unwrap();
        assert_eq!(plan.unit, ExpertUnit::PerExpert);
        assert_eq!(plan.decision.mode, ExpertMode::Lru);
        assert_eq!(plan.decision.slots, 2);
        assert_eq!(plan.expert_read_if_all_miss, Some(400));
        assert_eq!(plan.row_bytes_per_token, 4 + 16);
        assert_eq!(plan.support_bytes_per_token, Some(4 + 16 + 400));
    }

    #[test]
    fn embedding_table_does_not_take_an_expert_slot() {
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(2)),
            ("llama.expert_count".into(), OutValue::U32(4)),
            ("llama.expert_used_count".into(), OutValue::U32(1)),
        ];
        let expert = vec![0u8; 800];
        let tensors = vec![
            TensorOut {
                name: "blk.0.attn_q.weight".into(),
                dims: vec![25],
                ty: GgmlType::F32,
                data: vec![0; 100],
            },
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![2, 25],
                ty: GgmlType::F32,
                data: vec![0; 200],
            },
            TensorOut {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![200],
                ty: GgmlType::F32,
                data: expert.clone(),
            },
            TensorOut {
                name: "blk.1.ffn_gate_exps.weight".into(),
                dims: vec![200],
                ty: GgmlType::F32,
                data: expert,
            },
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path =
            std::env::temp_dir().join(format!("llmk-plan-gather-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let plan = plan_file(&index, 300, 0).unwrap();
        assert_eq!(plan.decision.slots, 1);
        assert!(plan.decision.can_run());
        assert_eq!(plan.row_bytes_per_token, 8);
        assert_eq!(plan.support_bytes_per_token, Some(100 + 8 + 400));
    }
}
