use super::*;
use crate::gguf::{GgmlType, OutValue, TensorClass, TensorOut, open, write_gguf};

fn index_of(tag: &str, meta: Vec<(String, OutValue)>) -> GgufIndex {
    let tensors = vec![
        TensorOut {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![4],
            ty: GgmlType::F32,
            data: vec![0; 16],
        },
        TensorOut {
            name: "blk.2.ffn_gate_exps.weight".into(),
            dims: vec![4],
            ty: GgmlType::F32,
            data: vec![0; 16],
        },
    ];
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-spec-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let index = open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    index
}

#[test]
fn fields_follow_the_old_prefix_order_and_mtp_its_own_prefix() {
    let index = index_of(
        "named",
        vec![
            (
                "general.architecture".into(),
                OutValue::Str("qwen35moe".into()),
            ),
            ("qwen35moe.block_count".into(), OutValue::U32(3)),
            ("qwen35moe.nextn_predict_layers".into(), OutValue::U32(1)),
            ("qwen35moe.expert_count".into(), OutValue::U32(4)),
            ("qwen35moe.expert_used_count".into(), OutValue::U32(2)),
            ("llama.block_count".into(), OutValue::U32(9)),
        ],
    );
    let spec = index.spec();
    assert_eq!(spec.arch, Some(Arch::Qwen35Moe));
    // Mỗi trường dò độc lập theo thứ tự tiền tố: `llama.block_count` thắng dù có tên.
    assert_eq!((spec.blocks, spec.nextn), (Some(9), 1));
    assert_eq!((spec.experts, spec.top_k), (Some(4), Some(2)));
    assert_eq!(spec.moe_layers(), Some(8));
    // MTP tính trên tiền tố có MTP: 3 - 1.
    assert_eq!(spec.first_mtp(), Some(2));
    assert_eq!(index.tensors[0].class, TensorClass::Expert);
    assert_eq!(index.tensors[1].class, TensorClass::Mtp);
}

#[test]
fn unnamed_llama_file_has_no_mtp() {
    let index = index_of(
        "unnamed",
        vec![
            ("llama.block_count".into(), OutValue::U32(3)),
            ("llama.nextn_predict_layers".into(), OutValue::U32(1)),
            ("llama.expert_count".into(), OutValue::U32(4)),
        ],
    );
    let spec = index.spec();
    assert_eq!((spec.name.as_deref(), spec.arch), (None, None));
    // llama không có MTP: bỏ qua `nextn_predict_layers`.
    assert_eq!(
        (spec.nextn, spec.moe_layers(), spec.first_mtp()),
        (0, Some(3), None)
    );
    assert_eq!(index.tensors[1].class, TensorClass::Expert);
}

#[test]
fn unknown_arch_keeps_its_name_and_nothing_else() {
    let index = index_of(
        "unknown",
        vec![
            ("general.architecture".into(), OutValue::Str("other".into())),
            ("other.block_count".into(), OutValue::U32(3)),
        ],
    );
    let spec = index.spec();
    assert_eq!(spec.name.as_deref(), Some("other"));
    assert_eq!(
        (spec.arch, spec.blocks, spec.moe_layers()),
        (None, None, None)
    );
}

#[test]
fn mtp_covering_every_block_marks_nothing() {
    let index = index_of(
        "allmtp",
        vec![
            (
                "general.architecture".into(),
                OutValue::Str("qwen4exp".into()),
            ),
            ("qwen4exp.block_count".into(), OutValue::U32(2)),
            ("qwen4exp.nextn_predict_layers".into(), OutValue::U32(2)),
        ],
    );
    let spec = index.spec();
    assert_eq!((spec.moe_layers(), spec.first_mtp()), (None, None));
    assert!(index.tensors.iter().all(|t| t.class == TensorClass::Expert));
}

#[test]
fn mixed_prefixes_are_read_field_by_field() {
    let index = index_of(
        "mixed",
        vec![
            ("llama.block_count".into(), OutValue::U32(1)),
            ("qwen4.expert_count".into(), OutValue::U32(4)),
            ("llama.expert_used_count".into(), OutValue::U32(2)),
        ],
    );
    let spec = index.spec();
    assert_eq!(
        (spec.blocks, spec.experts, spec.top_k),
        (Some(1), Some(4), Some(2))
    );
}

#[test]
fn mtp_needs_nextn_on_the_first_mtp_prefix() {
    let index = index_of(
        "mtpprefix",
        vec![
            ("qwen4exp.block_count".into(), OutValue::U32(3)),
            ("qwen35moe.block_count".into(), OutValue::U32(3)),
            ("qwen35moe.nextn_predict_layers".into(), OutValue::U32(1)),
        ],
    );
    let spec = index.spec();
    // Số lớp MoE vẫn trừ nextn, nhưng `qwen4exp` (tiền tố MTP đầu có block_count) thiếu nextn
    // nên không đánh dấu MTP.
    assert_eq!((spec.moe_layers(), spec.first_mtp()), (Some(2), None));
    assert!(index.tensors.iter().all(|t| t.class == TensorClass::Expert));
}
