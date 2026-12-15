use super::*;
use llmk_core::{OutValue, TensorOut, open, write_gguf};

#[test]
fn vram_layout_counts_raw_experts_and_skips_gather() {
    let f32s = |n: usize| vec![0u8; n * 4];
    let meta = vec![
        ("llama.block_count".into(), OutValue::U32(1)),
        ("llama.expert_count".into(), OutValue::U32(2)),
    ];
    let tensors = vec![
        TensorOut {
            name: "output.weight".into(),
            dims: vec![4, 2],
            ty: GgmlType::F32,
            data: f32s(8),
        },
        TensorOut {
            name: "blk.0.attn_norm.weight".into(),
            dims: vec![4],
            ty: GgmlType::F32,
            data: f32s(4),
        },
        TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![4, 2],
            ty: GgmlType::F32,
            data: f32s(8),
        },
        TensorOut {
            name: "blk.0.ffn_gate_exps.weight".into(),
            dims: vec![4, 2, 2],
            ty: GgmlType::F32,
            data: f32s(16),
        },
        TensorOut {
            name: "blk.0.ffn_up_exps.weight".into(),
            dims: vec![4, 2, 2],
            ty: GgmlType::F32,
            data: f32s(16),
        },
        TensorOut {
            name: "blk.0.ffn_down_exps.weight".into(),
            dims: vec![2, 4, 2],
            ty: GgmlType::F32,
            data: f32s(16),
        },
    ];
    let bytes = write_gguf(&meta, &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-vram-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let index = open(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let layout = vram_layout(&index).unwrap();
    assert_eq!(layout.pinned, 32);
    assert_eq!(layout.slot, 96);
    assert_eq!(layout.count, 2);

    let tight = report_from("cpu".into(), RESERVE + 8, RESERVE + 8, &layout);
    assert!(!tight.pinned_fits());
    assert_eq!(tight.ngram_cache_bytes, 0);

    let wide = report_from("cpu".into(), RESERVE + 128, RESERVE + 128, &layout);
    assert!(wide.pinned_fits());
    assert_eq!(wide.mode, ExpertMode::Lru);
    assert_eq!(wide.slots, 1);
    assert_eq!(wide.ngram_cache_bytes, 0);
}
