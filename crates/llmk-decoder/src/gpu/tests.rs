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

/// Card nhỏ dần: FFN của các lớp cuối về RAM trước, rồi tới attention. Đủ chỗ thì giữ cả model.
#[test]
fn layers_leave_the_card_ffn_first() {
    use llmk_consts::decoder::gpu::split::{KV_ROWS, WORK};
    let mib = 1u64 << 20;
    let plan = LayerPlan {
        fixed: 400 * mib,
        layers: vec![[40 * mib, 100 * mib]; 8],
        kv_row: 4096,
        sketch: 100 * mib,
    };
    let kv = 4096 * KV_ROWS;
    let whole = RESERVE + WORK + 500 * mib + 8 * (140 * mib + kv);
    assert!(plan.whole(whole) && !plan.whole(whole - 1));
    // Chia lớp thì mất thêm hai ô khách.
    let base = RESERVE + WORK + 500 * mib + 2 * (140 * mib + kv);
    let attn = 40 * mib + kv;
    let all = base + 8 * attn;
    assert_eq!(plan.home(all + 250 * mib), Some([8, 2]));
    assert_eq!(plan.home(all), Some([8, 0]));
    assert_eq!(plan.home(all - 1), Some([7, 0]));
    assert_eq!(plan.home(base), None);
    assert_eq!(plan.bytes([8, 2]), (400 + 8 * 40 + 200) * mib);
    assert_eq!(layer_part("blk.3.ffn_down.weight"), 1);
    assert_eq!(layer_part("blk.3.attn_output.weight"), 0);
}
