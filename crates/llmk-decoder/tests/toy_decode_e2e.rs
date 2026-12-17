//! E2E decode: embed-only vs block group nạp từ GGUF.

use llmk_decoder::{GreedyDecoder, ToyGgufSpec, write_toy_decode_gguf};

#[test]
fn decoder_autoloads_block_group_from_gguf() {
    let path = std::env::temp_dir().join(format!("llmk-toy-bg-{}.gguf", std::process::id()));
    write_toy_decode_gguf(
        &path,
        ToyGgufSpec {
            hidden: 4,
            vocab: 4,
            with_block_group: true,
            block_count: 4,
            with_blk_moe: false,
            moe_layers: 0,
        },
    )
    .unwrap();
    let dec = GreedyDecoder::open(&path, 512 * 1024, 0).unwrap();
    assert!(dec.has_block_group());
    assert_eq!(dec.config().num_groups, 1);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn embed_only_model_skips_block_group_runner() {
    let plain = std::env::temp_dir().join(format!("llmk-toy-plain-{}.gguf", std::process::id()));
    write_toy_decode_gguf(
        &plain,
        ToyGgufSpec {
            hidden: 4,
            vocab: 4,
            with_block_group: false,
            block_count: 0,
            with_blk_moe: false,
            moe_layers: 0,
        },
    )
    .unwrap();
    let dec = GreedyDecoder::open(&plain, 512 * 1024, 0).unwrap();
    let _ = std::fs::remove_file(&plain);
    assert!(!dec.has_block_group());
}
