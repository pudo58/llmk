//! Stack mốc 7: block group + MoE `blk.N` qua Session.

use llmk_decoder::{DecodeRequest, GreedyDecoder, ToyGgufSpec, decode, write_toy_decode_gguf};

#[test]
fn block_group_with_blk_moe_decodes() {
    let path = std::env::temp_dir().join(format!("llmk-stack-moe-{}.gguf", std::process::id()));
    write_toy_decode_gguf(
        &path,
        ToyGgufSpec {
            hidden: 4,
            vocab: 4,
            with_block_group: true,
            block_count: 4,
            with_blk_moe: true,
            moe_layers: 4,
        },
    )
    .unwrap();
    let dec = GreedyDecoder::open(&path, 2 * 1024 * 1024, 0).unwrap();
    assert!(dec.has_block_group());
    assert_eq!(dec.config().num_groups, 1);
    let ids = [1u32];
    let out = decode(DecodeRequest {
        model: &path,
        ids: &ids,
        ctx: 64,
        max_new: 2,
        ram_bytes: 2 * 1024 * 1024,
        state_bytes: 0,
        use_gpu: false,
        wait_load: false,
    })
    .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(out.len(), 3);
}

#[test]
fn forty_blocks_yields_ten_group_loops() {
    let path = std::env::temp_dir().join(format!("llmk-40blk-{}.gguf", std::process::id()));
    write_toy_decode_gguf(
        &path,
        ToyGgufSpec {
            hidden: 4,
            vocab: 4,
            with_block_group: true,
            block_count: 40,
            with_blk_moe: false,
            moe_layers: 0,
        },
    )
    .unwrap();
    let dec = GreedyDecoder::open(&path, 512 * 1024, 0).unwrap();
    assert_eq!(dec.config().block_count, 40);
    assert_eq!(dec.config().num_groups, 10);
    let _ = std::fs::remove_file(&path);
}
