//! `QwenForwardSession::step_token` khớp `decode()` trên toy.

use llmk_decoder::{DecodeRequest, QwenForwardSession, ToyGgufSpec, decode, write_toy_decode_gguf};

#[test]
fn forward_session_matches_decode_helper() {
    let path = std::env::temp_dir().join(format!("llmk-fwd-sess-{}.gguf", std::process::id()));
    write_toy_decode_gguf(
        &path,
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
    let via_decode = decode(DecodeRequest {
        model: &path,
        ids: &[1, 2],
        ctx: 64,
        max_new: 2,
        ram_bytes: 128 * 1024,
        state_bytes: 0,
        use_gpu: false,
        wait_load: false,
    })
    .unwrap();

    let mut sess = QwenForwardSession::open(&path, 128 * 1024, 0, 64).expect("open");
    sess.feed_prompt(1).unwrap();
    let t1 = sess.generate_one(2).unwrap();
    let t2 = sess.generate_one(t1).unwrap();
    let manual = vec![1, 2, t1, t2];
    let _ = std::fs::remove_file(&path);
    assert_eq!(manual, via_decode);
}
