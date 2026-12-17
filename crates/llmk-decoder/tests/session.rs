//! D7: `DecodeSession` trên GGUF toy (CPU): cách ly giữa các yêu cầu và dừng giữa chừng.

use std::cell::Cell;

use llmk_decoder::{DecodeRequest, DecodeSession, ToyGgufSpec, decode, write_toy_decode_gguf};

/// Trả `true` từ lần hỏi thứ `limit + 1`.
fn stop_after(calls: &Cell<u32>, limit: u32) -> impl Fn() -> bool + '_ {
    calls.set(0);
    move || {
        calls.set(calls.get() + 1);
        calls.get() > limit
    }
}

#[test]
fn session_runs_are_isolated_and_can_be_stopped() {
    let dir = std::env::temp_dir().join(format!("llmk-session-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("toy.gguf");
    write_toy_decode_gguf(
        &model,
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
    let (ram, ctx) = (2 << 20, 64);
    let fresh = |ids: &[u32], max_new: u32| {
        decode(DecodeRequest {
            model: &model,
            ids,
            ctx,
            max_new,
            ram_bytes: ram,
            state_bytes: 0,
            use_gpu: false,
        })
        .unwrap()
    };
    let a = [1u32, 2, 3];
    let b = [2u32, 0, 1, 3, 3];
    let want_a = fresh(&a, 8);
    let want_b = fresh(&b, 5);
    assert_eq!(want_a.len(), a.len() + 8);

    let mut session = DecodeSession::open(&model, ram, 0, false).unwrap();
    let never = || false;
    for _ in 0..2 {
        let (got, timing) = session.run(&a, ctx, 8, &never).unwrap();
        assert_eq!(got, want_a);
        assert!(!timing.stopped);
        assert_eq!((timing.prefill_tokens, timing.gen_tokens), (2, 8));
        let (got, _) = session.run(&b, ctx, 5, &never).unwrap();
        assert_eq!(got, want_b);
    }

    // Dừng sau 3 token: nhận đúng tiền tố của kết quả đầy đủ.
    let calls = Cell::new(0);
    let after = |limit: u32| stop_after(&calls, limit);
    // Prompt 3 token nạp 2 token prefill (2 lần hỏi), rồi mỗi token sinh hỏi một lần.
    let (got, timing) = session.run(&a, ctx, 8, &after(2 + 3)).unwrap();
    assert!(timing.stopped);
    assert_eq!(timing.gen_tokens, 3);
    assert_eq!(got, want_a[..a.len() + 3]);
    let (got, _) = session.run(&b, ctx, 5, &never).unwrap();
    assert_eq!(got, want_b, "yêu cầu sau lượt bị dừng");

    // Dừng ngay trong prefill: không sinh token nào, yêu cầu sau vẫn đúng.
    let (got, timing) = session.run(&b, ctx, 5, &after(1)).unwrap();
    assert!(timing.stopped);
    assert_eq!((timing.gen_tokens, got.as_slice()), (0, &b[..]));
    let (got, _) = session.run(&a, ctx, 8, &never).unwrap();
    assert_eq!(got, want_a, "yêu cầu sau lượt dừng trong prefill");

    // Prompt quá `ctx` và prompt rỗng không làm hỏng phiên.
    let long = vec![1u32; ctx as usize + 1];
    assert!(session.run(&long, ctx, 4, &never).is_err());
    assert!(session.run(&[], ctx, 4, &never).unwrap().0.is_empty());
    let (got, _) = session.run(&a, ctx, 8, &never).unwrap();
    assert_eq!(got, want_a);
    let _ = std::fs::remove_dir_all(&dir);
}
