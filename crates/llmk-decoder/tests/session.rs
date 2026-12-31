//! D7: `DecodeSession` trên GGUF toy (CPU): cách ly giữa các yêu cầu và dừng giữa chừng.

use std::cell::Cell;

use llmk_decoder::{
    DecodeError, DecodeRequest, DecodeSession, DecodeTiming, Finish, ToyGgufSpec, Watch, decode,
    write_toy_decode_gguf,
};

/// Trả `true` từ lần hỏi thứ `limit + 1`.
fn stop_after(calls: &Cell<u32>, limit: u32) -> impl Fn() -> bool + '_ {
    calls.set(0);
    move || {
        calls.set(calls.get() + 1);
        calls.get() > limit
    }
}

fn run(
    session: &mut DecodeSession,
    ids: &[u32],
    ctx: u32,
    max_new: u32,
    stop: &dyn Fn() -> bool,
) -> Result<(Vec<u32>, DecodeTiming), DecodeError> {
    let token = &mut |_| true;
    session.run(
        ids,
        ctx,
        max_new,
        Watch {
            stop,
            token,
            mold: None,
        },
    )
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
            wait_load: false,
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
        let (got, timing) = run(&mut session, &a, ctx, 8, &never).unwrap();
        assert_eq!(got, want_a);
        assert_eq!(timing.finish, Finish::MaxNew);
        assert_eq!((timing.prefill_tokens, timing.gen_tokens), (2, 8));
        let (got, _) = run(&mut session, &b, ctx, 5, &never).unwrap();
        assert_eq!(got, want_b);
    }

    // Dừng sau 3 token: nhận đúng tiền tố của kết quả đầy đủ.
    let calls = Cell::new(0);
    let after = |limit: u32| stop_after(&calls, limit);
    // Prompt 3 token nạp 2 token prefill (2 lần hỏi), rồi mỗi token sinh hỏi một lần.
    let (got, timing) = run(&mut session, &a, ctx, 8, &after(2 + 3)).unwrap();
    assert_eq!(timing.finish, Finish::Stopped);
    assert_eq!(timing.gen_tokens, 3);
    assert_eq!(got, want_a[..a.len() + 3]);
    let (got, _) = run(&mut session, &b, ctx, 5, &never).unwrap();
    assert_eq!(got, want_b, "yêu cầu sau lượt bị dừng");

    // Dừng ngay trong prefill: không sinh token nào, yêu cầu sau vẫn đúng.
    let (got, timing) = run(&mut session, &b, ctx, 5, &after(1)).unwrap();
    assert_eq!(timing.finish, Finish::Stopped);
    assert_eq!((timing.gen_tokens, got.as_slice()), (0, &b[..]));
    let (got, _) = run(&mut session, &a, ctx, 8, &never).unwrap();
    assert_eq!(got, want_a, "yêu cầu sau lượt dừng trong prefill");

    // Bên gọi không nhận thêm sau token thứ 3: token đó vẫn nằm trong kết quả.
    let mut seen = Vec::new();
    let mut token = |id| {
        seen.push(id);
        seen.len() < 3
    };
    let watch = Watch {
        stop: &never,
        token: &mut token,
        mold: None,
    };
    let (got, timing) = session.run(&a, ctx, 8, watch).unwrap();
    assert_eq!((timing.finish, timing.gen_tokens), (Finish::End, 3));
    assert_eq!(got, want_a[..a.len() + 3]);
    assert_eq!(seen, want_a[a.len()..a.len() + 3]);

    // Hết ctx trước khi đủ max_new: báo riêng, không lẫn với chạy đủ.
    let (got, timing) = run(&mut session, &a, 6, 8, &never).unwrap();
    assert_eq!((timing.finish, timing.gen_tokens), (Finish::Ctx, 4));
    assert_eq!(got, want_a[..a.len() + 4]);
    let (_, timing) = run(&mut session, &a, 6, 4, &never).unwrap();
    assert_eq!(timing.finish, Finish::MaxNew);

    // Prompt quá `ctx` và prompt rỗng không làm hỏng phiên.
    let long = vec![1u32; ctx as usize + 1];
    assert!(run(&mut session, &long, ctx, 4, &never).is_err());
    assert!(run(&mut session, &[], ctx, 4, &never).unwrap().0.is_empty());
    let (got, _) = run(&mut session, &a, ctx, 8, &never).unwrap();
    assert_eq!(got, want_a);
    let _ = std::fs::remove_dir_all(&dir);
}
