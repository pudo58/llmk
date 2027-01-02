use super::*;
use llmk_core::{GgmlType, TensorOut, write_gguf};

fn toy_identity_gguf(path: &std::path::Path) {
    let mut emb = vec![0u8; 64];
    let mut out_w = vec![0u8; 64];
    for t in 0..4usize {
        let one = 1f32.to_le_bytes();
        emb[t * 16 + t * 4..t * 16 + t * 4 + 4].copy_from_slice(&one);
        out_w[t * 16 + t * 4..t * 16 + t * 4 + 4].copy_from_slice(&one);
    }
    let tensors = vec![
        TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![4, 4],
            ty: GgmlType::F32,
            data: emb,
        },
        TensorOut {
            name: "output.weight".into(),
            dims: vec![4, 4],
            ty: GgmlType::F32,
            data: out_w,
        },
    ];
    let bytes = write_gguf(&[], &tensors).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn gate_resets_and_dumps_each_forced_history() {
    let dir = std::env::temp_dir().join(format!("llmk-gate-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let model = dir.join("toy.gguf");
    toy_identity_gguf(&model);
    let mut session = DecodeSession::open(&model, 65536, 0, false).unwrap();
    let first = dir.join("0");
    assert!(
        session
            .run_gate(&[1, 4], 3, 2, &[2, 3], &first, false)
            .is_err()
    );
    assert!(!first.exists());
    assert!(!session.used);
    let failure = with_new_dump(&first, |mut file| {
        use std::io::Write;
        file.write_all(&[42]).unwrap();
        Err::<(), _>(DecoderError::Layout("lỗi giữa lượt".into()).into())
    });
    assert!(failure.is_err());
    assert!(!first.exists());
    assert!(
        session
            .run_gate(&[1], 3, 2, &[2, 4], &first, false)
            .is_err()
    );
    assert!(!first.exists());
    for (i, (prompt, forced)) in [([1, 2], [3, 0]), ([0, 3], [1, 2]), ([1, 2], [3, 0])]
        .into_iter()
        .enumerate()
    {
        let path = dir.join(i.to_string());
        let (ids, timing) = session
            .run_gate(&prompt, 3, 2, &forced, &path, i == 1)
            .unwrap();
        assert_eq!(ids, [prompt, forced].concat());
        assert_eq!((timing.prefill_tokens, timing.gen_tokens), (1, 2));
        assert_eq!(session.dec.tokens_seen(), 3);
        let mut fresh = GreedyDecoder::open(&model, 65536, 0).unwrap();
        fresh.step_token(prompt[0], false).unwrap();
        let expected: Vec<u8> = [prompt[1], forced[0]]
            .into_iter()
            .flat_map(|id| fresh.next_logits(id).unwrap())
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(std::fs::read(&path).unwrap(), expected);
        assert!(
            session
                .run_gate(&prompt, 3, 2, &forced, &path, false)
                .is_err()
        );
        assert_eq!(std::fs::read(&path).unwrap(), expected);
        std::fs::remove_file(path).unwrap();
    }
    drop(session);
    std::fs::remove_file(model).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn synthetic_end_respects_both_limits() {
    struct Closed(bool);
    impl crate::decoder::Mold for Closed {
        fn binds(&self) -> bool {
            false
        }
        fn allows(&self, _: u32) -> bool {
            true
        }
        fn take(&mut self, _: u32) {
            self.0 = true;
        }
        fn must(&self, _: usize) -> Vec<u32> {
            Vec::new()
        }
        fn end(&self) -> Option<u32> {
            self.0.then_some(3)
        }
    }
    let path = std::env::temp_dir().join(format!("llmk-end-{}.gguf", std::process::id()));
    toy_identity_gguf(&path);
    let mut session = DecodeSession::open(&path, 65536, 0, false).unwrap();
    std::fs::remove_file(&path).unwrap();
    for (ctx, limit, expected) in [(4, 1, &[1][..]), (1, 4, &[1]), (4, 2, &[1, 3])] {
        let mut seen = Vec::new();
        let watch = Watch {
            stop: &|| false,
            token: &mut |id| {
                seen.push(id);
                true
            },
            mold: Some(&mut Closed(false)),
        };
        let (ids, timing) = session.run(&[1], ctx, limit, watch).unwrap();
        assert_eq!(seen, expected);
        assert_eq!(&ids[1..], expected);
        assert_eq!(timing.gen_tokens as usize, expected.len());
        assert_eq!(timing.finish, Finish::End);
    }
}

#[test]
fn greedy_decode_appends_tokens() {
    let path = std::env::temp_dir().join(format!("llmk-decode-greedy-{}.gguf", std::process::id()));
    toy_identity_gguf(&path);
    let out = decode(DecodeRequest {
        model: &path,
        ids: &[1],
        ctx: 128,
        max_new: 2,
        ram_bytes: 64 * 1024,
        state_bytes: 0,
        use_gpu: false,
        wait_load: false,
    })
    .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(out.len(), 3);
    assert_eq!(out[0], 1);
    assert_eq!(out[1], 1);
    assert_eq!(out[2], 1);
}

#[test]
fn decode_respects_ram_budget_from_request() {
    let tensors = vec![
        TensorOut {
            name: "token_embd.weight".into(),
            dims: vec![4, 4],
            ty: GgmlType::F32,
            data: vec![0; 64],
        },
        TensorOut {
            name: "output.weight".into(),
            dims: vec![1000, 4],
            ty: GgmlType::F32,
            data: vec![0; 16_000],
        },
    ];
    let bytes = write_gguf(&[], &tensors).unwrap();
    let path = std::env::temp_dir().join(format!("llmk-decode-ram-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let err = decode(DecodeRequest {
        model: &path,
        ids: &[0],
        ctx: 64,
        max_new: 1,
        ram_bytes: 1000,
        state_bytes: 0,
        use_gpu: false,
        wait_load: false,
    })
    .unwrap_err();
    let _ = std::fs::remove_file(&path);
    match err {
        DecodeError::Decoder(DecoderError::Session(llmk_core::SessionError::CannotRun {
            ..
        })) => {}
        other => panic!("kỳ vọng CannotRun, gặp {other}"),
    }
}
