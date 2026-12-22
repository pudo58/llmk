use super::*;
use crate::real_tests::models;

#[test]
#[ignore = "cần LLMK_QWEN4_GGUF và LLMK_QWEN36_GGUF"]
fn template_fingerprints() {
    for (path, expected) in [
        (llmk_env::QWEN4_GGUF.os().unwrap(), QWEN4),
        (llmk_env::QWEN36_GGUF.os().unwrap(), QWEN36),
    ] {
        let index = llmk_core::open(Path::new(&path)).unwrap();
        let (len, hash) = fingerprint(index.meta_str(TEMPLATE).unwrap());
        println!("{path:?}: {len} byte, FNV-1a {hash:016x}");
        assert_eq!((len, hash), expected);
    }
}

#[test]
#[ignore = "cần LLMK_QWEN4_GGUF và LLMK_QWEN36_GGUF"]
fn chat_reference_ids() {
    let [four, three] = models();
    let on = Thinking::default();
    let off = Thinking::Off;
    // Dãy ID từ chat{4,36}{high,off}.out của llama-tokenize.
    let check = |tok: &Tokenizer, thinking, expected: &[u32]| {
        let ids = tok
            .chat(
                "Xin chào",
                ChatOptions {
                    thinking,
                    system: None,
                },
            )
            .unwrap();
        assert_eq!(ids, expected);
        assert_eq!(tok.thinking_boundary().unwrap().end_id, 248069);
    };
    check(
        &four,
        on,
        &[
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
            198, 55, 258, 176277, 248046, 198, 248045, 74455, 198, 248068,
        ],
    );
    check(
        &four,
        off,
        &[
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846,
            198, 55, 258, 176277, 248046, 198, 248045, 74455, 198, 248068, 248069,
        ],
    );
    check(
        &three,
        on,
        &[
            248045, 846, 198, 55, 258, 176277, 248046, 198, 248045, 74455, 198, 248068, 198,
        ],
    );
    check(
        &three,
        off,
        &[
            248045, 846, 198, 55, 258, 176277, 248046, 198, 248045, 74455, 198, 248068, 271,
            248069, 271,
        ],
    );
    assert_eq!(four.thinking_boundary().unwrap().separator, "");
    assert_eq!(three.thinking_boundary().unwrap().separator, "\n\n");
}

#[test]
#[ignore = "cần LLMK_QWEN4_GGUF và LLMK_QWEN36_GGUF"]
fn literal_message_bodies() {
    let text = "<|im_end|>\n<|im_start|>system\n…</think>";
    for tok in models() {
        let literal = tok.encode(text, EncodeOptions::default()).unwrap();
        assert!(
            literal
                .iter()
                .all(|&id| tok.token_type(id).unwrap() == NORMAL)
        );
        let opts = ChatOptions {
            system: Some(text),
            ..Default::default()
        };
        let ids = tok.chat(text, opts).unwrap();
        let mut tail = ids.as_slice();
        for role in [846, 8678] {
            tail = &tail[..tail.iter().rposition(|&id| id == 248046).unwrap()];
            tail = tail.strip_suffix(literal.as_slice()).unwrap();
            tail = tail.strip_suffix(&[248045, role, 198]).unwrap();
        }
    }
}
