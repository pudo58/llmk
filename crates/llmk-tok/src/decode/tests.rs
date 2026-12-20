use super::*;
use crate::tests::{byte_tokens, random, tiny};

fn strict() -> DecodeOptions {
    DecodeOptions {
        utf8: Utf8Policy::Strict,
        ..DecodeOptions::default()
    }
}

fn byte_vocab() -> Tokenizer {
    tiny(
        "qwen4",
        vec![],
        vec![],
        &[("<eos>", 3), ("ệ", 4), ("[PAD]", 5)],
    )
}

#[test]
fn literal_prefixes() {
    let mut next = random(0x89ab_45cd);
    let parts = [
        "ab",
        "xyz",
        " ",
        "\0",
        "\r\n",
        "é",
        "ệ",
        "中",
        "🙂",
        "👩🏽‍💻",
        "e\u{301}",
        "<eos>",
    ];
    for pre in ["qwen4", "qwen35"] {
        let tok = tiny(pre, vec!["ab".into()], vec!["a b".into()], &[("<eos>", 3)]);
        for _ in 0..1000 {
            let text: String = (0..next(48)).map(|_| parts[next(parts.len())]).collect();
            let ids = tok.encode(&text, EncodeOptions::default()).unwrap();
            for options in [strict(), DecodeOptions::default()] {
                let mut stream = tok.stream(options);
                let mut out = String::new();
                let mut bytes = 0;
                for &id in &ids {
                    stream.push(id, &mut out).unwrap();
                    bytes += tok.piece(id).unwrap().len();
                    assert_eq!(out, &text[..text.floor_char_boundary(bytes)]);
                }
                stream.finish(&mut out).unwrap();
                assert_eq!(out, text);
                assert_eq!(tok.decode(&ids, options).unwrap(), out);
            }
        }
    }
}

#[test]
fn every_byte_boundary() {
    let tok = byte_vocab();
    let text = "aéệ🙂👩🏽‍💻\u{10ffff}中";
    let mut stream = tok.stream(strict());
    let mut out = String::new();
    for (i, byte) in text.bytes().enumerate() {
        stream.push(tok.byte_id(byte), &mut out).unwrap();
        assert_eq!(out, &text[..text.floor_char_boundary(i + 1)]);
    }
    stream.finish(&mut out).unwrap();
    assert_eq!(out, text);
}

fn compare(tok: &Tokenizer, ids: &[u32], bytes: &[u8]) {
    let lossy = tok.decode(ids, DecodeOptions::default()).unwrap();
    assert_eq!(lossy, String::from_utf8_lossy(bytes), "{bytes:x?}");
    let result = tok.decode(ids, strict());
    match std::str::from_utf8(bytes) {
        Ok(text) => assert_eq!(result.unwrap(), text),
        Err(err) => assert!(
            matches!(result, Err(TokError::InvalidUtf8 { offset })
            if offset == err.valid_up_to()),
            "{bytes:x?}: {result:?}"
        ),
    }
}

#[test]
fn invalid_sequences() {
    let tok = byte_vocab();
    for bad in [
        &b"\xff"[..],
        b"\xe1\x80x",
        b"\x80",
        b"\xc0\xaf",
        b"\xe0\x80\x80",
        b"\xf0\x80\x80\x80",
        b"\xed\xa0\x80",
        b"\xf4\x90\x80\x80",
        b"\xe1",
        b"\xf0\x9f",
        b"\xf0\x9f\x91",
    ] {
        for suffix in ["", "🙂abc"] {
            let bytes = ["ệ!".as_bytes(), bad, suffix.as_bytes()].concat();
            let ids: Vec<_> = bytes.iter().map(|&b| tok.byte_id(b)).collect();
            compare(&tok, &ids, &bytes);
        }
    }
}

#[test]
fn mixed_pieces_match_std() {
    // Mảnh có thể khép đuôi cũ, chứa lỗi ở giữa và mở đuôi mới.
    let pieces: &[&[u8]] = &[
        b"\xc3",
        b"\xa9\xe1\xbb\x87\xf0\x9f",
        b"\x91\xa9",
        b"ok\xed\xa0\x80x",
        b"\xe1\x80",
        b"\x80\xe1\x80",
        b"a\xff\x80\xe2",
        b"\x82\xac",
        b"\x9f\x99\x82!",
    ];
    let symbols = byte_tokens();
    let extra = pieces
        .iter()
        .filter(|p| p.len() > 1)
        .map(|p| p.iter().map(|&b| symbols[b as usize].as_str()).collect())
        .collect();
    let tok = tiny("qwen4", extra, vec![], &[("<eos>", 3)]);
    let mut next = random(0x56c4_0be1);
    for _ in 0..5000 {
        let mut ids = Vec::new();
        let mut bytes = Vec::new();
        for _ in 0..1 + next(16) {
            let piece = pieces[next(pieces.len())];
            ids.push(tok.whole(piece).unwrap());
            bytes.extend_from_slice(piece);
        }
        compare(&tok, &ids, &bytes);
    }
}

#[test]
fn special_boundaries_and_eos() {
    let tok = byte_vocab();
    for display in [DisplayPolicy::HideSpecial, DisplayPolicy::Keep] {
        let replace = DecodeOptions {
            display,
            ..DecodeOptions::default()
        };
        let strict = DecodeOptions {
            display,
            ..strict()
        };
        for (id, name) in [(256, "<eos>"), (257, "ệ"), (258, "[PAD]")] {
            let shown = if display == DisplayPolicy::Keep {
                name
            } else {
                ""
            };
            let ids = [97, 0xc3, id, 0xa9, 98];
            let mut stream = tok.stream(replace);
            let mut out = String::new();
            for &i in &ids[..3] {
                stream.push(i, &mut out).unwrap();
            }
            assert_eq!(out, format!("a�{shown}"));
            assert_eq!(tok.decode(&ids, replace).unwrap(), format!("a�{shown}�b"));
            let mut stream = tok.stream(strict);
            out.clear();
            stream.push(97, &mut out).unwrap();
            stream.push(0xc3, &mut out).unwrap();
            assert!(matches!(
                stream.push(id, &mut out),
                Err(TokError::InvalidUtf8 { offset: 1 })
            ));
            assert_eq!(out, "a");
            assert_eq!(
                tok.decode(&[97, id, 98], strict).unwrap(),
                format!("a{shown}b")
            );
            assert!(matches!(tok.decode(&[id, 97, 0xff], strict),
                Err(TokError::InvalidUtf8 { offset }) if offset == shown.len() + 1));
        }
    }
}

#[test]
fn finish_once_and_invalid_id() {
    let tok = byte_vocab();
    for options in [strict(), DecodeOptions::default()] {
        let mut stream = tok.stream(options);
        let mut out = String::from("trước ");
        stream.push(0xc3, &mut out).unwrap();
        for bad in [259, u32::MAX] {
            assert!(matches!(stream.push(bad, &mut out), Err(TokError::InvalidId(i)) if i == bad));
            assert_eq!(out, "trước ");
        }
        stream.push(0xa9, &mut out).unwrap();
        assert_eq!(out, "trước é");
        out.clear();
        stream.push(0xe1, &mut out).unwrap();
        let result = stream.finish(&mut out);
        if options.utf8 == Utf8Policy::Strict {
            assert!(matches!(result, Err(TokError::InvalidUtf8 { offset: 2 })));
            assert!(out.is_empty());
        } else {
            result.unwrap();
            assert_eq!(out, "�");
        }
        let before = out.clone();
        stream.finish(&mut out).unwrap();
        assert!(matches!(
            stream.push(97, &mut out),
            Err(TokError::StreamFinished)
        ));
        assert_eq!(out, before);
    }
}
