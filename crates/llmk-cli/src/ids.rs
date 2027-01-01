use std::path::Path;

use crate::error::Stop;

pub(crate) fn read_ids(path: &Path) -> Result<Vec<u32>, Stop> {
    parse_ids(&read_text(path)?)
}

/// Đọc file văn bản do shell ghi: bỏ BOM UTF-8, giải UTF-16 có BOM (PowerShell 5.1 ghi `>` như vậy).
pub(crate) fn read_text(path: &Path) -> Result<String, Stop> {
    let fail = |why: String| Stop::Data(format!("{}: {why}", path.display()));
    let bytes = std::fs::read(path).map_err(|err| fail(err.to_string()))?;
    decode_text(bytes).map_err(|why| fail(why.into()))
}

fn decode_text(bytes: Vec<u8>) -> Result<String, &'static str> {
    let wide = |body: &[u8], unit: fn([u8; 2]) -> u16| {
        if !body.len().is_multiple_of(2) {
            return Err(llmk_env::tr!(
                "UTF-16 thiếu byte",
                "UTF-16 is missing a byte"
            ));
        }
        let units: Vec<u16> = body.as_chunks::<2>().0.iter().map(|b| unit(*b)).collect();
        String::from_utf16(&units)
            .map_err(|_| llmk_env::tr!("không phải UTF-16 hợp lệ", "not valid UTF-16"))
    };
    match bytes.as_slice() {
        [0xff, 0xfe, body @ ..] => wide(body, u16::from_le_bytes),
        [0xfe, 0xff, body @ ..] => wide(body, u16::from_be_bytes),
        [0xef, 0xbb, 0xbf, body @ ..] => String::from_utf8(body.to_vec())
            .map_err(|_| llmk_env::tr!("không phải UTF-8", "not UTF-8")),
        _ => String::from_utf8(bytes).map_err(|_| llmk_env::tr!("không phải UTF-8", "not UTF-8")),
    }
}

#[test]
fn shell_encodings_give_the_same_ids() {
    let wide = |bom: [u8; 2], unit: fn(u16) -> [u8; 2]| {
        let body = "17 5\r\n".encode_utf16().flat_map(unit);
        bom.into_iter().chain(body).collect::<Vec<u8>>()
    };
    for bytes in [
        b"17 5\r\n".to_vec(),
        b"\xef\xbb\xbf17 5\r\n".to_vec(),
        wide([0xff, 0xfe], u16::to_le_bytes),
        wide([0xfe, 0xff], u16::to_be_bytes),
    ] {
        assert_eq!(parse_ids(&decode_text(bytes).unwrap()).unwrap(), [17, 5]);
    }
    for bad in [&b"\xff\xfe1"[..], b"1 \xff"] {
        assert!(decode_text(bad.to_vec()).is_err());
    }
}

fn parse_ids(text: &str) -> Result<Vec<u32>, Stop> {
    text.split_whitespace()
        .map(|word| {
            word.parse::<u32>().map_err(|_| {
                Stop::Data(llmk_env::text!(
                    "token id không hợp lệ: {word}",
                    "invalid token ID: {word}"
                ))
            })
        })
        .collect()
}

#[test]
fn parses_whitespace_ids_without_skipping_invalid_tokens() {
    assert_eq!(parse_ids(" 0\t17\r\n5 ").unwrap(), [0, 17, 5]);
    for text in ["1 -1", "2,3", "4294967296"] {
        assert!(parse_ids(text).is_err());
    }
}

pub(crate) fn format_ids(ids: &[u32], separator: &str) -> String {
    ids.iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(separator)
}

#[test]
fn tokenize_line_round_trips() {
    for ids in [&[0, 17, u32::MAX][..], &[]] {
        let line = format!("{}\n", format_ids(ids, " "));
        assert_eq!(parse_ids(&line).unwrap(), ids);
    }
}
