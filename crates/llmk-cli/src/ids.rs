use std::path::Path;

use crate::error::Stop;

pub(crate) fn read_ids(path: &Path) -> Result<Vec<u32>, Stop> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| Stop::Data(format!("{}: {err}", path.display())))?;
    parse_ids(&text)
}

fn parse_ids(text: &str) -> Result<Vec<u32>, Stop> {
    text.split_whitespace()
        .map(|word| {
            word.parse::<u32>()
                .map_err(|_| Stop::Data(format!("token id không hợp lệ: {word}")))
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
