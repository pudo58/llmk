//! Tách đoạn của `gpt-4o` (gpt-oss): như Llama 3, nhưng chữ hoa mở một đoạn mới sau chữ thường, và hậu tố `'s`,
//! `'re`... dính vào chữ đứng trước.

use super::*;
use llmk_consts::tok::unicode::{LETTER_BOTH, LETTER_TITLE};

/// Chữ đứng được ở phần đầu (hoa) và phần sau (thường) của một đoạn. Chữ không phân hoa thường và dấu tổ hợp
/// đứng được ở cả hai.
fn sides(c: char) -> (bool, bool) {
    match class_of(c, true) {
        A if c.is_ascii() => (c.is_ascii_uppercase(), c.is_ascii_lowercase()),
        A => {
            let code = c as u32;
            if contains(LETTER_BOTH, code) || contains(MARK, code) {
                (true, true)
            } else if c.is_uppercase() || contains(LETTER_TITLE, code) {
                (true, false)
            } else if c.is_lowercase() {
                (false, true)
            } else {
                (true, true)
            }
        }
        _ => (false, false),
    }
}

/// Độ dài phần chữ ở đầu `text`: chữ hoa rồi chữ thường, có thể thiếu một trong hai.
fn word(text: &str) -> usize {
    let run = |text: &str, side: fn((bool, bool)) -> bool| {
        text.find(|c| !side(sides(c))).unwrap_or(text.len())
    };
    let upper = run(text, |s| s.0);
    let lower = run(&text[upper..], |s| s.1);
    if lower > 0 {
        return upper + lower;
    }
    // Phần sau cần ít nhất một chữ: lùi về chữ cuối đứng được ở cả hai phần.
    let back = text[..upper]
        .char_indices()
        .rev()
        .find(|&(_, c)| sides(c).1);
    back.map_or(upper, |(at, c)| at + c.len_utf8())
}

fn suffix(text: &str) -> usize {
    let bytes = text.as_bytes();
    if bytes.first() != Some(&b'\'') {
        return 0;
    }
    match bytes[1..] {
        [b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D', ..] => 2,
        [b'r' | b'R' | b'v' | b'V', b'e' | b'E', ..] | [b'l' | b'L', b'l' | b'L', ..] => 3,
        _ => 0,
    }
}

pub(super) fn segment_len(text: &str, first: char) -> usize {
    let head = first.len_utf8();
    let class = class_of(first, false);
    // Một ký tự lạ (kể cả dấu tổ hợp) được đứng trước phần chữ.
    let letters = match class {
        W | P => word(&text[head..]),
        _ => 0,
    };
    let end = if letters > 0 {
        head + letters
    } else {
        word(text)
    };
    if end > 0 {
        return end + suffix(&text[end..]);
    }
    match class {
        N => {
            let digits = text.chars().take(3);
            return digits
                .take_while(|&c| class_of(c, false) == N)
                .map(char::len_utf8)
                .sum();
        }
        P | W if class == P || first == ' ' => {
            let from = if class == P { 0 } else { head };
            let end = from + run_len(&text[from..], P, false);
            if end > from {
                let more = text[end..].find(|c| !matches!(c, '\r' | '\n' | '/'));
                return more.map_or(text.len(), |more| end + more);
            }
        }
        _ => {}
    }
    whitespace_len(text)
}

#[cfg(test)]
mod tests {
    use super::super::split;

    /// Đáp án lấy từ biểu thức gốc của `o200k_base`, chạy bằng thư viện `regex` của Python.
    #[test]
    fn splits_match_the_original_expression() {
        for (text, want) in [
            (
                "HTMLParser getHTTPResponse",
                &["HTMLParser", " get", "HTTPResponse"][..],
            ),
            (
                "iPhone's DON'T we'll",
                &["i", "Phone's", " DON'T", " we'll"],
            ),
            (
                "Tôi ĐANG học ĐạiHọc",
                &["Tôi", " ĐANG", " học", " Đại", "Học"],
            ),
            ("1234567 3.14", &["123", "456", "7", " ", "3", ".", "14"]),
            ("a/b//\n\n  c", &["a", "/b", "//\n\n", " ", " c"]),
            ("中文ABC字", &["中文ABC字"]),
            (
                "x = {\r\n\t'k': 1}",
                &["x", " =", " {\r\n", "\t", "'k", "':", " ", "1", "}"],
            ),
            ("ªAºB ʰC", &["ªAº", "B", " ʰ", "C"]),
        ] {
            let got: Vec<_> = split(text, false).cased(true).collect();
            assert_eq!(got, want, "{text}");
        }
    }
}
