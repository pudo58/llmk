//! Tách văn bản gốc thành các đoạn dùng chung cho cả hai profile.

use llmk_consts::tok::unicode::{LETTER_MARK, NUMBER, WHITE};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    A,
    N,
    W,
    R,
    P,
}
use Class::*;

fn contains(ranges: &[(u32, u32)], code: u32) -> bool {
    let i = ranges.partition_point(|&(_, end)| end < code);
    ranges.get(i).is_some_and(|&(start, _)| start <= code)
}

/// CR và LF thuộc WHITE nhưng cần lớp riêng để chặn tiền tố trước chữ.
fn class_of(c: char) -> Class {
    match c {
        '\r' | '\n' => R,
        'a'..='z' | 'A'..='Z' => A,
        '0'..='9' => N,
        ' ' | '\t' | '\x0b' | '\x0c' => W,
        _ if c.is_ascii() => P,
        _ if contains(LETTER_MARK, c as u32) => A,
        _ if contains(NUMBER, c as u32) => N,
        _ if contains(WHITE, c as u32) => W,
        _ => P,
    }
}

pub(crate) struct Splits<'a> {
    rest: &'a str,
}

/// Mỗi đoạn là một lát không rỗng, lấy theo thứ tự từ trái sang phải.
#[cfg_attr(not(test), allow(dead_code, reason = "Chờ nối vào encode ở patch 4"))]
pub(crate) fn split(text: &str) -> Splits<'_> {
    Splits { rest: text }
}

impl<'a> Iterator for Splits<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let first = self.rest.chars().next()?;
        let end = segment_len(self.rest, first);
        let (part, rest) = self.rest.split_at(end);
        self.rest = rest;
        Some(part)
    }
}

fn run_len(text: &str, class: Class) -> usize {
    text.find(|c| class_of(c) != class).unwrap_or(text.len())
}

fn segment_len(text: &str, first: char) -> usize {
    let head = first.len_utf8();
    let tail = &text[head..];
    // 1. Không cần biên từ sau hậu tố.
    if first == '\'' {
        match tail.as_bytes() {
            [b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D', ..] => return 2,
            [b'r' | b'R' | b'v' | b'V', b'e' | b'E', ..] | [b'l' | b'L', b'l' | b'L', ..] => {
                return 3;
            }
            _ => {}
        }
    }

    // 2. Ngoài chữ và dấu tổ hợp, chỉ W hoặc P được đứng trước dãy A.
    let class = class_of(first);
    if matches!(class, A | W | P) {
        let letters = run_len(tail, A);
        if class == A || letters > 0 {
            return head + letters;
        }
    }
    // 3. Mỗi số chiếm đúng một ký tự.
    if class == N {
        return head;
    }
    // 4. Chỉ space ASCII được đi cùng dãy P.
    if class == P || first == ' ' {
        let punct = run_len(tail, P);
        if class == P || punct > 0 {
            let end = head + punct;
            return end + run_len(&text[end..], R);
        }
    }
    whitespace_len(text)
}

/// Sau nhánh 5 chỉ còn đuôi trắng không có CR/LF. Nhánh 6 chừa tối đa một ký tự.
fn whitespace_len(text: &str) -> usize {
    let mut end = 0;
    let mut last = 0;
    let mut last_break = 0;
    for (i, c) in text.char_indices() {
        match class_of(c) {
            R => last_break = i + c.len_utf8(),
            W => {}
            _ => break,
        }
        last = i;
        end = i + c.len_utf8();
    }
    if last_break > 0 {
        last_break
    } else if end == text.len() || last == 0 {
        end
    } else {
        last
    }
}
