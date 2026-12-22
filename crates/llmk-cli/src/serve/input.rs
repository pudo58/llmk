//! Đọc lệnh từ stdin theo byte: một dòng hỏng chỉ hỏng chính nó.

use std::io::BufRead;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Input {
    Line(String),
    NotUtf8,
    /// Lỗi đọc thật, khác với hết stdin.
    Failed(String),
}

/// Gửi từng dòng không trống cho `send`, tới khi hết stdin, lỗi đọc hoặc `send` trả `false`.
/// BOM UTF-8 ở đầu luồng bị bỏ.
pub(super) fn read_commands(source: &mut dyn BufRead, mut send: impl FnMut(Input) -> bool) {
    let mut first = true;
    loop {
        let mut raw = Vec::new();
        match source.read_until(b'\n', &mut raw) {
            Ok(0) => return,
            Ok(_) => {}
            Err(err) => {
                send(Input::Failed(err.to_string()));
                return;
            }
        }
        if std::mem::take(&mut first) && raw.starts_with("\u{feff}".as_bytes()) {
            raw.drain(..3);
        }
        let input = match String::from_utf8(raw) {
            Ok(line) if line.trim().is_empty() => continue,
            Ok(line) => Input::Line(line),
            Err(_) => Input::NotUtf8,
        };
        if !send(input) {
            return;
        }
    }
}

/// Bỏ đúng một CR, kể cả dòng cuối không có LF.
pub(super) fn command_line(line: &str) -> &str {
    let line = line.strip_suffix('\n').unwrap_or(line);
    line.strip_suffix('\r').unwrap_or(line).trim_start()
}
