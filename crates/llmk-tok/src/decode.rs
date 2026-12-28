use super::*;

#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Utf8Policy {
    /// Báo vị trí byte đầu của đoạn lỗi.
    Strict,
    /// Thay từng đoạn lỗi như String::from_utf8_lossy trong mỗi vùng nội dung.
    Replace,
}

/// Mặc định dành cho hiển thị, ẩn token đặc biệt và thay lỗi bằng U+FFFD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeOptions {
    pub display: DisplayPolicy,
    pub utf8: Utf8Policy,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            display: DisplayPolicy::HideSpecial,
            utf8: Utf8Policy::Replace,
        }
    }
}

impl Tokenizer {
    /// Giải cả dãy theo quy tắc của [`StreamDecoder`], không dừng ở EOS.
    pub fn decode(&self, ids: &[u32], options: DecodeOptions) -> Result<String, TokError> {
        let mut stream = self.stream(options);
        let mut out = String::new();
        for &id in ids {
            stream.push(id, &mut out)?;
        }
        stream.finish(&mut out)?;
        Ok(out)
    }

    /// Tạo luồng mới cho mỗi lượt sinh. Nơi gọi quyết định lúc dừng.
    pub fn stream(&self, options: DecodeOptions) -> StreamDecoder<'_> {
        StreamDecoder {
            tok: self,
            options,
            tail: [0; 4],
            len: 0,
            offset: 0,
            finished: false,
        }
    }
}

/// Token loại 3, 4 và 5 (kể cả EOS) luôn tạo biên nội dung. Xử lý đuôi
/// như ở `finish` trước khi ẩn token hoặc nối nguyên tên với `Keep`.
/// Hai phần ký tự ở hai phía của biên không thể ghép với nhau.
pub struct StreamDecoder<'a> {
    tok: &'a Tokenizer,
    options: DecodeOptions,
    tail: [u8; 4],
    len: usize,
    // Số byte đầu vào đã xử lý, chưa tính đuôi và không tính tên bị ẩn.
    offset: usize,
    finished: bool,
}

impl StreamDecoder<'_> {
    /// Chỉ nối ký tự hoàn chỉnh. InvalidId giữ nguyên luồng. Lỗi khác
    /// đóng luồng và giữ phần đã xuất. Sau khi đóng, push báo StreamFinished.
    pub fn push(&mut self, id: u32, out: &mut String) -> Result<(), TokError> {
        if self.finished {
            return Err(TokError::StreamFinished);
        }
        let kind = self.tok.token_type(id)?;
        let result = self.push_piece(kind, self.tok.bytes(id), out);
        if result.is_err() {
            self.finished = true;
        }
        result
    }

    /// Xử lý đuôi và đóng luồng đúng một lần, kể cả khi Strict báo lỗi.
    pub fn finish(&mut self, out: &mut String) -> Result<(), TokError> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        self.boundary(out)
    }

    fn boundary(&mut self, out: &mut String) -> Result<(), TokError> {
        if self.len != 0 {
            self.invalid(self.len, out)?;
            self.len = 0;
        }
        Ok(())
    }

    fn invalid(&mut self, len: usize, out: &mut String) -> Result<(), TokError> {
        if self.options.utf8 == Utf8Policy::Strict {
            return Err(TokError::InvalidUtf8 {
                offset: self.offset,
            });
        }
        append(out, "�")?;
        self.offset += len;
        Ok(())
    }

    fn push_piece(&mut self, kind: u8, mut bytes: &[u8], out: &mut String) -> Result<(), TokError> {
        if !matches!(kind, NORMAL | BYTE) {
            self.boundary(out)?;
            if self.options.display == DisplayPolicy::HideSpecial {
                return Ok(());
            }
        }

        // Bốn byte đủ để quyết định ký tự đầu. Phần còn lại trong
        // bốn byte này có thể đã bắt đầu một ký tự dở khác.
        while self.len != 0 && !bytes.is_empty() {
            let mut buf = self.tail;
            let n = bytes.len().min(buf.len() - self.len);
            let end = self.len + n;
            buf[self.len..end].copy_from_slice(&bytes[..n]);
            self.len = 0;
            self.consume(&buf[..end], out)?;
            bytes = &bytes[n..];
        }
        self.consume(bytes, out)
    }

    fn consume(&mut self, mut bytes: &[u8], out: &mut String) -> Result<(), TokError> {
        while !bytes.is_empty() {
            let err = match std::str::from_utf8(bytes) {
                Ok(text) => {
                    append(out, text)?;
                    self.offset += bytes.len();
                    return Ok(());
                }
                Err(err) => err,
            };
            let (valid, rest) = bytes.split_at(err.valid_up_to());
            append(out, std::str::from_utf8(valid).unwrap())?;
            self.offset += valid.len();
            let Some(n) = err.error_len() else {
                self.tail[..rest.len()].copy_from_slice(rest);
                self.len = rest.len();
                break;
            };
            self.invalid(n, out)?;
            bytes = &rest[n..];
        }
        Ok(())
    }
}

fn append(out: &mut String, text: &str) -> Result<(), TokError> {
    out.try_reserve(text.len())?;
    out.push_str(text);
    Ok(())
}
