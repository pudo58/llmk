//! Nhận ra câu trả lời cũ của chính mình trong hội thoại được gửi lại.
//!
//! Bên gọi gửi lại câu trả lời dưới dạng chữ. Mã hoá lại chữ đó có thể ra dãy token khác dãy model đã
//! sinh, và khi đó phải đọc lại cả câu. Chữ giống nhau thì dùng luôn dãy đã sinh.

use llmk_tok::{DecodeOptions, DisplayPolicy, Tokenizer, Utf8Policy};

/// Prompt và câu trả lời của yêu cầu ngay trước.
#[derive(Default)]
pub(super) struct History {
    all: Vec<u32>,
    prompt: usize,
}

impl History {
    pub fn keep(&mut self, all: Vec<u32>, prompt: usize) {
        (self.all, self.prompt) = (all, prompt);
    }

    /// `ids` với câu trả lời cũ thay bằng dãy token đã sinh, khi hai bên cùng một chuỗi chữ. Không
    /// thì trả nguyên `ids`.
    pub fn adopt(&self, tok: &Tokenizer, ids: Vec<u32>) -> Vec<u32> {
        let text = |ids: &[u32]| {
            let options = DecodeOptions {
                display: DisplayPolicy::Keep,
                utf8: Utf8Policy::Strict,
            };
            tok.decode(ids, options).ok()
        };
        let (Some((&end, body)), Some(rest)) = (
            self.all.get(self.prompt..).and_then(<[u32]>::split_last),
            self.all
                .get(..self.prompt)
                .and_then(|prompt| ids.strip_prefix(prompt)),
        ) else {
            return ids;
        };
        // Câu bị dừng giữa chừng không có token kết thúc, để `run_next` tự so.
        let Some(len) = rest
            .iter()
            .position(|&id| id == end)
            .filter(|_| tok.is_end(end))
        else {
            return ids;
        };
        if rest[..len] == *body || text(&rest[..len]).is_none_or(|got| Some(got) != text(body)) {
            return ids;
        }
        let mut out = self.all.clone();
        out.extend_from_slice(&rest[len + 1..]);
        out
    }
}
