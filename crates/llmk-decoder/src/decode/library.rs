//! Tài liệu dài đã đọc của phiên, lưu trên đĩa (`decoder/books.rs`).

use super::*;
use crate::decoder::{Books, Swap};

impl DecodeSession {
    /// Từ đây lưu tài liệu dài đã đọc vào `dir`, và mở lại khi gặp cùng tài liệu. Không làm gì ở chế độ tất
    /// định hay khi chạy CPU.
    pub fn keep_books(&mut self, dir: &Path, model: &Path) {
        if llmk_env::DETERMINISTIC.on() || !self.use_gpu {
            return;
        }
        match Books::open(dir, model) {
            Ok(books) => self.books = Some(books),
            Err(err) => llmk_env::say!(
                "llmk: không dùng được {} ({err})",
                "llmk: cannot use {} ({err})",
                dir.display()
            ),
        }
    }

    /// Đợi tài liệu đang ghi dở xuống đĩa.
    pub fn finish_books(&mut self) {
        if let Some(books) = &mut self.books {
            books.finish();
        }
    }

    /// Chuỗi trong decoder vừa trả lời xong.
    pub(super) fn store_book(&mut self) {
        if let Some(books) = &mut self.books {
            self.dec.store(books);
        }
    }

    pub(super) fn fetch_book(&mut self, prompt: &[u32]) -> Result<(), DecodeError> {
        if let Some(books) = &mut self.books {
            self.dec.fetch(books, prompt)?;
        }
        Ok(())
    }
}
