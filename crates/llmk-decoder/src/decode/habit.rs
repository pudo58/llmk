//! Nhớ thói quen dùng expert của phiên và lưu cạnh model (`exp/habit.rs`).

use super::*;
use crate::exp::habit;

/// File thói quen của phiên, và nội dung mới chưa ghi.
pub(super) struct HabitFile {
    path: std::path::PathBuf,
    fresh: Option<Vec<u8>>,
}

impl Drop for HabitFile {
    fn drop(&mut self) {
        habit::end();
    }
}

impl DecodeSession {
    /// Từ đây nhớ expert của mỗi loại câu hỏi trong `path`. File hỏng hay của model khác thì nhớ lại từ đầu.
    /// Không làm gì khi card chứa cả model, khi chạy CPU, hoặc ở chế độ tất định.
    pub fn learn(&mut self, path: &Path) {
        if llmk_env::DETERMINISTIC.on() || !self.dec.runtime.prefers_drafts(&self.dec.model) {
            return;
        }
        let Some((layers, experts)) = self.dec.model.moe_shape() else {
            return;
        };
        let old = std::fs::read(path).ok();
        if !habit::begin(layers, experts, old.as_deref()) {
            llmk_env::say!(
                "llmk: {} không dùng được, nhớ lại từ đầu",
                "llmk: {} cannot be used, learning again from scratch",
                path.display()
            );
        }
        self.habit = Some(HabitFile {
            path: path.into(),
            fresh: None,
        });
    }

    /// Ghi điều vừa học xuống file. Gọi sau khi đã trả lời xong. Không ghi được thì thôi nhớ.
    pub fn save_habit(&mut self) {
        let Some(file) = &mut self.habit else {
            return;
        };
        let Some(fresh) = file.fresh.take() else {
            return;
        };
        // Ghi file tạm rồi đổi tên: tắt máy giữa chừng không làm hỏng file cũ.
        let mut part = file.path.clone().into_os_string();
        part.push(".part");
        let done = std::fs::write(&part, fresh).and_then(|()| std::fs::rename(&part, &file.path));
        if let Err(err) = done {
            llmk_env::say!(
                "llmk: không ghi được {} ({err})",
                "llmk: cannot write {} ({err})",
                file.path.display()
            );
            self.habit = None;
        }
    }

    /// Yêu cầu vừa sinh xong `tokens` token.
    pub(super) fn note_answer(&mut self, tokens: u32) {
        if let Some(file) = &mut self.habit
            && let Some(fresh) = habit::answered(tokens)
        {
            file.fresh = Some(fresh);
        }
    }
}
