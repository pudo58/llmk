//! Bên gọi theo dõi một lượt chạy và biết vì sao nó dừng.

/// Vì sao phần sinh dừng.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Finish {
    /// Đủ `max_new` token.
    #[default]
    MaxNew,
    /// `Watch::token` không nhận thêm, ví dụ sau EOS.
    End,
    /// Hết chỗ trong ctx trước khi đủ `max_new`.
    Ctx,
    /// `Watch::stop` yêu cầu dừng.
    Stopped,
}

use crate::decoder::Mold;

pub struct Watch<'a> {
    /// Hỏi trước mỗi lô prefill và mỗi bước sinh. Trả `true` thì dừng.
    pub stop: &'a dyn Fn() -> bool,
    /// Nhận từng ID mới ngay khi có. Trả `false` thì kết thúc tại đó, ID vừa nhận vẫn nằm
    /// trong kết quả.
    pub token: &'a mut dyn FnMut(u32) -> bool,
    /// Khuôn câu trả lời phải theo.
    pub mold: Option<&'a mut dyn Mold>,
}
