use super::*;

/// Chọn loại token được nhận trực tiếp theo tên trong văn bản.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecialPolicy {
    /// Mọi chữ đều là văn bản thường.
    #[default]
    Literal,
    /// Chỉ nhận loại 4.
    User,
    /// Nhận loại 3 và 4.
    All,
}

/// Tên là UTF-8 nguyên vẹn nên cả hai đầu của kết quả đều ở biên ký tự.
pub(super) fn find(tok: &Tokenizer, text: &str, policy: SpecialPolicy) -> Option<(usize, u32)> {
    if policy == SpecialPolicy::Literal {
        return None;
    }
    for (pos, byte) in text.bytes().enumerate() {
        for &id in &tok.specials[byte as usize] {
            if (policy == SpecialPolicy::All || tok.types[id as usize] == USER_DEFINED)
                && text.as_bytes()[pos..].starts_with(tok.bytes(id))
            {
                return Some((pos, id));
            }
        }
    }
    None
}
