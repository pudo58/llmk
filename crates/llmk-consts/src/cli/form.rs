//! Ép câu trả lời theo khuôn (`api/form.rs`).

/// Số trường tối đa của một object, theo số bit của tập trường đã viết.
pub const FIELDS_MAX: usize = 128;

/// Số tầng tối đa của văn phạm đang viết dở. Schema tự trỏ sâu hơn mức này thì nhánh đó bị bỏ.
pub const STACK_MAX: usize = 256;

/// Giới hạn chung cho mọi nhánh lúc bắt đầu hoặc khi đọc một byte.
pub const EXPANSION_MAX: usize = 65_536;
pub const STACKS_MAX: usize = 4096;

/// Số byte bắt buộc xem trước mỗi lần, đủ cho lô đoán dài nhất.
pub const AHEAD_BYTES: usize = 96;

/// Số chữ số tối đa của phần nguyên, phần lẻ và số mũ, để model không viết một con số dài vô tận.
pub const DIGITS: [u64; 3] = [18, 17, 3];

/// Số trường và số nút tối đa của một schema.
pub const NODES_MAX: usize = 50_000;

/// Từ khoá của JSON Schema làm đổi hẳn dạng giá trị mà llmk không ép được.
pub const ODD: [&str; 7] = [
    "not",
    "if",
    "patternProperties",
    "prefixItems",
    "dependentSchemas",
    "dependentRequired",
    "propertyNames",
];

/// Bước trong chuỗi JSON, giữ ở `Frame::at`.
pub mod chars {
    pub const PLAIN: u32 = 0;
    pub const ESCAPE: u32 = 1;
    /// Cộng số chữ số hex còn lại.
    pub const HEX: u32 = 2;
    /// Cộng số byte nối tiếp còn lại của một ký tự UTF-8.
    pub const MORE: u32 = 8;
    /// Byte nối tiếp đầu của các ký tự có vùng cấm: `E0`, `ED`, `F0`, `F4`.
    pub const E0: u32 = 16;
    pub const ED: u32 = 17;
    pub const F0: u32 = 18;
    pub const F4: u32 = 19;
}
