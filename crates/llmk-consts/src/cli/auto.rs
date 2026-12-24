//! Giá trị dùng khi người dùng bỏ trống cờ.

/// `run` với văn bản: dừng sớm ở EOS nên đây chỉ là chặn trên.
pub const NEW_TEXT: u32 = 1024;

/// `run --chat`: phần suy nghĩ cũng tính vào số token.
pub const NEW_CHAT: u32 = 4096;

/// File ID và `bench`, `tune` luôn sinh đủ số token.
pub const NEW_FIXED: u32 = 128;

/// Ngữ cảnh của `serve`, nơi chưa biết trước prompt.
pub const SERVE_CTX: u32 = 8192;

/// Ngữ cảnh của `serve` khi chạy bằng card và RAM vẫn nạp hết model ở mức này.
pub const SERVE_WIDE: u32 = 32_768;

/// Ngữ cảnh tự chọn làm tròn lên bội này.
pub const CTX_STEP: u32 = 256;
