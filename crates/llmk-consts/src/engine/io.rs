/// Bội số căn lề cho offset, độ dài và địa chỉ buffer khi đọc không đệm. 4096 phủ cả ổ
/// sector 512 byte lẫn 4 KiB.
pub const DIRECT_ALIGN: usize = 4096;

/// Mỗi lần đọc không đệm tối đa chừng này byte, để buffer căn lề không phình theo tensor.
pub const DIRECT_CHUNK: usize = 4 << 20;
