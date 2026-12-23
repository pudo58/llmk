//! Hằng số của `llmk-core/src/cache`.

/// Phần RAM ngoài dữ liệu của một hàng trong `RowCache`: đầu khối heap (khoảng 16 byte), ô
/// `HashMap` 48 byte và mục `BTreeMap` 24 byte, tính cả chỗ trống của hai bảng.
pub const ROW_OVERHEAD_BYTES: u64 = 128;

/// Đọc trước hàng gather (`session/row_ahead.rs`): số hàng mỗi lần một luồng nhận, đủ nhỏ để cuối
/// đoạn không luồng nào còn ôm nhiều việc.
pub const ROW_AHEAD_CHUNK: usize = 16;
