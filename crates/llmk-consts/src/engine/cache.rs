//! Hằng số của `llmk-core/src/cache`.

/// Phần RAM ngoài dữ liệu của một hàng trong `RowCache`: đầu khối heap (khoảng 16 byte), ô
/// `HashMap` 48 byte và mục `BTreeMap` 24 byte, tính cả chỗ trống của hai bảng.
pub const ROW_OVERHEAD_BYTES: u64 = 128;
