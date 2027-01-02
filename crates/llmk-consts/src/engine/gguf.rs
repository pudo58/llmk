pub mod read {
    pub const MAX_DIMS: usize = 16;

    pub const MAX_STRING: u64 = 16 * 1024 * 1024;

    pub const MAX_ARRAY: u64 = 50_000_000;

    /// Tổng số phần tử mảng được duyệt trong toàn bộ metadata của một file.
    pub const MAX_META_ELEMS: u64 = 100_000_000;

    pub const MAX_META_DEPTH: u32 = 8;

    pub const MAX_TENSORS: u64 = 1_000_000;

    pub const MAX_KV: u64 = 1_000_000;

    /// Giữ payload mảng số tới mức này. Bảng token lớn hơn thì chỉ còn độ dài.
    pub const MAX_KEPT_ARRAY_BYTES: u64 = 4 * 1024 * 1024;

    /// Tổng byte mảng chuỗi giữ trong một lần mở, kể cả tiền tố độ dài.
    pub const MAX_KEPT_STRING_BYTES: u64 = 32 * 1024 * 1024;

    /// Tổng byte giữ lại cho khoá, tên tensor, chuỗi và mảng trong một file.
    pub const MAX_META_BYTES: u64 = 64 * 1024 * 1024;
}

pub const MAGIC: u32 = 0x4655_4747;

pub const VERSION: u32 = 3;
