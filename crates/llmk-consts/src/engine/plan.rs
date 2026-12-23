/// Tự chọn trần RAM (`llmk_core::pick_ram`).
pub mod auto {
    use super::bytes::{GIB, MIB};

    /// Chỗ cho cache hàng n-gram ngoài phần nạp hết.
    pub const ROW_CACHE: u64 = 256 * MIB;

    pub const STEP: u64 = GIB;

    /// Để lại cho hệ điều hành `total / KEEP_PART`, chặn trong `KEEP_MIN..=KEEP_MAX`.
    pub const KEEP_PART: u64 = 8;
    pub const KEEP_MIN: u64 = GIB;
    pub const KEEP_MAX: u64 = 4 * GIB;

    /// Windows: phần RAM của ứng dụng khác mà llmk chấp nhận để hệ điều hành đẩy ra đĩa.
    pub const RECLAIM_PART: u64 = 8;

    /// LRU để trống chừng này so với RAM còn trống lúc chọn.
    pub const HEADROOM: u64 = GIB;
}

pub mod bytes {
    pub const GIB: u64 = 1 << 30;

    pub const MIB: u64 = 1 << 20;

    pub const KIB: u64 = 1 << 10;
}

pub mod estimate {
    pub const NANOS_PER_SEC: u128 = 1_000_000_000;
}

pub mod file {
    pub const TOKEN_ROWS: u64 = 1;

    pub const NGRAM_ROWS: u64 = 16;
}

pub mod perf {
    pub const NANOS: u128 = 1_000_000_000;
}
