use std::time::Duration;

/// Dưới mức này một GEMV ở lại luồng gọi. 128 vẫn chia các chiếu HC 260 hàng.
pub const MIN_ROWS: usize = 128;

/// Worker quay chờ job mới chừng này trước khi ngủ trên Condvar. Decode gọi GEMV liên tục,
/// đánh thức qua Condvar tốn hàng chục µs mỗi job, nhiều hơn cả một GEMV nhỏ.
pub const SPIN: Duration = Duration::from_millis(2);

/// Byte trọng số tối thiểu để chia GEMV cho pool, và tối thiểu cho mỗi phần.
pub const MIN_SPLIT_BYTES: usize = 32 * 1024;

pub const MIN_CHUNK_BYTES: usize = 8 * 1024;

/// Số phần trên mỗi worker. Nhân P và E chạy khác tốc độ; phần nhỏ hơn để luồng nhanh lấy thêm.
pub const CHUNKS_PER_WORKER: usize = 4;
