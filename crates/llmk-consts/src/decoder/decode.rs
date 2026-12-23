/// Số token prompt mỗi lô prefill theo lớp (`LLMK_PREFILL_BATCH`, mặc định
/// `PREFILL_BATCH_DEFAULT`). `0` hoặc `1`: nạp từng token như trước. Bước 2: mặc định cả
/// prompt (tới 4096 token) một lô, nên mỗi expert lên card nhiều nhất một lần mỗi lớp.
pub const PREFILL_BATCH_DEFAULT: usize = 4096;

/// Số token cuối prompt luôn nạp từng token khi prefill theo lô (`LLMK_PREFILL_TAIL`).
/// Bước 1: mặc định 0; cache card được làm nóng từ tần suất router (`LLMK_PREFILL_WARM`).
pub const PREFILL_TAIL_DEFAULT: usize = 0;

/// Đuôi cũ khi cache RAM quá nhỏ để giữ tập expert của cửa sổ làm nóng (ít hơn nửa số
/// expert, vd. 8 GiB): ở đó đuôi từng token để lại thứ tự LRU RAM tốt hơn cho decode.
pub const PREFILL_TAIL_SMALL_RAM: usize = 128;

/// D5: số token đoán tối đa mỗi lượt. Lượt 16 token trở lên đi đường dense FP16 của prefill,
/// nên giữ lô dưới ngưỡng đó để lượt kiểm dùng đúng các kernel của decode.
pub const VERIFY_MAX: usize = 14;

/// D5: số token đoán mỗi lượt khi không đặt `LLMK_VERIFY` và card không chứa hết expert. Trên
/// RTX 4060 lượt 7 token rẻ nhất tính trên mỗi token; lượt dài hơn mang theo nhiều expert trượt
/// riêng và mất nhiều hơn khi đoán sai, xem docs/D5.md.
pub const VERIFY_AUTO: usize = 6;

/// D5: hậu tố khớp ngắn nhất được phép đoán. Khớp ngắn (tên, cụm từ, câu trích) hay rẽ sang hướng
/// khác giữa lượt.
pub const VERIFY_MIN_MATCH: usize = 16;

/// D5: số token liên tiếp bộ đoán phải đúng trước khi được đoán trước. Cùng `VERIFY_MIN_MATCH`,
/// chỉ còn các đoạn model chép nguyên từ context. Chọn bằng mô phỏng trên mười câu trả lời thật
/// với chi phí lượt đo được, xem docs/D5.md.
pub const VERIFY_MIN_STREAK: usize = 12;
