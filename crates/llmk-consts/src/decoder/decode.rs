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

/// D5: hậu tố khớp ngắn nhất được phép đoán nhiều token. Khớp 2–3 ID trong văn bản thường
/// hay rẽ sang hướng khác ngay token kế.
pub const VERIFY_MIN_MATCH: usize = 4;

/// D5: số token liên tiếp bộ đoán phải đúng trước khi được đoán trước. Văn bản thường có
/// đoạn chép lại dài 8–15 token rồi rẽ hướng (tên, mã, cụm từ); ngưỡng 16 bỏ qua các đoạn đó
/// và chỉ còn đoạn lặp thật. Ngưỡng 8 làm prompt ít lặp chậm đi 8%, xem docs/D5.md.
pub const VERIFY_MIN_STREAK: usize = 16;

/// D5: hậu tố khớp từ 32 token là model đang chép nguyên một đoạn của context. Khi đó chỉ cần
/// 2 token đúng liên tiếp và đoán luôn đủ độ rộng. Trên 10 chuỗi sinh từ prompt ít lặp luật
/// này không kích hoạt thêm lượt nào; trên prompt lặp nó bỏ được đoạn chờ đầu, xem docs/D5.md.
pub const VERIFY_LONG_MATCH: usize = 32;

pub const VERIFY_LONG_STREAK: usize = 2;
