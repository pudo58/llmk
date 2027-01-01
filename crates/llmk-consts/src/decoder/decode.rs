/// Số token prompt mỗi lô prefill theo lớp (`LLMK_PREFILL_BATCH`, mặc định
/// `PREFILL_BATCH_DEFAULT`). `0` hoặc `1`: nạp từng token như trước. Bước 2: mặc định cả
/// prompt (tới 4096 token) một lô, nên mỗi expert lên card nhiều nhất một lần mỗi lớp.
pub const PREFILL_BATCH_DEFAULT: usize = 4096;

/// Lô khi đọc prompt dài hơn `2 * LONG_GAP`, lớn trước: cỡ lô, và số byte VRAM phải còn cho llmk ngoài K/V
/// trên card. Mỗi lô phải chép gần hết expert lên card một lượt, nên lô lớn chia được chi phí đó cho nhiều token,
/// nhưng vùng tạm của lô lấy chỗ của expert.
pub const LONG_BATCHES: [(usize, u64); 2] = [(12_288, 5900 << 20), (8192, 4400 << 20)];

/// Số token cuối prompt luôn nạp từng token khi prefill theo lô (`LLMK_PREFILL_TAIL`).
/// Bước 1: mặc định 0; cache card được làm nóng từ tần suất router (`LLMK_PREFILL_WARM`).
pub const PREFILL_TAIL_DEFAULT: usize = 0;

/// Đuôi cũ khi cache RAM quá nhỏ để giữ tập expert của cửa sổ làm nóng (ít hơn nửa số
/// expert, vd. 8 GiB): ở đó đuôi từng token để lại thứ tự LRU RAM tốt hơn cho decode.
pub const PREFILL_TAIL_SMALL_RAM: usize = 128;

/// Nối tiếp hội thoại mà còn chừng này token hay ít hơn thì đọc từng token như lúc viết, thay vì một lô:
/// lô ngắn tốn gần bằng lô dài và đổi expert đang nằm trên card.
pub const STEP_MAX: usize = 32;

/// Số token mỗi lô tiếp sức khi nạp token đã biết: vài token nối tiếp (`STEP_MAX`) và đoạn khuôn bắt buộc.
/// Bằng lượt kiểm rẻ nhất tính trên mỗi token (`VERIFY_AUTO + 1`); lô dài hơn mang theo nhiều expert trượt
/// riêng nên CPU trả lời không kịp, lô 15 token còn chậm hơn đi từng token.
pub const FEW_LOT: usize = 7;

/// Lô ngắn nhất còn lợi rõ so với đi từng token. Trên RTX 4060 một lô tốn khoảng 10 ms cộng 11 ms mỗi
/// token, và dồn khoảng 5 ms chép expert sang bước kế; một bước khoảng 17,5 ms.
pub const FEW_LOT_MIN: usize = 4;

/// Số mốc quay về được của một hội thoại (`Resume::mark_turn`), mỗi mốc giữ một bản trạng thái DeltaNet
/// trong RAM.
pub const TURN_MARKS: usize = 4;

/// Đọc một prompt dài thì đặt thêm một mốc ở ranh giới lô cuối, nếu cách mốc trước từ chừng này token. Hỏi câu
/// khác về cùng tài liệu chỉ phải đọc lại từ đó.
pub const LONG_GAP: usize = 4096;

/// Số cuộc chat đã xong được cất trong RAM, và tổng RAM chúng được dùng. Mỗi cuộc tốn khoảng 130–200 MB, cộng
/// 40–60 KB mỗi token khi ngắn, 11 KB khi dài hơn `long::LONG_MIN`.
pub const SHELF_COUNT: usize = 8;
pub const SHELF_BYTES: usize = 6 << 30;

/// RAM trống của máy ít hơn mức này thì phải trả bớt.
pub const RAM_LOW: u64 = 1536 << 20;

/// Cuộc chat từ chừng này token thì đọc lại mất nửa phút trở lên: máy thiếu RAM thì trả bớt expert trước, chỉ bỏ
/// nó khi RAM trống còn dưới `RAM_DIRE`.
pub const SHELF_DEAR: usize = 32_768;
pub const RAM_DIRE: u64 = 768 << 20;

/// Tài liệu đã đọc được lưu xuống đĩa (`decoder/books.rs`).
pub mod books {
    /// Đầu file, và số phiên bản: đổi cách giữ K/V hay phép tính thì tăng lên để bỏ các file cũ.
    pub const MAGIC: &[u8; 8] = b"LLMKBOOK";
    pub const VERSION: u64 = 1;

    /// Phần đầu cố định của file. Đủ để biết file chứa phần đầu của những prompt nào.
    pub const HEAD: usize = 4096;

    /// Mỗi lần đọc hay ghi tối đa chừng này, có một mã kiểm riêng.
    pub const PIECE: usize = 4 << 20;

    /// Số luồng đọc.
    pub const READERS: usize = 6;

    /// Chỉ lưu tài liệu từ chừng này token, và chỉ mở khi đỡ phải đọc ít nhất `GAIN` token.
    pub const LEAST: usize = 32_768;
    pub const GAIN: usize = 16_384;

    /// Tổng dung lượng các file, và chỗ trống phải để lại trên ổ đĩa.
    pub const MOST: u64 = 16 << 30;
    pub const SPARE: u64 = 5 << 30;

    /// File ghi dở cũ hơn chừng này giây là của một lần chạy đã chết.
    pub const STALE: u64 = 600;
}

/// RAM trống của máy phải còn chừng này sau khi cất.
pub const SHELF_SPARE: u64 = 2 << 30;

/// Phần đầu chung (`system` và khai báo tool) dài từ chừng này token thì đáng đặt mốc riêng, để cuộc chat mới
/// không phải đọc lại.
pub const PREFIX_MIN: usize = 256;

/// Đọc trước được chừng này token kể từ mốc cuối thì đặt mốc mới.
pub const MARK_GAP: usize = 32;

/// D5: số token đoán tối đa mỗi lượt. Lượt 16 token trở lên đi đường dense FP16 của prefill,
/// nên giữ lô dưới ngưỡng đó để lượt kiểm dùng đúng các kernel của decode.
pub const VERIFY_MAX: usize = 14;

/// D5: số token đoán mỗi lượt khi không đặt `LLMK_VERIFY` và card không chứa hết expert. Trên
/// RTX 4060 lượt 7 token rẻ nhất tính trên mỗi token; lượt dài hơn mang theo nhiều expert trượt
/// riêng và mất nhiều hơn khi đoán sai.
pub const VERIFY_AUTO: usize = 6;

/// Số token khuôn đã định sẵn được viết mỗi lượt, để bên gọi còn dừng được giữa chừng.
pub const MUST_MAX: usize = 14;

/// D5: hậu tố khớp ngắn nhất được phép đoán. Khớp ngắn (tên, cụm từ, câu trích) hay rẽ sang hướng
/// khác giữa lượt.
pub const VERIFY_MIN_MATCH: usize = 16;

/// D5: số token liên tiếp bộ đoán phải đúng trước khi được đoán trước. Cùng `VERIFY_MIN_MATCH`,
/// chỉ còn các đoạn model chép nguyên từ context. Chọn bằng mô phỏng trên mười câu trả lời thật
/// với chi phí lượt đo được.
pub const VERIFY_MIN_STREAK: usize = 12;
