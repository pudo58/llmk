/// Bội số căn lề cho offset, độ dài và địa chỉ buffer khi đọc không đệm. 4096 phủ cả ổ
/// sector 512 byte lẫn 4 KiB.
pub const DIRECT_ALIGN: usize = 4096;

/// Phần thừa của một expert xếp theo `session/spread.rs`: tối đa bảy trang căn lề, và bốn số ở cuối.
pub const SPREAD_EXTRA: usize = 8 * DIRECT_ALIGN;
/// Số đầu trong bốn số đó.
pub const SPREAD_MARK: u64 = 0x5bd1_e995_7f4a_7c15;

/// Mỗi lần đọc không đệm tối đa chừng này byte, để buffer căn lề không phình theo tensor.
pub const DIRECT_CHUNK: usize = 5 << 20;

/// Hai đoạn cách nhau tối đa chừng này byte thì đọc chung một lần, bỏ phần hở.
pub const PIECE_GAP: u64 = 64 << 10;

/// Mỗi lần đọc tối đa chừng này byte khi nạp cả khối lúc mở model. Windows đồng bộ page cache ở mỗi
/// lần đọc không đệm nếu file còn được ánh xạ, nên lần đọc phải lớn: đo trên NVMe MSI M450, 4 MiB
/// được 2,6 GB/s, 32 MiB được 3,3 GB/s.
pub const LOAD_CHUNK: usize = 32 << 20;

/// Expert từ cỡ này thì một expert được chia cho `SPLIT_READS` luồng đọc, mỗi luồng một ma trận (tối đa
/// `SPLIT_PIECE` byte khi phải đọc qua buffer riêng), và `SPLIT_TEAMS` expert đọc cùng lúc để ổ luôn có việc chờ.
pub const SPLIT_FROM: usize = 8 << 20;
pub const SPLIT_PIECE: usize = 5 << 20;
pub const SPLIT_READS: usize = 3;
pub const SPLIT_TEAMS: usize = 2;

/// Đọc sớm expert lớn (`session/early.rs`): số luồng đọc, số luồng tối đa được bận với expert mới chỉ đoán, và số
/// buffer lấy từ cache RAM cho chúng.
pub const EARLY_READS: usize = 6;
pub const EARLY_BUSY: usize = 3;
pub const EARLY_SLOTS: usize = 16;

/// `LLMK_LOAD_READ`: số luồng đọc expert lúc mở model, mỗi luồng giữ một buffer `LOAD_CHUNK`. Một
/// luồng chỉ được khoảng 1,3 GB/s, 4 luồng đã chạm trần của ổ, 8 luồng không nhanh hơn.
pub const LOAD_READS: usize = 4;

pub const LOAD_READS_MAX: usize = 16;

/// Số expert kề nhau trong một việc nạp nền. Người đang đợi một expert của cụm phải đợi cả cụm, nhưng
/// cụm nhỏ thì đọc không đệm chậm đi: cụm 32 nạp hết model trong 6,2 giây, cụm 8 mất 7,3 giây.
pub const LOAD_GROUP: usize = 32;

/// Như `LOAD_GROUP`, khi có người đang đợi expert lẻ.
pub const LOAD_GROUP_SPARSE: usize = 8;

/// Số luồng làm việc nền cùng lúc khi có người đang đợi expert lẻ.
pub const LOAD_FAR_SPARSE: usize = 2;

/// Số luồng đọc expert đang có người đợi.
pub const LOAD_NEAR_THREADS: usize = 8;

/// Báo ổ đĩa đứng (`io/pace.rs`).
pub mod pace {
    use std::time::Duration;

    /// Chỉ tính lần đọc từ chừng này byte: lần nhỏ hơn thì độ trễ quyết định, không phải tốc độ.
    pub const LEAST: usize = 1 << 20;

    /// Mỗi cửa sổ đo dài ít nhất chừng này.
    pub const SPAN: Duration = Duration::from_secs(3);

    /// Dưới mức này (byte mỗi giây) là chậm, trên `BACK` là đã hồi. Ổ BIWIN NV7200 lúc đứng còn 60 MB/s; ổ quay đọc
    /// lẻ tẻ cũng cỡ đó, và khi ấy cũng nên báo.
    pub const SLOW: f64 = 100e6;
    pub const BACK: f64 = 400e6;

    /// Nạp trọng số cố định lâu hơn chừng này thì nhắc. Bình thường mất 1–3 giây.
    pub const PATIENCE: Duration = Duration::from_secs(8);
}
