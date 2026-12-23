/// Bội số căn lề cho offset, độ dài và địa chỉ buffer khi đọc không đệm. 4096 phủ cả ổ
/// sector 512 byte lẫn 4 KiB.
pub const DIRECT_ALIGN: usize = 4096;

/// Mỗi lần đọc không đệm tối đa chừng này byte, để buffer căn lề không phình theo tensor.
pub const DIRECT_CHUNK: usize = 4 << 20;

/// Hai đoạn cách nhau tối đa chừng này byte thì đọc chung một lần, bỏ phần hở.
pub const PIECE_GAP: u64 = 64 << 10;

/// Mỗi lần đọc tối đa chừng này byte khi nạp cả khối lúc mở model. Windows đồng bộ page cache ở mỗi
/// lần đọc không đệm nếu file còn được ánh xạ, nên lần đọc phải lớn: đo trên NVMe MSI M450, 4 MiB
/// được 2,6 GB/s, 32 MiB được 3,3 GB/s.
pub const LOAD_CHUNK: usize = 32 << 20;

/// `LLMK_LOAD_READ`: số luồng đọc expert lúc mở model, mỗi luồng giữ một buffer `LOAD_CHUNK`. Một
/// luồng chỉ được khoảng 1,3 GB/s, 4 luồng đã chạm trần của ổ, 8 luồng không nhanh hơn.
pub const LOAD_READS: usize = 4;

pub const LOAD_READS_MAX: usize = 16;

/// Số lớp nạp cùng lúc, mỗi lớp dùng một phần `LOAD_READS`.
pub const LOAD_LANES: usize = 2;
