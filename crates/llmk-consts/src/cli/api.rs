//! `llmk api`: cổng và giới hạn của máy chủ HTTP.

use std::time::Duration;

/// Cổng khi không đặt `--port`.
pub const PORT: u16 = 8080;

/// Số kết nối cùng lúc, kể cả yêu cầu đang xếp hàng.
pub const MAX_CONNECTIONS: usize = 32;

/// Dòng đầu và các header của một yêu cầu.
pub const MAX_HEAD: usize = 64 << 10;

pub const MAX_BODY: usize = 16 << 20;

/// Bên gọi im lặng chừng này khi đang gửi yêu cầu, hoặc không chịu nhận câu trả lời, thì đóng kết nối.
pub const SOCKET_TIMEOUT: Duration = Duration::from_secs(30);

/// Trong lúc chưa có chữ mới, cứ chừng này lại xem bên gọi còn đó không.
pub const ALIVE_CHECK: Duration = Duration::from_millis(250);

/// Câu đang gõ không có khoảng trắng nào trong chừng này ký tự cuối (chữ Hán, địa chỉ dài) thì phần đọc
/// trước chỉ chừa lại `AHEAD_LOOSE` ký tự cuối.
pub const AHEAD_WORD: usize = 64;
pub const AHEAD_LOOSE: usize = 16;

/// Đọc trước từ chừng này token thì in một dòng ra cửa sổ lệnh.
pub const AHEAD_REPORT: u32 = 256;

/// Số lớp mảng và object lồng nhau tối đa của JSON.
pub const JSON_DEPTH: usize = 64;

/// Tên máy được chấp nhận trong header `Host`. Trang web lạ trỏ tên miền của nó về 127.0.0.1 thì
/// `Host` là tên miền đó, nên bị từ chối. `host.docker.internal` là tên máy chủ nhìn từ container.
pub const LOCAL_NAMES: &[&str] = &["localhost", "127.0.0.1", "[::1]", "host.docker.internal"];
