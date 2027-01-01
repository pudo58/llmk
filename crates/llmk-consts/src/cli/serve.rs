//! Lệnh và đầu dòng trả lời của serve.

use std::time::Duration;

/// Không có yêu cầu nào trong chừng này thì `serve` ghim RAM của model đã nạp xong.
pub const SETTLE_IDLE: Duration = Duration::from_millis(500);

pub const GEN: &str = "gen";
/// Như `gen`, nhưng không đọc lại phần đầu trùng với yêu cầu `next` trước.
pub const NEXT: &str = "next";
pub const TEXT: &str = "text";
pub const CHAT: &str = "chat";
pub const STOP: &str = "stop";
pub const QUIT: &str = "quit";

pub const READY: &str = "ready";
pub const OK: &str = "ok";
pub const STOPPED: &str = "stopped";
/// Hết ctx trước khi đủ MAX_NEW.
pub const FULL: &str = "full";
pub const OK_TEXT: &str = "ok-text";
pub const STOPPED_TEXT: &str = "stopped-text";
pub const FULL_TEXT: &str = "full-text";

/// Lúc rảnh, bao lâu xem lại ứng dụng khác có cần VRAM không.
pub const SHARE_IDLE: Duration = Duration::from_millis(500);
