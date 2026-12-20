use llmk_core::GgufError;
use std::collections::TryReserveError;
use std::fmt;

#[derive(Debug)]
pub enum TokError {
    Gguf(GgufError),
    Missing(&'static str),
    Unsupported(&'static str),
    Chat(&'static str),
    MissingChatToken(&'static str),
    Data {
        key: &'static str,
        index: usize,
        detail: &'static str,
    },
    InvalidId(u32),
    /// Vị trí từ 0 trong dãy byte sau khi áp dụng chính sách hiển thị.
    InvalidUtf8 {
        offset: usize,
    },
    StreamFinished,
    TooManyIds {
        limit: usize,
    },
    Capacity,
}

impl From<GgufError> for TokError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<TryReserveError> for TokError {
    fn from(_: TryReserveError) -> Self {
        Self::Capacity
    }
}

impl fmt::Display for TokError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => err.fmt(f),
            Self::Missing(key) => write!(f, "thiếu khoá {key}"),
            Self::Unsupported(key) => write!(f, "chưa hỗ trợ giá trị của {key}"),
            Self::Chat(detail) => f.write_str(detail),
            Self::MissingChatToken(name) => write!(f, "thiếu token chat {name:?} hoặc sai loại"),
            Self::Data { key, index, detail } => write!(f, "{key}[{index}]: {detail}"),
            Self::InvalidId(id) => write!(f, "ID {id} ngoài vocab"),
            Self::InvalidUtf8 { offset } => write!(f, "UTF-8 lỗi ở byte {offset}"),
            Self::StreamFinished => write!(f, "luồng giải mã đã đóng"),
            Self::TooManyIds { limit } => write!(f, "vượt giới hạn {limit} ID"),
            Self::Capacity => write!(f, "không đủ bộ nhớ cho tokenizer"),
        }
    }
}

impl std::error::Error for TokError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Gguf(err) => Some(err),
            _ => None,
        }
    }
}
