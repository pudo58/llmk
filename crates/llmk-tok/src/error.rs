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
            Self::Missing(key) => llmk_env::put!(f, "thiếu khoá {key}", "missing key {key}"),
            Self::Unsupported(key) => llmk_env::put!(
                f,
                "chưa hỗ trợ giá trị của {key}",
                "value of {key} is not supported yet"
            ),
            Self::Chat(detail) => f.write_str(detail),
            Self::MissingChatToken(name) => llmk_env::put!(
                f,
                "thiếu token chat {name:?} hoặc sai loại",
                "chat token {name:?} is missing or has the wrong type"
            ),
            Self::Data { key, index, detail } => write!(f, "{key}[{index}]: {detail}"),
            Self::InvalidId(id) => {
                llmk_env::put!(f, "ID {id} ngoài vocab", "ID {id} is outside the vocab")
            }
            Self::InvalidUtf8 { offset } => llmk_env::put!(
                f,
                "UTF-8 lỗi ở byte {offset}",
                "invalid UTF-8 at byte {offset}"
            ),
            Self::StreamFinished => llmk_env::put!(
                f,
                "luồng giải mã đã đóng",
                "decode stream is already closed"
            ),
            Self::TooManyIds { limit } => llmk_env::put!(
                f,
                "vượt giới hạn {limit} ID",
                "exceeds the limit of {limit} IDs"
            ),
            Self::Capacity => llmk_env::put!(
                f,
                "không đủ bộ nhớ cho tokenizer",
                "not enough memory for the tokenizer"
            ),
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
