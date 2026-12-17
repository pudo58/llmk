use std::fmt;
use std::io;

use crate::cache::CacheError;
use crate::gguf::GgufError;
use crate::plan::PlanError;

#[derive(Debug)]
pub enum SessionError {
    Io(io::Error),
    Gguf(GgufError),
    Plan(PlanError),
    Cache(CacheError),
    CannotRun {
        shortfall_bytes: u64,
        expert_shortfall_bytes: u64,
    },
    ExpertLayout(String),
    ForwardPending,
}

impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "phiên: {err}"),
            Self::Gguf(err) => write!(f, "phiên: {err}"),
            Self::Plan(err) => write!(f, "phiên: {err}"),
            Self::Cache(err) => write!(f, "phiên: {err}"),
            Self::CannotRun {
                shortfall_bytes,
                expert_shortfall_bytes,
            } => write!(
                f,
                "trần RAM không đủ: thiếu {shortfall_bytes} byte resident, thiếu {expert_shortfall_bytes} byte cho ít nhất một expert"
            ),
            Self::ExpertLayout(msg) => write!(f, "bố cục expert: {msg}"),
            Self::ForwardPending => {
                f.write_str(
                    "forward graph nằm trong llmk_decoder (QwenForwardSession / GreedyDecoder::step_token), không phải Session::step_token",
                )
            }
        }
    }
}

impl std::error::Error for SessionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Gguf(err) => Some(err),
            Self::Plan(err) => Some(err),
            Self::Cache(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for SessionError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<GgufError> for SessionError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<PlanError> for SessionError {
    fn from(err: PlanError) -> Self {
        Self::Plan(err)
    }
}

impl From<CacheError> for SessionError {
    fn from(err: CacheError) -> Self {
        Self::Cache(err)
    }
}
