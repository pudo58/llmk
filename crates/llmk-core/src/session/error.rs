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
            Self::Io(err) => llmk_env::put!(f, "phiên: {err}", "session: {err}"),
            Self::Gguf(err) => llmk_env::put!(f, "phiên: {err}", "session: {err}"),
            Self::Plan(err) => llmk_env::put!(f, "phiên: {err}", "session: {err}"),
            Self::Cache(err) => llmk_env::put!(f, "phiên: {err}", "session: {err}"),
            Self::CannotRun {
                shortfall_bytes,
                expert_shortfall_bytes,
            } => llmk_env::put!(
                f,
                "trần RAM không đủ: thiếu {shortfall_bytes} byte resident, thiếu {expert_shortfall_bytes} byte cho ít nhất một expert", "RAM budget is not enough: short {shortfall_bytes} resident bytes, short {expert_shortfall_bytes} bytes for at least one expert"
            ),
            Self::ExpertLayout(msg) => llmk_env::put!(f, "bố cục expert: {msg}", "expert layout: {msg}"),
            Self::ForwardPending => {
                f.write_str(
                    llmk_env::tr!("forward graph nằm trong llmk_decoder (QwenForwardSession / GreedyDecoder::step_token), không phải Session::step_token", "the forward graph lives in llmk_decoder (QwenForwardSession / GreedyDecoder::step_token), not Session::step_token"),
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
