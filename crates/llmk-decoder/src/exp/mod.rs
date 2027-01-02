//! Forward Qwen4-35B-A3B (`general.architecture = qwen4exp`), Qwen3.5/3.6 MoE (`qwen35moe`),
//! Qwen3 MoE (`qwen3moe`), và model FFN thường (`qwen3`, `llama`).
//! Bản thu nhỏ `llmk.block_group` giữ nguyên ở các module bên ngoài.

mod attn;
mod config;
mod copy_plan;
mod deltanet;
mod ffn;
mod forward;
pub(crate) mod habit;
mod hc;
mod long;
pub(crate) mod math;
mod path_stats;
mod plan;
mod ple;
mod rope;
mod state;
mod tensor;
mod weights;

pub(crate) use config::dense_kv_row;
pub use config::runtime_state_bytes;
#[cfg(test)]
pub(crate) use deltanet::gdn;
pub(crate) use ffn::{RouteTrace, card_keeps, moe_layers_take};
#[cfg(test)]
pub(crate) use forward::relay_state;
pub(crate) use forward::{
    ExpModel, ExpSequence, LongSteps, RamView, TurnMark, TurnSteps, Volume, moe_shape,
    profile_drain, relay_cost, relay_late, warm_experts,
};
#[cfg(test)]
pub(crate) use math::sigmoid;

use std::fmt;

use llmk_core::SessionError;
use llmk_cpu::GemvError;

use crate::norm::NormError;

#[derive(Debug)]
pub enum ExpError {
    Layout(String),
    Gemv(GemvError),
    Session(SessionError),
    Norm(NormError),
}

impl fmt::Display for ExpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout(msg) => write!(f, "qwen4exp: {msg}"),
            Self::Gemv(err) => write!(f, "qwen4exp: {err}"),
            Self::Session(err) => write!(f, "qwen4exp: {err}"),
            Self::Norm(err) => write!(f, "qwen4exp: {err}"),
        }
    }
}

impl std::error::Error for ExpError {}

impl From<GemvError> for ExpError {
    fn from(err: GemvError) -> Self {
        Self::Gemv(err)
    }
}

impl From<SessionError> for ExpError {
    fn from(err: SessionError) -> Self {
        Self::Session(err)
    }
}

impl From<NormError> for ExpError {
    fn from(err: NormError) -> Self {
        Self::Norm(err)
    }
}
