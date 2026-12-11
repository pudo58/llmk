//! GEMV scalar. Q4_K của file Qwen4 nối vào `gemv` ở mốc 4.

mod convert;
mod dispatch;
mod gemv;
mod q4k;
mod q5_0;

pub use convert::{bf16_to_f32, f16_to_f32};
pub use dispatch::{GemvDType, gemv};
pub use gemv::{GemvError, gemv_bf16, gemv_f32, gemv_q8_0};
pub use q4k::{dequant_block_q4_k, gemv_q4_k};
pub use q5_0::gemv_q5_0;
