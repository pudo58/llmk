//! GEMV. Q4_K / Q8_0 có đường float và đường llama.cpp (activation lượng tử).

mod act;
#[cfg(target_arch = "x86_64")]
mod avx2;
mod convert;
mod copy;
mod dispatch;
mod gemv;
mod mxfp4;
mod pool;
mod q4k;
mod q5_0;
mod q6k;
mod quant;
mod side;

pub use act::{sigmoid_inplace, sigmoid_scalar, silu_inplace};
pub use convert::{bf16_to_f32, f16_to_f32, f32_to_f16, narrow_half, widen_half};
pub use copy::copy_stream;
pub use dispatch::{ActMode, GemvDType, Q8kAct, gemv, gemv_mode, gemv_q8k, uses_q8k, uses_q80};
pub use gemv::{GemvError, gemv_bf16, gemv_f32, gemv_q8_0};
pub use mxfp4::{Q80Act, gemv_mxfp4};
pub use pool::{WorkerPool, parallel_for};
pub use q4k::{dequant_block_q4_k, gemv_q4_k, pack_block_q4_k};
pub use q5_0::gemv_q5_0;
pub use q6k::{dequant_block_q6_k, dot_q6_k_q8_k, gemv_q6_k, gemv_q6_k_llama};
pub use quant::{quantize_row_q8_0, quantize_row_q8_k};
pub use side::SideThread;
