//! Mọi hằng số cấp module của workspace.
//!
//! Module theo crate dùng hằng số: `cli` (llmk-cli), `cpu` (llmk-cpu), `engine` (llmk-core),
//! `qwen4` (llmk-qwen4). Bên trong theo file nguồn dùng nó, riêng chỉ số kernel GPU nằm ở
//! `qwen4::gpu::kernel`. Hằng số trong hàm và trong test vẫn khai báo tại chỗ.

pub mod cli;
pub mod cpu;
pub mod engine;
pub mod qwen4;
