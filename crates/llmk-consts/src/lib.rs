//! Mọi hằng số cấp module của workspace.
//!
//! Module theo crate dùng hằng số: `cli` (llmk-cli), `cpu` (llmk-cpu), `engine` (llmk-core),
//! `decoder` (llmk-decoder), `tok` (llmk-tok). Bên trong theo file nguồn dùng nó, riêng chỉ số
//! kernel GPU nằm ở `decoder::gpu::kernel`. Hằng số trong hàm và trong test vẫn khai báo tại chỗ.

pub mod cli;
pub mod cpu;
pub mod decoder;
pub mod engine;
pub mod tok;
