//! Đọc và ghi mục lục GGUF. Trọng số không được nạp ở bước này.

pub(crate) use llmk_consts::engine::gguf::{MAGIC, VERSION};

mod class;
mod dtype;
mod error;
mod index;
mod layout;
mod read;
mod write;

#[cfg(test)]
mod strings_tests;

pub use class::{TensorClass, block_layer, classify};
pub use dtype::GgmlType;
pub use error::GgufError;
pub use index::{GgufIndex, MetaValue, TensorInfo};
pub use read::{open, open_with_strings};
pub use write::{OutValue, TensorOut, write_gguf};
