//! Đọc và ghi mục lục GGUF. Trọng số không được nạp ở bước này.

mod class;
mod dtype;
mod error;
mod index;
mod layout;
mod read;
mod write;

pub(crate) const MAGIC: u32 = 0x4655_4747;
pub(crate) const VERSION: u32 = 3;

pub use class::{TensorClass, block_layer, classify};
pub use dtype::GgmlType;
pub use error::GgufError;
pub use index::{GgufIndex, MetaValue, TensorInfo};
pub use read::open;
pub use write::{OutValue, TensorOut, write_gguf};
