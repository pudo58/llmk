//! Lịch chép expert: các quyết định thuần (không `Session`, không gọi GPU) về giữ expert nào
//! trên card và chép lúc nào. Bên thực thi (`ffn`, `forward`) đọc trạng thái tại đúng mốc, làm
//! theo kết quả và giữ tài nguyên; thứ tự chạm, chép và đợi DMA vẫn nằm ở đó.

mod admit;
pub(super) use admit::*;
mod ahead;
pub(super) use ahead::*;
mod g1;
pub(super) use g1::*;
mod heat;
pub(super) use heat::*;
mod miss;
pub(super) use miss::*;
