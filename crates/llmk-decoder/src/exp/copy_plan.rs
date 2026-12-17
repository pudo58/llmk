//! Lịch chép expert: các quyết định thuần (không `Session`, không gọi GPU) về giữ expert nào
//! trên card và chép lúc nào. Bên thực thi (`ffn`, `forward`) đọc trạng thái tại đúng mốc, làm
//! theo kết quả và giữ tài nguyên; thứ tự chạm, chép và đợi DMA vẫn nằm ở đó.

mod admit;
pub(super) use admit::*;
mod heat;
pub(super) use heat::*;
