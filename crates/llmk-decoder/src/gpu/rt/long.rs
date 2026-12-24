//! K/V của chuỗi rất dài qua runtime: thiếu VRAM thì đẩy expert như K/V thường.

use super::super::drv::{FillBox, PackedRows};
use super::*;

/// Chạy `take`, thiếu VRAM thì đẩy bớt expert rồi thử lại.
fn with_room(
    rt: &mut Runtime,
    mut take: impl FnMut(&mut Device) -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    while let Err(err) = take(&mut rt.dev) {
        if err.code != CUDA_OOM || !rt.evict_vram()? {
            return Err(err);
        }
    }
    Ok(())
}

fn failed(err: GpuError) -> GemvError {
    GemvError::Device(err.msg)
}

/// Cấp vùng K/V nhỏ cho `slots` lớp attention. Trả lứa dữ liệu đang nằm trong đó: khác lứa mà chuỗi đang nhớ
/// thì vùng đã bị chuỗi khác dùng. `None` khi không có card.
pub(crate) fn long_ready(slots: usize) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    with_room(rt, |dev| dev.long_open(slots)).map_err(failed)?;
    Ok(Some(rt.dev.long_era()))
}

/// Đưa K/V của lớp `slot` lên vùng tạm, chừa chỗ cho `more` hàng mới. Lớp dùng vùng đó tới hết
/// `attention_dense`.
pub(crate) fn long_load(slot: usize, rows: PackedRows<'_>, more: usize) -> Result<(), GemvError> {
    let mut access = access();
    let Some(rt) = access.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    with_room(rt, |dev| dev.long_stage(rows.count + more))
        .and_then(|()| rt.dev.long_load(slot, rows))
        .map_err(failed)
}

pub(crate) fn long_box(slot: usize) -> Option<FillBox> {
    access().as_ref()?.dev.long_box(slot)
}

/// Hết đọc theo lô: trả vùng tạm cho expert.
pub(super) fn stage_done(rt: &mut Runtime) -> Result<(), GpuError> {
    rt.dev.long_stage_free()
}
