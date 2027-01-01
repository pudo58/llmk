//! K/V của chuỗi rất dài qua runtime: thiếu VRAM thì đẩy expert như K/V thường.

use super::super::drv::{FillBox, KeyLanes, PackedRows, ScanBox, ScanRow};
use super::*;

/// Chạy `take`, cần cấp thêm `bytes`. Dọn đủ chỗ trước: Windows vẫn nhận lời cấp khi card gần đầy nhưng để
/// vùng đó ở RAM, và kernel đọc nó chậm hơn cả chục lần. Vẫn thiếu thì đẩy bớt expert rồi thử lại.
fn with_room(
    rt: &mut Runtime,
    bytes: usize,
    mut take: impl FnMut(&mut Device) -> Result<(), GpuError>,
) -> Result<(), GpuError> {
    if bytes > 0 {
        while rt.dev.mem_info()?.0 < bytes as u64 + RESERVE && rt.evict_vram()? {}
    }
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

/// Cấp vùng K/V nhỏ cho `slots` lớp attention, và khi sắp đọc theo lô thì cả vùng tạm cho `rows` vị trí. Trả lứa dữ liệu đang nằm trong đó: khác lứa mà chuỗi đang nhớ
/// thì vùng đã bị chuỗi khác dùng. `None` khi không có card.
pub(crate) fn long_ready(slots: usize, rows: usize) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let need = rt.dev.long_short(slots, rows);
    let open = |dev: &mut Device| {
        dev.long_open(slots)?;
        dev.long_stage(rows)
    };
    with_room(rt, need, open).map_err(failed)?;
    if rows > 0 {
        // Một nhóm khoá phủ 32 vị trí. Hết chỗ thì `scan_start` để CPU chấm.
        let lanes = rows.div_ceil(32);
        let need = rt.dev.scan_short(lanes);
        match with_room(rt, need, |dev| dev.scan_open(lanes)) {
            Err(err) if err.code == CUDA_OOM => {}
            run => run.map_err(failed)?,
        }
    }
    Ok(Some(rt.dev.long_era()))
}

/// Đưa K/V của lớp `slot` lên vùng tạm, chừa chỗ cho `more` hàng mới. Lớp dùng vùng đó tới hết
/// `attention_dense`.
pub(crate) fn long_load(slot: usize, rows: PackedRows<'_>, more: usize) -> Result<(), GemvError> {
    let mut access = access();
    let Some(rt) = access.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
        ));
    };
    let need = rt.dev.long_short(0, rows.count + more);
    with_room(rt, need, |dev| dev.long_stage(rows.count + more))
        .and_then(|()| rt.dev.long_load(slot, rows))
        .map_err(failed)
}

pub(crate) fn long_box(slot: usize) -> Option<FillBox> {
    access().as_ref()?.dev.long_box(slot)
}

/// Đưa khoá indexer của một lớp lên card để chấm điểm. `false`: không có card hay hết chỗ, CPU tự chấm.
pub(crate) fn scan_start(keys: KeyLanes<'_>) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let need = rt.dev.scan_short(keys.count);
    match with_room(rt, need, |dev| dev.scan_open(keys.count)) {
        Err(err) if err.code == CUDA_OOM => return Ok(false),
        run => run.map_err(failed)?,
    }
    rt.dev.scan_keys(keys).map_err(failed)?;
    Ok(true)
}

/// Xếp một phần query, xem `PickOps::scan_part`.
pub(crate) fn scan_part(part: usize, rows: &[ScanRow]) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
        ));
    };
    rt.dev.scan_part(part, rows).map_err(failed)
}

pub(crate) fn scan_wait(part: usize) -> Result<ScanBox, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
        ));
    };
    rt.dev.scan_wait(part).map_err(failed)
}

/// Hết đọc theo lô: trả vùng tạm cho expert.
pub(super) fn stage_done(rt: &mut Runtime) -> Result<(), GpuError> {
    rt.dev.long_stage_free()
}
