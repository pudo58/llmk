//! PF48: chép trước expert lớp kế vào vùng VRAM riêng qua luồng phụ của `Device`.

use super::*;

/// Thẻ của expert trong lô chép trước.
pub(super) fn prefetch_tag(key: ExpertKey) -> u64 {
    (u64::from(key.layer) << 32) | u64::from(key.expert)
}

/// Giao cho luồng phụ việc chép các expert `srcs` (khoá, byte cần chép) vào vùng chép trước.
/// Trả số expert đã giao; 0 khi không có card hoặc thiếu VRAM cho vùng.
pub(crate) fn prefetch_kick(srcs: &[(ExpertKey, &[u8])]) -> Result<usize, GpuError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(0);
    };
    rt.ensure_healthy()?;
    let tagged: Vec<(u64, &[u8])> = srcs.iter().map(|&(k, b)| (prefetch_tag(k), b)).collect();
    rt.dev
        .prefetch_kick(&tagged)
        .inspect_err(|_| rt.broken = true)
}

/// Đợi luồng phụ xếp xong; lệnh chép expert xếp sau đợi DMA của nó. Lỗi thì runtime hỏng.
pub(crate) fn prefetch_join() -> Result<(), GpuError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    rt.dev.prefetch_join().inspect_err(|_| rt.broken = true)
}

/// Trả vùng chép trước khi hết lô prefill.
pub(crate) fn prefetch_release() -> Result<(), GpuError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    rt.dev.prefetch_release().inspect_err(|_| rt.broken = true)
}
