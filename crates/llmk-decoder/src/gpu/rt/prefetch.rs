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

/// Trả vùng chép trước và các vùng tạm hoãn trả (`Runtime::later`) khi hết lô prefill.
pub(crate) fn prefetch_release() -> Result<(), GpuError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    rt.dev
        .prefetch_release()
        .inspect_err(|_| rt.broken = true)?;
    if !rt.later.is_empty() {
        rt.dev.drain().inspect_err(|_| rt.broken = true)?;
        for ptr in std::mem::take(&mut rt.later) {
            rt.dev.free_ptr(ptr);
        }
        rt.shrunk = false;
        rt.full = false;
    }
    Ok(())
}

/// Số expert cỡ `bytes` cache card còn nhận được mà không đẩy expert nào: ô arena chưa gắn
/// expert, cộng số ô cấp mới được theo luật của `arena_slot` (tới `cap`, trên sàn VRAM), chừa
/// thêm 512 MiB cho vùng tạm các lớp sau còn cấp.
pub(crate) fn expert_free_slots(bytes: usize) -> usize {
    const MARGIN: u64 = 512 << 20;
    let slot = access();
    let Some(rt) = slot.as_ref() else {
        return 0;
    };
    let Some(arena) = rt.arena.as_ref().filter(|a| bytes <= a.stride) else {
        return 0;
    };
    let spare = arena.free();
    if rt.full {
        return spare;
    }
    let own = rt
        .experts
        .values()
        .filter(|s| s.backing == Backing::Own)
        .count();
    let by_cap = rt.cap.saturating_sub(arena.capacity() + own);
    let floor = if rt.ssm == 0 && !rt.gdn_cpu {
        RESERVE + SSM_BUDGET
    } else {
        RESERVE
    };
    let Ok((free, _)) = rt.dev.mem_info() else {
        return spare;
    };
    let by_vram = free.saturating_sub(floor + MARGIN) / arena.stride as u64;
    spare + by_cap.min(usize::try_from(by_vram).unwrap_or(0))
}

/// Đợi mọi lệnh chép expert đã xếp trên stream chép xong. Lỗi thì runtime hỏng.
pub(crate) fn copy_wait() -> Result<(), GpuError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    rt.dev.copy_sync().inspect_err(|_| rt.broken = true)
}

/// Nạp sẵn một expert vào ô trống: ghi sổ như `insert_expert`. Byte lấy từ vùng chép trước nếu
/// expert đang nằm ở đó, không thì thêm (ô, nguồn) vào `direct`: caller phải đưa `direct` cho
/// `prewarm_kick`, kể cả khi có lỗi giữa chừng. `false` khi card không nhận.
pub(crate) fn prewarm_expert<'a>(
    job: &ExpertJob<'a>,
    direct: &mut Vec<(u64, &'a [u8])>,
) -> Result<bool, GpuError> {
    if !gpu_on() {
        return Ok(false);
    }
    let Some(upload) = parts_of(job)? else {
        return Ok(false);
    };
    let tag = prefetch_tag(job.key);
    let hold = insert_with(job, upload, &mut |rt, ptr, raw| {
        if !rt.dev.prefetch_take(tag, ptr, raw.len())? {
            direct.push((ptr, raw));
        }
        Ok(())
    })?;
    Ok(hold.is_some())
}

/// Giao expert của `layer` đã ghi sổ cho luồng phụ chép. Lỗi thì runtime hỏng: ô đã có sổ mà
/// chưa có byte.
pub(crate) fn prewarm_kick(layer: usize, direct: &[(u64, &[u8])]) -> Result<(), GpuError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    rt.dev
        .prewarm_kick(layer, direct)
        .inspect_err(|_| rt.broken = true)
}

/// Kernel xếp sau đợi expert nạp thẳng của `layer`. Lỗi thì runtime hỏng.
pub(crate) fn prewarm_layer(layer: usize) -> Result<(), GpuError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    rt.dev
        .prewarm_layer(layer)
        .inspect_err(|_| rt.broken = true)
}

/// Xem `gpu::cap_experts`.
pub(crate) fn cap_experts(least: usize) {
    if let Some(rt) = access().as_mut() {
        rt.full |= rt.experts.len() >= least;
    }
}

/// Số expert đang có trong sổ cache card.
pub(crate) fn experts_held() -> usize {
    access().as_ref().map_or(0, |rt| rt.experts.len())
}
