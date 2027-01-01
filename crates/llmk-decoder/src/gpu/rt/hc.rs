//! HC qua runtime: residual trên card, HC decode và theo lô, combine.

use super::*;

pub(crate) fn try_hc(job: &mut HcJob<'_>) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let Some(down) = copied_resident(rt, job.down) else {
        return Ok(false);
    };
    let Some(up) = copied_resident(rt, job.up) else {
        return Ok(false);
    };
    let width = job.hc.saturating_mul(job.hidden);
    let down_rows = if job.with_inject {
        job.rank + job.hc
    } else {
        job.rank
    };
    if down.cols != width || down.rows != down_rows || up.cols != job.rank || up.rows != width {
        return Ok(false);
    }
    if job.norm_raw.len() != width.saturating_mul(4) {
        return Ok(false);
    }
    let norm_dev = rt
        .pinned_vec(job.norm_raw)
        .map_err(|err| GemvError::Device(err.msg))?;
    rt.dev
        .hc(&mut HcLaunch {
            residual: job.residual,
            norm: &[],
            norm_dev,
            down,
            up,
            hc: job.hc,
            hidden: job.hidden,
            rank: job.rank,
            with_inject: job.with_inject,
            eps: job.eps,
            mixed: job.mixed,
            inject: job.inject,
        })
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(true)
}

/// Residual HC trên card: ghi (đầu token, sau PLE), đọc về host (PLE, kiểm tra).
pub(crate) fn res_write(data: &[f32]) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    rt.dev
        .res_write(data)
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(true)
}

pub(crate) fn hc_inject_ptr() -> u64 {
    let slot = access();
    slot.as_ref().map_or(0, |rt| rt.dev.hc_inject())
}

pub(crate) fn res_read(out: &mut [f32]) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa token", "GPU was shut down mid-token").into(),
        ));
    };
    rt.dev
        .res_read(out)
        .map_err(|err| GemvError::Device(err.msg))
}

/// `HC_MIX` trên residual đang ở card. `Some(con trỏ mixed)` khi đã xếp; `None` khi
/// trọng số không nằm trên card (caller dùng đường host).
pub(crate) fn hc_res(job: &super::super::HcResJob<'_>) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    if plain(job) {
        let norm_dev = rt
            .pinned_vec(job.norm_raw)
            .map_err(|err| GemvError::Device(err.msg))?;
        return rt
            .dev
            .plain_res(norm_dev, job.hidden, job.with_inject, job.eps)
            .map(Some)
            .map_err(|err| GemvError::Device(err.msg));
    }
    let width = job.hc.saturating_mul(job.hidden);
    let down_rows = if job.with_inject {
        job.rank + job.hc
    } else {
        job.rank
    };
    let Some(down) = rt.resident_mat(job.down, down_rows, width) else {
        return Ok(None);
    };
    let Some(up) = rt.resident_mat(job.up, width, job.rank) else {
        return Ok(None);
    };
    if job.norm_raw.len() != width.saturating_mul(4) {
        return Ok(None);
    }
    let norm_dev = rt
        .pinned_vec(job.norm_raw)
        .map_err(|err| GemvError::Device(err.msg))?;
    let mixed = rt
        .dev
        .hc_res(
            norm_dev,
            down,
            up,
            job.hc,
            job.hidden,
            job.rank,
            job.with_inject,
            job.eps,
        )
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(Some(mixed))
}

/// Bước 8: `HC_MIX` theo lô cho prefill (xem `Device::hc_batch`). `false` khi trọng số
/// không ở card, không phải Q4_K/Q6_K hoặc không cấp được bộ nhớ.
pub(crate) fn hc_batch(
    job: &super::super::HcResJob<'_>,
    res: &[u64],
    out: (u64, usize, u64, usize),
    mma: bool,
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    if plain(job) {
        // `x` lệch 16 byte (vùng [inject | x] xen kẽ của một luồng): caller đi từng token.
        if !job.with_inject || !out.0.is_multiple_of(16) || !out.1.is_multiple_of(4) {
            return Ok(false);
        }
        let norm_dev = rt
            .pinned_vec(job.norm_raw)
            .map_err(|err| GemvError::Device(err.msg))?;
        rt.dev
            .plain_batch(res, norm_dev, job.hidden, job.eps, out)
            .map_err(|err| GemvError::Device(err.msg))?;
        return Ok(true);
    }
    let width = job.hc.saturating_mul(job.hidden);
    if !job.with_inject
        || !(job.rank + job.hc).is_multiple_of(4)
        || job.norm_raw.len() != width.saturating_mul(4)
        || !width.is_multiple_of(256)
        || !job.rank.is_multiple_of(256)
    {
        return Ok(false);
    }
    let Some(down) = rt.resident_mat(job.down, job.rank + job.hc, width) else {
        return Ok(false);
    };
    let Some(up) = rt.resident_mat(job.up, width, job.rank) else {
        return Ok(false);
    };
    if !matches!(down.kind, DevKind::Q4 | DevKind::Q6)
        || !matches!(up.kind, DevKind::Q4 | DevKind::Q6)
    {
        return Ok(false);
    }
    let norm_dev = rt
        .pinned_vec(job.norm_raw)
        .map_err(|err| GemvError::Device(err.msg))?;
    loop {
        match rt.dev.hc_batch(
            res, norm_dev, down, up, job.hc, job.hidden, job.rank, job.eps, out, mma,
        ) {
            Ok(()) => return Ok(true),
            Err(err) if err.code == CUDA_OOM => {
                if !rt.evict_lot().map_err(|e| GemvError::Device(e.msg))? {
                    if err.kind == super::super::GpuErrorKind::HcMmaOom {
                        rt.dev.hc_fp32_only = true;
                        continue;
                    }
                    return Ok(false);
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(err) => return Err(GemvError::Device(err.msg)),
        }
    }
}

/// HC không trộn (model một luồng): không có `down`/`up`, chỉ RMSNorm với `norm`.
fn plain(job: &super::super::HcResJob<'_>) -> bool {
    job.down.is_empty()
        && job.up.is_empty()
        && job.hc == 1
        && job.rank == 0
        && job.norm_raw.len() == job.hidden.saturating_mul(4)
}

/// Đợi card, đọc `inject` và (nếu cần) `mixed` của lần `hc_res` gần nhất.
pub(crate) fn mix_read(inject: &mut [f32], mixed: Option<&mut [f32]>) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa token", "GPU was shut down mid-token").into(),
        ));
    };
    rt.dev
        .mix_read(inject, mixed)
        .map_err(|err| GemvError::Device(err.msg))
}

/// `R[s] += (src + extra) * gains[s]` trên card. `src = 0` thì khối lấy từ `host`. Không có cả hai
/// thì khối chỉ gồm `extra`.
pub(crate) fn combine(
    src: u64,
    host: Option<&[f32]>,
    extra: Option<&[f32]>,
    gains: &[f32],
    hidden: usize,
) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa token", "GPU was shut down mid-token").into(),
        ));
    };
    let (host, extra) = match (src, host) {
        (0, None) => (extra, None),
        _ => (host, extra),
    };
    rt.dev
        .hc_combine(src, host, extra, gains, hidden)
        .map_err(|err| GemvError::Device(err.msg))
}

/// Bước A: combine của cả lô prefill trong một launch (xem `Device::hcb_combine`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn combine_batch(
    res: &[u64],
    src: u64,
    extra: u64,
    flags: &[u32],
    host: &[(usize, &[f32])],
    gains: &[f32],
    hidden: usize,
) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU was shut down mid-batch").into(),
        ));
    };
    loop {
        match rt
            .dev
            .hcb_combine(res, src, extra, flags, host, gains, hidden)
        {
            Ok(()) => return Ok(()),
            Err(err) if err.code == CUDA_OOM => {
                if !rt.evict_lot().map_err(|e| GemvError::Device(e.msg))? {
                    return Err(GemvError::Device(err.msg));
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(err) => return Err(GemvError::Device(err.msg)),
        }
    }
}

pub(crate) fn res_swap(ptr: u64, cap: usize) -> Result<(u64, usize), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU was shut down mid-batch").into(),
        ));
    };
    rt.dev
        .res_swap(ptr, cap)
        .map_err(|err| GemvError::Device(err.msg))
}
