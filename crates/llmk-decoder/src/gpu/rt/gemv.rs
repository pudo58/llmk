//! GEMV và greedy qua runtime: trọng số resident, nhiều ma trận một lần, GEMM host.

use super::*;

pub(crate) fn try_greedy(
    session: &Session,
    output: llmk_core::ResidentId,
    rows: usize,
    x: &[f32],
) -> Result<Option<u32>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let weight = session.resident(output);
    let Some(mat) = rt.resident_mat(weight, rows, x.len()) else {
        return Ok(None);
    };
    let started = std::time::Instant::now();
    let best = match rt.greedy_fast(mat, x) {
        Ok(None) => rt.dev.greedy(mat, x),
        done => done,
    }
    .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add(1, Relaxed);
    Ok(best)
}

/// Ít nhất `k` token đứng đầu của LM head với `x` đã chuẩn hoá, chưa xếp, điểm trùng bit với GEMV đủ
/// hàng. `None` khi card không có bản phác hoặc không lọc được: caller lấy cả logits.
pub(crate) fn try_leaders(
    session: &Session,
    output: llmk_core::ResidentId,
    rows: usize,
    x: &[f32],
    k: usize,
) -> Result<Option<Vec<(f32, u32)>>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let weight = session.resident(output);
    let Some(mat) = rt.resident_mat(weight, rows, x.len()) else {
        return Ok(None);
    };
    let started = std::time::Instant::now();
    let list = rt
        .leaders_fast(mat, x, k)
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add(1, Relaxed);
    Ok(list)
}

/// D5: token greedy của từng hàng `xs` (`[m, cols]`, đã chuẩn hoá) qua LM head trên card.
/// `None` khi LM head không ở card hoặc không chạy được theo lô.
pub(crate) fn try_greedy_many(
    session: &Session,
    output: llmk_core::ResidentId,
    rows: usize,
    cols: usize,
    xs: &[f32],
) -> Result<Option<Vec<u32>>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let weight = session.resident(output);
    let Some(mat) = rt.resident_mat(weight, rows, cols) else {
        return Ok(None);
    };
    let started = std::time::Instant::now();
    let best = rt
        .dev
        .greedy_many(mat, xs)
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add(1, Relaxed);
    Ok(best)
}

pub(crate) fn try_gemv(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<bool, GemvError> {
    let waited = std::time::Instant::now();
    let mut slot = access();
    WAIT_US.fetch_add(waited.elapsed().as_micros() as u64, Relaxed);
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let found = rt
        .launch(weight, rows, cols, x, y)
        .map_err(|err| GemvError::Device(err.msg))?;
    if !found {
        FALLBACK.fetch_add(1, Relaxed);
    }
    Ok(found)
}

pub(crate) fn try_gemv_many(
    weights: &[(&[u8], usize)],
    x: &[f32],
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let mut mats = Vec::with_capacity(weights.len());
    for &(weight, rows) in weights {
        let Some(mat) = rt.resident_mat(weight, rows, x.len()) else {
            return Ok(false);
        };
        mats.push(mat);
    }
    let started = std::time::Instant::now();
    rt.dev
        .gemv_many(&mats, x, 0, ys)
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add(mats.len() as u64, Relaxed);
    Ok(true)
}

/// Bước 9: xem `Device::gemv_rows_dev`.
pub(crate) fn try_gemv_rows_dev(
    weights: &[(&[u8], usize)],
    cols: usize,
    x: (u64, usize, usize),
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let mut mats = Vec::with_capacity(weights.len());
    for &(weight, rows) in weights {
        let Some(mat) = rt.resident_mat(weight, rows, cols) else {
            return Ok(false);
        };
        mats.push(mat);
    }
    loop {
        match rt.dev.gemv_rows_dev(&mats, x, ys) {
            Ok(()) => break,
            Err(err) if err.code == CUDA_OOM => {
                if !rt.evict_vram().map_err(|e| GemvError::Device(e.msg))? {
                    return Ok(false);
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(err) => return Err(GemvError::Device(err.msg)),
        }
    }
    GEMV_N.fetch_add((mats.len() * x.2) as u64, Relaxed);
    Ok(true)
}

/// Như `try_gemv_many` nhưng `x` là con trỏ device (`cols` f32).
pub(crate) fn try_gemv_many_dev(
    weights: &[(&[u8], usize)],
    x_dev: u64,
    cols: usize,
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let mut mats = Vec::with_capacity(weights.len());
    for &(weight, rows) in weights {
        let Some(mat) = rt.resident_mat(weight, rows, cols) else {
            return Ok(false);
        };
        mats.push(mat);
    }
    let started = std::time::Instant::now();
    rt.dev
        .gemv_many(&mats, &[], x_dev, ys)
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add(mats.len() as u64, Relaxed);
    Ok(true)
}

/// Bước 7: các ma trận resident Q4_K/Q6_K nhân cả loạt vector host `xs` (`[m, cols]`) một
/// lần, kết quả `ys[i]` là `[m, rows_i]`. `false` khi ma trận không ở card hoặc không cấp
/// được bộ nhớ (caller quay về GEMV từng vector).
pub(crate) fn try_gemm_host(
    weights: &[(&[u8], usize)],
    cols: usize,
    xs: &[f32],
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let mut mats = Vec::with_capacity(weights.len());
    for &(weight, rows) in weights {
        let Some(mat) = rt.resident_mat(weight, rows, cols) else {
            return Ok(false);
        };
        if !matches!(mat.kind, DevKind::Q4 | DevKind::Q6) {
            return Ok(false);
        }
        mats.push(mat);
    }
    let started = std::time::Instant::now();
    loop {
        match rt.dev.gemm_host(&mats, xs, ys) {
            Ok(()) => break,
            Err(err) if err.code == CUDA_OOM => {
                if !rt.evict_vram().map_err(|e| GemvError::Device(e.msg))? {
                    return Ok(false);
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(err) => return Err(GemvError::Device(err.msg)),
        }
    }
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add(mats.len() as u64, Relaxed);
    Ok(true)
}

/// GEMV resident với `x` từ host, kết quả ở lại card. `None` khi ma trận không ở card.
pub(crate) fn gemv_enqueue(
    weight: &[u8],
    rows: usize,
    x: &[f32],
) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let Some(mat) = rt.resident_mat(weight, rows, x.len()) else {
        return Ok(None);
    };
    let y = rt
        .dev
        .gemv_enqueue(mat, x)
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_N.fetch_add(1, Relaxed);
    Ok(Some(y))
}
