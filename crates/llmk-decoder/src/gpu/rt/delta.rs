//! DeltaNet qua runtime: decode (phase 1/2, GDN) và prefill theo lô (dense, tail, projection).

use super::*;

pub(crate) fn try_gdn(job: &mut GdnJob<'_>) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    if job.d != 128 || job.n_qk == 0 || rt.gdn_cpu {
        return Ok(false);
    }
    let n_v = job.g.len();
    if !rt
        .ensure_ssm(job.slots, n_v, job.d)
        .map_err(|err| GemvError::Device(err.msg))?
    {
        return Ok(false);
    }
    let stride = n_v
        .saturating_mul(job.d)
        .saturating_mul(job.d)
        .saturating_mul(4);
    let off = job.slot.saturating_mul(stride);
    if job.slot >= job.slots || off.saturating_add(stride) > rt.ssm_bytes {
        return Err(GemvError::Device(
            llmk_env::tr!(
                "state DeltaNet lệch slot",
                "DeltaNet state does not match slot"
            )
            .into(),
        ));
    }
    let state = rt.ssm + off as u64;
    rt.dev
        .gdn_heads(&mut GdnLaunch {
            state,
            q: job.q,
            k: job.k,
            v: job.v,
            z: job.z,
            g: job.g,
            beta: job.beta,
            norm: job.norm,
            n_qk: job.n_qk,
            d: job.d,
            eps: job.eps,
            out: job.out,
        })
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(true)
}

pub(crate) fn try_delta(job: &mut DeltaJob<'_>) -> Result<bool, GemvError> {
    Ok(delta_impl(job)?.is_some())
}

/// DeltaNet trên card. `job.x_dev` khác 0: `x` là `mixed` đã nằm trên card, kết quả
/// ở lại card và trả con trỏ của nó (không đợi phase 2). `None` khi card không nhận.
pub(crate) fn try_delta_dev(job: &mut DeltaJob<'_>) -> Result<Option<u64>, GemvError> {
    delta_impl(job)
}

pub(super) fn delta_impl(job: &mut DeltaJob<'_>) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    rt.dev.silu_gate = job.silu;
    if job.d != 128
        || job.n_qk == 0
        || job.conv_k == 0
        || job.beta_rows != job.n_v.saturating_mul(2)
        || job.dt.len() != job.n_v
        || job.ssm_a.len() != job.n_v
        || rt.gdn_cpu
    {
        return Ok(None);
    }
    let cols = if job.x_dev != 0 {
        job.proj_rows
    } else {
        job.x.len()
    };
    let Some(qkv) = rt.resident_mat(job.qkv, job.qkv_rows, cols) else {
        return Ok(None);
    };
    let Some(beta) = rt.resident_mat(job.beta, job.beta_rows, cols) else {
        return Ok(None);
    };
    let Some(proj) = rt.resident_mat(job.proj, job.proj_rows, job.n_v.saturating_mul(job.d)) else {
        return Ok(None);
    };
    if !rt
        .ensure_ssm(job.slots, job.n_v, job.d)
        .map_err(|err| GemvError::Device(err.msg))?
    {
        return Ok(None);
    }
    let hist = rt
        .ensure_conv(job.slots, job.slot, job.conv_k, job.channels)
        .map_err(|err| GemvError::Device(err.msg))?;
    let stride = job
        .n_v
        .saturating_mul(job.d)
        .saturating_mul(job.d)
        .saturating_mul(4);
    let off = job.slot.saturating_mul(stride);
    if job.slot >= job.slots || off.saturating_add(stride) > rt.ssm_bytes {
        return Err(GemvError::Device(
            llmk_env::tr!(
                "state DeltaNet lệch slot",
                "DeltaNet state does not match slot"
            )
            .into(),
        ));
    }
    let state = rt.ssm + off as u64;
    let conv_dev = if job.stable {
        rt.pinned_vec(f32_slice_bytes(job.conv))
            .map_err(|err| GemvError::Device(err.msg))?
    } else {
        0
    };
    let mut ba = vec![0f32; job.beta_rows];
    let started = std::time::Instant::now();
    rt.dev
        .delta_phase1(
            qkv,
            beta,
            job.x,
            job.x_dev,
            job.conv,
            conv_dev,
            hist,
            job.channels,
            job.conv_k,
            job.n_qk,
            job.d,
            job.eps,
            &mut ba,
            // Phase 1 đọc sớm `inject` của HC cùng `ba`, một event.
            job.inject.as_deref_mut(),
        )
        .map_err(|err| GemvError::Device(err.msg))?;
    let mut beta_h = vec![0f32; job.n_v];
    let mut g_h = vec![0f32; job.n_v];
    for h in 0..job.n_v {
        beta_h[h] = sigmoid_exact(ba[h]);
        g_h[h] = softplus_exact(ba[job.n_v + h] + job.dt[h]) * job.ssm_a[h];
    }
    let y_out = if job.x_dev != 0 {
        None
    } else {
        Some(&mut *job.y)
    };
    let y_ptr = rt
        .dev
        .delta_phase2(
            proj, state, job.n_qk, job.n_v, job.d, job.eps, job.norm, &g_h, &beta_h, y_out,
        )
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add(3, Relaxed);
    Ok(Some(y_ptr))
}

use super::super::{sigmoid_exact, softplus_exact};

pub(super) fn delta_mats(rt: &Runtime, job: &DeltaJob<'_>) -> Option<(DevMat, DevMat, DevMat)> {
    if job.d != 128
        || job.n_qk == 0
        || job.conv_k == 0
        || job.x_dev == 0
        || job.beta_rows != job.n_v.saturating_mul(2)
        || job.dt.len() != job.n_v
        || job.ssm_a.len() != job.n_v
        || rt.gdn_cpu
    {
        return None;
    }
    let qkv = rt.resident_mat(job.qkv, job.qkv_rows, job.proj_rows)?;
    let beta = rt.resident_mat(job.beta, job.beta_rows, job.proj_rows)?;
    let proj = rt.resident_mat(job.proj, job.proj_rows, job.n_v.saturating_mul(job.d))?;
    Some((qkv, beta, proj))
}

/// Chỉ từ chối trước khi ghi history/state. Sau đó mọi lỗi CUDA phải gửi lên caller.
pub(crate) fn delta_dense(
    plan: &mut super::super::DenseBatch,
    job: &DeltaJob<'_>,
    n: usize,
    bab: u64,
    host: &mut [f32],
    out: u64,
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    rt.dev.silu_gate = job.silu;
    let Some((qkv, beta, proj)) = delta_mats(rt, job) else {
        return Ok(false);
    };
    // Q8: tensor Q8_0 (`qwen35moe`), `expand_dense` giải ra f16 như lúc ghim F16 cũ.
    let quant = |m: DevMat| {
        matches!(
            m.kind,
            DevKind::Q4 | DevKind::Q6 | DevKind::F16 | DevKind::Q8
        )
    };
    if (
        job.n_qk,
        job.n_v,
        job.channels,
        job.conv_k,
        job.qkv_rows,
        job.proj_rows,
    ) != super::super::DENSE_DELTA_SHAPE
        || job.conv.len() != 8192 * 4
        || job.norm.len() != 128
        || job.slot >= job.slots
        || !quant(qkv)
        || !quant(beta)
        || !quant(proj)
        || host.len() < n * 64
    {
        return Ok(false);
    }
    let mut run = || -> Result<bool, GpuError> {
        if !rt.ensure_ssm(job.slots, job.n_v, job.d)? {
            return Ok(false);
        }
        let hist = rt.ensure_conv(job.slots, job.slot, job.conv_k, job.channels)?;
        let state = rt.ssm + (job.slot * 32 * 128 * 128 * 4) as u64;
        let conv = rt.pinned_vec(f32_slice_bytes(job.conv))?;
        let norm = rt.pinned_vec(f32_slice_bytes(job.norm))?;
        if !rt.reserve_dense(plan)? {
            return Ok(false);
        }
        rt.dev
            .dense_ba(beta, job.x_dev, bab, n, host, plan, [qkv, proj])?;
        let compute = |src: &[f32], dst: &mut [f32]| {
            for (ba, row) in src
                .as_chunks::<64>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<64>().0)
            {
                for h in 0..32 {
                    row[h] = softplus_exact(ba[32 + h] + job.dt[h]) * job.ssm_a[h];
                    row[32 + h] = sigmoid_exact(ba[h]);
                }
            }
        };
        // gb tính theo cửa sổ của `dense_delta`: card chạy cửa sổ trước trong lúc host tính
        // cửa sổ kế. Mỗi phần tử tính độc lập nên cách chia không đổi kết quả.
        let host: &[f32] = host;
        let mut fill = |t0: usize, dst: &mut [f32]| {
            let src = &host[t0 * 64..];
            if dst.len() >= 128 * 64 {
                // Mỗi khúc có một tác vụ, không gọi runtime từ pool.
                const CHUNK: usize = 32 * 64;
                let chunks: Vec<_> = dst.chunks_mut(CHUNK).map(std::sync::Mutex::new).collect();
                llmk_cpu::parallel_for(chunks.len(), &|a, b| {
                    for i in a..b {
                        compute(&src[i * CHUNK..], &mut chunks[i].lock().unwrap());
                    }
                });
            } else {
                compute(src, dst);
            }
        };
        rt.dev.dense_delta(
            plan, job.x_dev, bab, n, &mut fill, conv, hist, state, norm, job.eps, out,
        )?;
        Ok(true)
    };

    run().map_err(|err| GemvError::Device(err.msg))
}

/// M4: lớp DeltaNet này chạy được đường hai lượt (mọi ma trận đã ở trên card).
pub(crate) fn delta_ready(job: &DeltaJob<'_>) -> bool {
    let slot = access();
    slot.as_ref()
        .is_some_and(|rt| delta_mats(rt, job).is_some())
}

/// M4 lượt 1: `ba = beta · x` của một token, ghi vào `out` trên card, không đợi.
pub(crate) fn delta_ba(job: &DeltaJob<'_>, out: u64) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    rt.dev.silu_gate = job.silu;
    let Some((_, beta, _)) = delta_mats(rt, job) else {
        return Ok(false);
    };
    rt.dev
        .gemv_dev(beta, job.x_dev, out)
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(true)
}

/// D5: `ba` và `qkv` của `n` token liền nhau ở `job.x_dev` (`[n, hidden]`) bằng hai GEMM, ghi
/// vào `ba_out` và `qkv_out`. Chỉ đợi phần beta và inject nằm liền nhau trên card.
pub(crate) fn delta_pre(
    job: &DeltaJob<'_>,
    n: usize,
    ba_out: u64,
    qkv_out: u64,
    host: &mut [f32],
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    rt.dev.silu_gate = job.silu;
    let Some((qkv, beta, _)) = delta_mats(rt, job) else {
        return Ok(false);
    };
    let quant = |mat: &DevMat| matches!(mat.kind, DevKind::Q4 | DevKind::Q6);
    if !quant(&qkv) || !quant(&beta) || !job.proj_rows.is_multiple_of(256) {
        return Ok(false);
    }
    let err = |e: GpuError| GemvError::Device(e.msg);
    if !rt.dev.gemm_dev(beta, job.x_dev, ba_out, n).map_err(err)? {
        return Ok(false);
    }
    rt.dev
        .delta_read_beta(ba_out, host, qkv, job.x_dev, qkv_out, n)
        .map_err(err)
}

/// M4 lượt 2: qkv/conv/silu/L2/GDN/proj của một token từ `ba` đã đọc cả lô; đầu ra ở lại card.
/// `qkv_pre != 0`: hàng qkv của token đã có sẵn trên card (`delta_pre`).
/// `o_out != 0`: đầu vào của `proj` ghi vào đó, `proj` do `delta_proj` chạy cho cả lô.
pub(crate) fn delta_tail(
    job: &DeltaJob<'_>,
    ba: &[f32],
    qkv_pre: u64,
) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    rt.dev.silu_gate = job.silu;
    let Some((qkv, _, proj)) = delta_mats(rt, job) else {
        return Ok(None);
    };
    if ba.len() != job.beta_rows {
        return Err(GemvError::Device(
            llmk_env::tr!("ba lệch kích thước", "ba size mismatch").into(),
        ));
    }
    if !rt
        .ensure_ssm(job.slots, job.n_v, job.d)
        .map_err(|err| GemvError::Device(err.msg))?
    {
        return Ok(None);
    }
    let hist = rt
        .ensure_conv(job.slots, job.slot, job.conv_k, job.channels)
        .map_err(|err| GemvError::Device(err.msg))?;
    let stride = job
        .n_v
        .saturating_mul(job.d)
        .saturating_mul(job.d)
        .saturating_mul(4);
    let off = job.slot.saturating_mul(stride);
    if job.slot >= job.slots || off.saturating_add(stride) > rt.ssm_bytes {
        return Err(GemvError::Device(
            llmk_env::tr!(
                "state DeltaNet lệch slot",
                "DeltaNet state does not match slot"
            )
            .into(),
        ));
    }
    let state = rt.ssm + off as u64;
    let conv_dev = rt
        .pinned_vec(f32_slice_bytes(job.conv))
        .map_err(|err| GemvError::Device(err.msg))?;
    let mut beta_h = vec![0f32; job.n_v];
    let mut g_h = vec![0f32; job.n_v];
    for h in 0..job.n_v {
        beta_h[h] = sigmoid_exact(ba[h]);
        g_h[h] = softplus_exact(ba[job.n_v + h] + job.dt[h]) * job.ssm_a[h];
    }
    let y = rt
        .dev
        .delta_tail(
            qkv,
            job.x_dev,
            conv_dev,
            hist,
            job.channels,
            job.conv_k,
            job.n_qk,
            job.d,
            job.eps,
            proj,
            state,
            job.n_v,
            job.norm,
            &g_h,
            &beta_h,
            qkv_pre,
        )
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(Some(y))
}

/// D5: phần tuần tự của `n` token trong một lần gọi (`Device::delta_tails`). `ba` là
/// `[n, beta_rows]` đã đọc về, `qkv_pre` là `[n, qkv_rows]` và `o_out` là `[n, n_v·d]` trên card.
pub(crate) fn delta_tails(
    job: &DeltaJob<'_>,
    ba: &[f32],
    n: usize,
    qkv_pre: u64,
    o_out: u64,
    save: bool,
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    rt.dev.silu_gate = job.silu;
    if delta_mats(rt, job).is_none() {
        return Ok(false);
    }
    if ba.len() != n * job.beta_rows {
        return Err(GemvError::Device(
            llmk_env::tr!("ba lệch kích thước", "ba size mismatch").into(),
        ));
    }
    let err = |e: GpuError| GemvError::Device(e.msg);
    if !rt.ensure_ssm(job.slots, job.n_v, job.d).map_err(err)? {
        return Ok(false);
    }
    let hist = rt
        .ensure_conv(job.slots, job.slot, job.conv_k, job.channels)
        .map_err(err)?;
    let stride = job
        .n_v
        .saturating_mul(job.d)
        .saturating_mul(job.d)
        .saturating_mul(4);
    let off = job.slot.saturating_mul(stride);
    if job.slot >= job.slots || off.saturating_add(stride) > rt.ssm_bytes {
        return Err(GemvError::Device(
            llmk_env::tr!(
                "state DeltaNet lệch slot",
                "DeltaNet state does not match slot"
            )
            .into(),
        ));
    }
    let state = rt.ssm + off as u64;
    let conv_dev = rt.pinned_vec(f32_slice_bytes(job.conv)).map_err(err)?;
    // Cùng công thức với `delta_tail`: g rồi beta của từng token.
    let mut gates = vec![0f32; n * job.n_v * 2];
    for (row, out) in ba
        .chunks_exact(job.beta_rows)
        .zip(gates.chunks_exact_mut(job.n_v * 2))
    {
        for h in 0..job.n_v {
            out[h] = softplus_exact(row[job.n_v + h] + job.dt[h]) * job.ssm_a[h];
            out[job.n_v + h] = sigmoid_exact(row[h]);
        }
    }
    rt.dev
        .delta_tails(
            (qkv_pre, job.qkv_rows * 4),
            job.qkv_rows,
            conv_dev,
            hist,
            (job.channels, job.conv_k, job.n_qk, job.n_v, job.d),
            job.eps,
            state,
            job.norm,
            &gates,
            (o_out, job.n_v * job.d * 4),
            n,
            (&rt.ckpt[..if save { n - 1 } else { 0 }], job.slot),
        )
        .map_err(err)?;
    Ok(true)
}

/// D5: `proj` của DeltaNet chạy được bằng GEMM cả lô (Q4_K/Q6_K, số cột chia hết cho 256).
pub(crate) fn delta_proj_ready(job: &DeltaJob<'_>) -> bool {
    let slot = access();
    slot.as_ref()
        .and_then(|rt| delta_mats(rt, job))
        .is_some_and(|(_, _, proj)| {
            matches!(proj.kind, DevKind::Q4 | DevKind::Q6) && proj.cols.is_multiple_of(256)
        })
}

/// D5: `proj` của cả lô bằng một GEMM. `o` là `[n, n_v·d]` do `delta_tail` ghi, kết quả vào
/// `ys` (`[n, hidden]`), không đợi. Từng hàng trùng bit với GEMV của `delta_phase2`.
pub(crate) fn delta_proj(job: &DeltaJob<'_>, n: usize, o: u64, ys: u64) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    rt.dev.silu_gate = job.silu;
    let Some((_, _, proj)) = delta_mats(rt, job) else {
        return Ok(false);
    };
    rt.dev
        .gemm_dev(proj, o, ys, n)
        .map_err(|err| GemvError::Device(err.msg))
}
