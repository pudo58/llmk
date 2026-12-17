use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::math::{l2_norm, sigmoid, softplus};
use super::state::ExpState;
use super::weights::DeltaWeights;
use crate::norm::rms_norm;

pub fn step(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    w: &DeltaWeights,
    x: &[f32],
) -> Result<Vec<f32>, ExpError> {
    let slot = state.linear_slot[layer]
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không phải DeltaNet")))?;
    let d = cfg.ssm_d;
    let qkv_dim = cfg.qkv_dim();
    let z_dim = cfg.z_dim();
    if w.device && crate::gpu::gpu_on() {
        let mut out = vec![0f32; cfg.hidden];
        let qkv_w = w.qkv.bytes(session);
        let beta_w = w.beta.bytes(session);
        let proj_w = w.proj.bytes(session);
        let DeltaWeights {
            conv,
            norm: norm_w,
            ssm_a,
            dt,
            ..
        } = w;
        if crate::gpu::try_delta(&mut crate::gpu::DeltaJob {
            qkv: qkv_w,
            qkv_rows: qkv_dim + z_dim,
            beta: beta_w,
            beta_rows: cfg.n_v * 2,
            proj: proj_w,
            proj_rows: cfg.hidden,
            x,
            conv,
            conv_k: cfg.ssm_k,
            channels: qkv_dim,
            norm: norm_w,
            dt,
            ssm_a,
            n_qk: cfg.n_qk,
            n_v: cfg.n_v,
            d,
            eps: cfg.eps,
            slot,
            slots: state.ssm_s.len(),
            y: &mut out,
            x_dev: 0,
            inject: None,
            stable: false,
            silu: cfg.silu_gate(),
        })? {
            return Ok(out);
        }
    }
    let mut qkvz = vec![0f32; qkv_dim + z_dim];
    let mut ba = vec![0f32; cfg.n_v * 2];
    w.project(session, x, &mut qkvz, &mut ba, qkv_dim)?;
    let DeltaWeights {
        norm: norm_w,
        ssm_a,
        dt,
        ..
    } = w;
    if ssm_a.len() != cfg.n_v || dt.len() != cfg.n_v {
        return Err(ExpError::Layout(format!("ssm_a/dt lớp {layer}")));
    }
    let mut qkv = qkvz[..qkv_dim].to_vec();
    causal_conv(&w.conv, &mut state.ssm_conv[slot], &mut qkv, cfg.ssm_k, 1)?;
    llmk_cpu::silu_inplace(&mut qkv);
    let q_end = cfg.n_qk * d;
    let k_end = q_end + cfg.n_qk * d;
    for h in 0..cfg.n_qk {
        l2_norm(&mut qkv[h * d..(h + 1) * d], cfg.eps);
        l2_norm(&mut qkv[q_end + h * d..q_end + (h + 1) * d], cfg.eps);
    }
    if norm_w.len() != d {
        return Err(ExpError::Layout(format!("ssm_norm lớp {layer}")));
    }
    let z = &qkvz[qkv_dim..];
    let n_v = cfg.n_v;
    let n_qk = cfg.n_qk;
    if n_qk == 0 {
        return Err(ExpError::Layout(format!("n_qk lớp {layer}")));
    }
    let eps = cfg.eps;
    let mut core = vec![0f32; z_dim];
    // Cổng SiLU (`Gate::Silu`): kernel `gdn` trên card chỉ có cổng sigmoid.
    let silu_gate = cfg.silu_gate();
    let gpu_gdn = !silu_gate
        && gpu_gdn(
            state.ssm_s.len(),
            slot,
            n_qk,
            n_v,
            d,
            eps,
            &qkv,
            z,
            &ba,
            dt,
            ssm_a,
            norm_w,
            &mut core,
        )?;
    let s_ptr = WriteF32(state.ssm_s[slot].as_mut_ptr());
    let core_ptr = WriteF32(core.as_mut_ptr());
    let qkv_ptr = ReadF32(qkv.as_ptr());
    let z_ptr = ReadF32(z.as_ptr());
    let ba_ptr = ReadF32(ba.as_ptr());
    let dt_ptr = ReadF32(dt.as_ptr());
    let a_ptr = ReadF32(ssm_a.as_ptr());
    let norm_ptr = ReadF32(norm_w.as_ptr());
    // GPU giữ state trên card. CPU chỉ chạy khi card không nhận head này.
    if !gpu_gdn {
        llmk_cpu::parallel_for(n_v, &|start, end| {
            for h in start..end {
                let qk = h % n_qk;
                // SAFETY: mỗi `h` ghi đúng `s[h*d*d ..]` và `core[h*d ..]`; không chồng.
                // Buffer sống đến khi `parallel_for` trả về.
                unsafe {
                    let beta = sigmoid(*ba_ptr.get().add(h));
                    let g = softplus(*ba_ptr.get().add(n_v + h) + *dt_ptr.get().add(h))
                        * *a_ptr.get().add(h);
                    let s = std::slice::from_raw_parts_mut(s_ptr.get().add(h * d * d), d * d);
                    let o = std::slice::from_raw_parts_mut(core_ptr.get().add(h * d), d);
                    let q = std::slice::from_raw_parts(qkv_ptr.get().add(qk * d), d);
                    let k = std::slice::from_raw_parts(qkv_ptr.get().add(q_end + qk * d), d);
                    let v = std::slice::from_raw_parts(qkv_ptr.get().add(k_end + h * d), d);
                    let zh = std::slice::from_raw_parts(z_ptr.get().add(h * d), d);
                    let w = std::slice::from_raw_parts(norm_ptr.get(), d);
                    apply_head(q, k, v, zh, g, beta, s, o, w, eps, silu_gate);
                }
            }
        });
    }
    let mut out = vec![0f32; cfg.hidden];
    w.proj.gemv(session, &core, &mut out)?;
    Ok(out)
}

/// DeltaNet với `x` đã nằm trên card (mixed của HC, L1). Đọc kèm `inject` ở lần đợi
/// phase 1; đầu ra ở lại card và trả con trỏ device. `None` khi card không nhận lớp này.
/// `w` sống suốt model nên runtime ghim được trọng số conv lên card (L5).
pub fn step_dev(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &DeltaWeights,
    x_dev: u64,
    inject: &mut [f32],
) -> Result<Option<u64>, ExpError> {
    let slot = state.linear_slot[layer]
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không phải DeltaNet")))?;
    let d = cfg.ssm_d;
    let qkv_dim = cfg.qkv_dim();
    let z_dim = cfg.z_dim();
    if !w.device {
        return Ok(None);
    }
    crate::gpu::try_delta_dev(&mut crate::gpu::DeltaJob {
        qkv: w.qkv.bytes(session),
        qkv_rows: qkv_dim + z_dim,
        beta: w.beta.bytes(session),
        beta_rows: cfg.n_v * 2,
        proj: w.proj.bytes(session),
        proj_rows: cfg.hidden,
        x: &[],
        conv: &w.conv,
        conv_k: cfg.ssm_k,
        channels: qkv_dim,
        norm: &w.norm,
        dt: &w.dt,
        ssm_a: &w.ssm_a,
        n_qk: cfg.n_qk,
        n_v: cfg.n_v,
        d,
        eps: cfg.eps,
        slot,
        slots: state.ssm_s.len(),
        y: &mut [],
        x_dev,
        inject: Some(inject),
        stable: true,
        silu: cfg.silu_gate(),
    })
    .map_err(ExpError::from)
}

/// M4: đường DeltaNet hai lượt cho prefill theo lô. Bước 3: mặc định bật từ khi cả prompt đi
/// một lô (`linear_ms` 2,85 s → 1,02 s ở 400 token, 28,6 s → 10,3 s ở 4.000 token; token sinh ra
/// không đổi). `LLMK_GPU_DELTANET=0` tắt.
pub fn chunk_on() -> bool {
    llmk_env::GPU_DELTANET.on()
}

pub(super) fn chunk_job<'a>(
    session: &'a Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &'a DeltaWeights,
    x_dev: u64,
) -> Option<crate::gpu::DeltaJob<'a>> {
    let slot = state.linear_slot[layer]?;
    let d = cfg.ssm_d;
    if !w.device {
        return None;
    }
    Some(crate::gpu::DeltaJob {
        qkv: w.qkv.bytes(session),
        qkv_rows: cfg.qkv_dim() + cfg.z_dim(),
        beta: w.beta.bytes(session),
        beta_rows: cfg.n_v * 2,
        proj: w.proj.bytes(session),
        proj_rows: cfg.hidden,
        x: &[],
        conv: &w.conv,
        conv_k: cfg.ssm_k,
        channels: cfg.qkv_dim(),
        norm: &w.norm,
        dt: &w.dt,
        ssm_a: &w.ssm_a,
        n_qk: cfg.n_qk,
        n_v: cfg.n_v,
        d,
        eps: cfg.eps,
        slot,
        slots: state.ssm_s.len(),
        y: &mut [],
        x_dev,
        inject: None,
        stable: true,
        silu: cfg.silu_gate(),
    })
}

/// M4: lớp này chạy được hai lượt trên card (trọng số đã nằm trên card).
pub fn chunk_ready(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &DeltaWeights,
) -> bool {
    chunk_job(session, cfg, state, layer, w, 1).is_some_and(|job| crate::gpu::delta_ready(&job))
}

/// M4 lượt 1: `ba` của một token vào `out` trên card, không đợi.
pub fn chunk_ba(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &DeltaWeights,
    x_dev: u64,
    out: u64,
) -> Result<(), ExpError> {
    let job = chunk_job(session, cfg, state, layer, w, x_dev)
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không chạy được DeltaNet lô")))?;
    if !crate::gpu::delta_ba(&job, out)? {
        return Err(ExpError::Layout(format!(
            "DeltaNet lô lớp {layer} rời card"
        )));
    }
    Ok(())
}

/// D5: lượt 1 của cả lô bằng GEMM: `ba` vào `ba_out`, `qkv` vào `qkv_out`, không đợi. `x_dev`
/// là `[n, hidden]` liền nhau. `false`: lớp này không có GEMM, caller chạy `chunk_ba` từng token.
pub fn chunk_pre(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &DeltaWeights,
    (x_dev, n): (u64, usize),
    (ba_out, qkv_out): (u64, u64),
) -> Result<bool, ExpError> {
    let Some(job) = chunk_job(session, cfg, state, layer, w, x_dev) else {
        return Ok(false);
    };
    Ok(crate::gpu::delta_pre(&job, n, ba_out, qkv_out)?)
}

/// Số hàng của `qkv · x` mỗi token (`chunk_pre`).
pub fn qkv_rows(cfg: &ExpConfig) -> usize {
    cfg.qkv_dim() + cfg.z_dim()
}

/// M4 lượt 2: phần tuần tự của một token từ `ba` đã đọc; trả con trỏ device đầu ra.
#[allow(clippy::too_many_arguments)]
pub fn chunk_tail(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &DeltaWeights,
    x_dev: u64,
    ba: &[f32],
    qkv_pre: u64,
    o_out: u64,
) -> Result<u64, ExpError> {
    let job = chunk_job(session, cfg, state, layer, w, x_dev)
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không chạy được DeltaNet lô")))?;
    crate::gpu::delta_tail(&job, ba, qkv_pre, o_out)?
        .ok_or_else(|| ExpError::Layout(format!("DeltaNet lô lớp {layer} rời card")))
}

/// D5: phần tuần tự của cả lô trong một lần gọi, `proj` hoãn cho `chunk_proj`. `ba` là
/// `[n, 2·n_v]`, `qkv_pre` do `chunk_pre` ghi, đầu vào `proj` của từng token vào `o`.
#[allow(clippy::too_many_arguments)]
pub fn chunk_tails(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &DeltaWeights,
    ba: &[f32],
    n: usize,
    (qkv_pre, o): (u64, u64),
) -> Result<(), ExpError> {
    let run = chunk_job(session, cfg, state, layer, w, qkv_pre)
        .map(|job| crate::gpu::delta_tails(&job, ba, n, qkv_pre, o))
        .transpose()?;
    if run != Some(true) {
        return Err(ExpError::Layout(format!(
            "DeltaNet lô lớp {layer} rời card"
        )));
    }
    Ok(())
}

/// D5: `proj` của lớp chạy được một GEMM cho cả lô (`chunk_proj`).
pub fn chunk_proj_ready(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &DeltaWeights,
) -> bool {
    chunk_job(session, cfg, state, layer, w, 1)
        .is_some_and(|job| crate::gpu::delta_proj_ready(&job))
}

/// D5: `proj` của cả lô sau vòng token: `o` (`[n, n_v·d]`, do `chunk_tail` ghi khi nhận
/// `o_out`) thành `ys` (`[n, hidden]`), không đợi.
#[allow(clippy::too_many_arguments)]
pub fn chunk_proj(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &DeltaWeights,
    n: usize,
    (o, ys): (u64, u64),
) -> Result<(), ExpError> {
    let run = chunk_job(session, cfg, state, layer, w, o)
        .map(|job| crate::gpu::delta_proj(&job, n, o, ys))
        .transpose()?;
    if run != Some(true) {
        return Err(ExpError::Layout(format!(
            "proj DeltaNet lô lớp {layer} rời card"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn gpu_gdn(
    slots: usize,
    slot: usize,
    n_qk: usize,
    n_v: usize,
    d: usize,
    eps: f32,
    qkv: &[f32],
    z: &[f32],
    ba: &[f32],
    dt: &[f32],
    ssm_a: &[f32],
    norm_w: &[f32],
    core: &mut [f32],
) -> Result<bool, ExpError> {
    if !crate::gpu::gpu_on() {
        return Ok(false);
    }
    let q_end = n_qk * d;
    let k_end = q_end + n_qk * d;
    if qkv.len() < k_end + n_v * d || z.len() != n_v * d || ba.len() != n_v * 2 {
        return Ok(false);
    }
    let mut beta_h = vec![0f32; n_v];
    let mut g_h = vec![0f32; n_v];
    for h in 0..n_v {
        beta_h[h] = sigmoid(ba[h]);
        g_h[h] = softplus(ba[n_v + h] + dt[h]) * ssm_a[h];
    }
    crate::gpu::try_gdn(&mut crate::gpu::GdnJob {
        slot,
        slots,
        n_qk,
        d,
        eps,
        q: &qkv[..q_end],
        k: &qkv[q_end..k_end],
        v: &qkv[k_end..k_end + n_v * d],
        z,
        g: &g_h,
        beta: &beta_h,
        norm: norm_w,
        out: core,
    })
    .map_err(ExpError::from)
}

/// State lưu hàng `j` liền nhau: `s[j * d + i] = S[i][j]`. Đọc `o` sau khi cập nhật, scale `1/√d`.
pub fn gdn(q: &[f32], k: &[f32], v: &[f32], g: f32, beta: f32, s: &mut [f32], o: &mut [f32]) {
    let d = q.len();
    debug_assert_eq!(k.len(), d);
    debug_assert_eq!(v.len(), d);
    debug_assert_eq!(s.len(), d * d);
    debug_assert_eq!(o.len(), d);
    let decay = g.exp();
    for value in s.iter_mut() {
        *value *= decay;
    }
    let mut delta = vec![0f32; d];
    for (j, slot) in delta.iter_mut().enumerate() {
        let row = &s[j * d..(j + 1) * d];
        let mut sum = 0.0f32;
        for (cell, k_i) in row.iter().zip(k) {
            sum += cell * k_i;
        }
        *slot = (v[j] - sum) * beta;
    }
    for (j, &dj) in delta.iter().enumerate() {
        let row = &mut s[j * d..(j + 1) * d];
        for (cell, k_i) in row.iter_mut().zip(k) {
            *cell += k_i * dj;
        }
    }
    let scale = 1.0 / (d as f32).sqrt();
    for (j, slot) in o.iter_mut().enumerate() {
        let row = &s[j * d..(j + 1) * d];
        let mut sum = 0.0f32;
        for (cell, q_i) in row.iter().zip(q) {
            sum += cell * q_i;
        }
        *slot = sum * scale;
    }
}

/// Đọc chia cho các head. Không ai ghi vào vùng này trong lúc chạy song song.
#[derive(Clone, Copy)]
struct ReadF32(*const f32);
unsafe impl Send for ReadF32 {}
unsafe impl Sync for ReadF32 {}

impl ReadF32 {
    fn get(self) -> *const f32 {
        self.0
    }
}

/// Ghi chia cho các head. Mỗi head một khoảng chỉ số không chồng.
#[derive(Clone, Copy)]
struct WriteF32(*mut f32);
unsafe impl Send for WriteF32 {}
unsafe impl Sync for WriteF32 {}

impl WriteF32 {
    fn get(self) -> *mut f32 {
        self.0
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    z: &[f32],
    g: f32,
    beta: f32,
    s: &mut [f32],
    o: &mut [f32],
    norm_w: &[f32],
    eps: f32,
    silu_gate: bool,
) {
    gdn(q, k, v, g, beta, s, o);
    let mut normed = vec![0f32; o.len()];
    if rms_norm(o, norm_w, eps, &mut normed).is_ok() {
        let mut gate = z.to_vec();
        if silu_gate {
            llmk_cpu::silu_inplace(&mut gate);
        } else {
            llmk_cpu::sigmoid_inplace(&mut gate);
        }
        for (slot, (norm, gate)) in o.iter_mut().zip(normed.iter().zip(&gate)) {
            *slot = norm * gate;
        }
    }
}

pub fn causal_conv(
    weight: &[f32],
    history: &mut [f32],
    current: &mut [f32],
    kernel: usize,
    dilation: usize,
) -> Result<(), ExpError> {
    let channels = current.len();
    let hist = kernel.saturating_sub(1).saturating_mul(dilation.max(1));
    if history.len() != hist * channels || kernel == 0 {
        return Err(ExpError::Layout("state conv".into()));
    }
    if weight.len() < kernel * channels {
        return Err(ExpError::Layout("conv ngắn hơn kernel".into()));
    }
    let mut out = vec![0f32; channels];
    for c in 0..channels {
        let mut sum = 0.0f32;
        for k in 0..kernel {
            let lag = (kernel - 1 - k) * dilation.max(1);
            let sample = if lag == 0 {
                current[c]
            } else {
                history[(hist - lag) * channels + c]
            };
            sum += weight[k + kernel * c] * sample;
        }
        out[c] = sum;
    }
    if hist > 0 {
        history.copy_within(channels.., 0);
        let tail = history.len() - channels;
        history[tail..].copy_from_slice(current);
    }
    current.copy_from_slice(&out);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_update_matches_the_delta_rule() {
        let q = [1.0, 0.0];
        let k = [1.0, 0.0];
        let v = [0.0, 1.0];
        let mut s = vec![0f32; 4];
        let mut o = [0.0; 2];
        gdn(&q, &k, &v, 0.0, 1.0, &mut s, &mut o);
        let scale = 1.0 / 2.0f32.sqrt();
        assert!((o[0]).abs() < 1e-6);
        assert!((o[1] - scale).abs() < 1e-5);
        // S[i=0][j=1] = 1 nằm ở hàng j=1, cột i=0.
        assert!((s[2] - 1.0).abs() < 1e-6);
        let q2 = [0.0, 1.0];
        let k2 = [0.0, 1.0];
        let v2 = [1.0, 0.0];
        gdn(&q2, &k2, &v2, 0.0, 1.0, &mut s, &mut o);
        assert!((o[0] - scale).abs() < 1e-5);
        assert!(o[1].abs() < 1e-5);
    }
}
