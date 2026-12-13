//! Cache VRAM: resident ghim một lần, expert theo khóa, một buffer cho gate/up/down.

use std::collections::HashMap;
use std::io::Write;

use llmk_core::{ExpertKey, GgmlType, Session};
use llmk_cpu::{GemvDType, GemvError};

use super::drv::{CUDA_OOM, DevKind, DevMat, Device, GdnLaunch, HcLaunch, MmaJob, MoeLaunch};
use super::pack::pack_f16;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{
    AttnJob, DeltaJob, ExpertHold, ExpertJob, GdnJob, GpuError, HcJob, MatSpec, RESERVE,
    SharedMats, lock, mat_device_bytes, resident_mats, vram_layout,
};

const SSM_BUDGET: u64 = 64 * 1024 * 1024;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static PACK_US: AtomicU64 = AtomicU64::new(0);
static GEMV_US: AtomicU64 = AtomicU64::new(0);
static GEMV_N: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static EVICT: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);

pub(crate) fn profile_note() -> String {
    let hits = HITS.swap(0, Relaxed);
    let misses = MISSES.swap(0, Relaxed);
    let pack_us = PACK_US.swap(0, Relaxed);
    let gemv_us = GEMV_US.swap(0, Relaxed);
    let gemv_n = GEMV_N.swap(0, Relaxed);
    let fallback = FALLBACK.swap(0, Relaxed);
    let evict = EVICT.swap(0, Relaxed);
    let wait_us = WAIT_US.swap(0, Relaxed);
    // LLMK_GPU_KERNEL_PROFILE=1: thời gian GPU từng kernel của token vừa xong (đợi card).
    let kprof = lock()
        .as_mut()
        .and_then(|rt| rt.dev.kprof_flush().ok())
        .filter(|s| !s.is_empty())
        .map(|s| format!(" {s}"))
        .unwrap_or_default();
    format!(
        "gpu_hit={hits} gpu_miss={misses} pack_ms={:.1} gemv_n={gemv_n} gemv_ms={:.1} fallback={fallback} evict={evict} wait_ms={:.1}{kprof}",
        pack_us as f64 / 1000.0,
        gemv_us as f64 / 1000.0,
        wait_us as f64 / 1000.0,
    )
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HostKey {
    ptr: usize,
    len: usize,
}

impl HostKey {
    const EMPTY: Self = Self { ptr: 0, len: 0 };

    fn of(bytes: &[u8]) -> Self {
        Self {
            ptr: bytes.as_ptr() as usize,
            len: bytes.len(),
        }
    }
}

#[derive(Clone, Copy)]
struct Loc {
    key: ExpertKey,
    part: usize,
}

struct Mat {
    ptr: u64,
    rows: usize,
    cols: usize,
    kind: DevKind,
}

#[derive(Clone, Copy)]
struct Part {
    offset: usize,
    rows: usize,
    cols: usize,
    kind: u32,
}

struct Slot {
    ptr: u64,
    /// Byte đã cấp cho `ptr`; slot bị đẩy ra được dùng lại khi đủ chỗ.
    bytes: usize,
    host: [HostKey; 3],
    parts: [Part; 3],
    last: u64,
    users: u32,
}

pub(crate) struct Runtime {
    dev: Device,
    name: String,
    resident: HashMap<HostKey, Mat>,
    experts: HashMap<ExpertKey, Slot>,
    by_host: HashMap<HostKey, Loc>,
    cap: usize,
    /// VRAM đã hết chỗ một lần: từ đó expert mới luôn dùng lại slot cũ.
    full: bool,
    clock: u64,
    ssm: u64,
    ssm_bytes: usize,
    gdn_cpu: bool,
    conv: u64,
    conv_bytes: usize,
    /// Vector f32 nhỏ (trọng số RMS của HC) ghim theo con trỏ host, chép lên một lần.
    vecs: HashMap<HostKey, u64>,
    /// L16: bảng expert trên card, `ETAB_LAYERS` × `ETAB_EXPERTS` ô 32 byte (gate, up, down, 0).
    /// 0 khi chưa cấp; cấp và dựng lại toàn bộ ở lần `moe_gpu_dev` đầu.
    etab: u64,
    /// Ô bảng đổi từ lần ghi trước (chỉ số ô, nội dung). Ghi trước `moe_route` kế, sau khi
    /// stream tính đợi copy expert.
    etab_pending: Vec<(usize, [u64; 4])>,
    /// Bước 2: `dev_alloc` đã gỡ expert để lấy chỗ cho activation prefill; `dev_free` kế
    /// mở lại sức chứa (`full = false`) để cache card lớn lại khi decode.
    shrunk: bool,
}

pub(crate) fn attach(session: &Session) -> Result<(), GpuError> {
    let layout = vram_layout(session.index()).map_err(GpuError::msg)?;
    let dev = Device::open()?;
    let (free, _) = dev.mem_info()?;
    let budget = free.saturating_sub(RESERVE);
    if layout.pinned > budget {
        return Err(GpuError::msg(format!(
            "VRAM còn {free} byte, phần resident cần {} cộng {} byte đệm",
            layout.pinned, RESERVE
        )));
    }
    let name = dev.name()?;
    let mats = resident_mats(session.index()).map_err(GpuError::msg)?;
    let mut rt = Runtime {
        dev,
        name,
        resident: HashMap::with_capacity(mats.len()),
        experts: HashMap::new(),
        by_host: HashMap::new(),
        cap: 0,
        full: false,
        clock: 0,
        ssm: 0,
        ssm_bytes: 0,
        gdn_cpu: false,
        conv: 0,
        conv_bytes: 0,
        vecs: HashMap::new(),
        etab: 0,
        etab_pending: Vec::new(),
        shrunk: false,
    };
    rt.pin(session, &mats)?;
    let (free, _) = rt.dev.mem_info()?;
    rt.cap = usize::try_from(
        free.saturating_sub(RESERVE)
            .saturating_sub(SSM_BUDGET)
            .checked_div(layout.slot)
            .unwrap_or(0),
    )
    .unwrap_or(0);
    eprintln!(
        "llmk: GPU {}, ghim {:.2} GiB, {} slot expert (Q4/Q6 giữ byte lượng tử)",
        rt.name,
        layout.pinned as f64 / (1u64 << 30) as f64,
        rt.cap
    );
    let _ = std::io::stderr().flush();
    *lock() = Some(rt);
    Ok(())
}

pub(crate) fn try_gemv(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<bool, GemvError> {
    let waited = std::time::Instant::now();
    let mut slot = lock();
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

pub(crate) fn hold_expert(job: ExpertJob<'_>) -> Result<Option<ExpertHold>, GemvError> {
    if !gpu_on() {
        return Ok(None);
    }
    let Some(parts) = parts_of(&job).map_err(|err| GemvError::Device(err.msg))? else {
        return Ok(None);
    };
    if let Some(hold) = rebind_hit(&job).map_err(|err| GemvError::Device(err.msg))? {
        HITS.fetch_add(1, Relaxed);
        return Ok(Some(hold));
    }
    MISSES.fetch_add(1, Relaxed);
    insert_expert(&job, parts).map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn release_expert(key: ExpertKey) {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return;
    };
    if let Some(expert) = rt.experts.get_mut(&key) {
        expert.users = expert.users.saturating_sub(1);
    }
}

pub(crate) fn gpu_is_on() -> bool {
    lock().is_some()
}

fn gpu_on() -> bool {
    gpu_is_on()
}

pub(crate) fn lookup_shared(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    intermediate: usize,
    hidden: usize,
) -> Option<SharedMats> {
    let slot = lock();
    let rt = slot.as_ref()?;
    let gate = rt.resident_mat(gate, intermediate, hidden)?;
    let up = rt.resident_mat(up, intermediate, hidden)?;
    let down = rt.resident_mat(down, hidden, intermediate)?;
    Some((gate, up, down))
}

/// Expert `key` đang nằm trên card.
pub(crate) fn expert_cached(key: ExpertKey) -> bool {
    lock()
        .as_ref()
        .is_some_and(|rt| rt.experts.contains_key(&key))
}

/// Xếp MoE của các expert đã trên card (`keys`, có thể rỗng) và shared lên stream, không đợi.
/// `None` khi card không nhận. Caller giữ `ExpertHold` của `keys` đến `moe_routed_finish`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_routed_begin(
    keys: &[ExpertKey],
    weights: &[f32],
    x: &[f32],
    x_dev: u64,
    hidden: usize,
    intermediate: usize,
    shared: Option<(SharedMats, f32)>,
) -> Result<Option<u64>, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    if keys.len() != weights.len() || (keys.is_empty() && shared.is_none()) {
        return Ok(None);
    }
    let mut gates = Vec::with_capacity(keys.len());
    let mut ups = Vec::with_capacity(keys.len());
    let mut downs = Vec::with_capacity(keys.len());
    for key in keys {
        let Some(expert) = rt.experts.get(key) else {
            return Ok(None);
        };
        let base = expert.ptr;
        let parts = expert.parts;
        for (index, dest) in [&mut gates, &mut ups, &mut downs].into_iter().enumerate() {
            let part = parts[index];
            let kind = match part.kind {
                0 => DevKind::Q4,
                1 => DevKind::Q6,
                _ => return Ok(None),
            };
            dest.push(DevMat {
                ptr: base.saturating_add(part.offset as u64),
                rows: part.rows,
                cols: part.cols,
                kind,
            });
        }
    }
    let (shared, gain) = match shared {
        Some((mats, gain)) => (Some(mats), gain),
        None => (None, 0.0),
    };
    let started = std::time::Instant::now();
    let y = rt
        .dev
        .moe_enqueue(&MoeLaunch {
            gates: &gates,
            ups: &ups,
            downs: &downs,
            weights,
            shared,
            shared_gain: gain,
            x,
            x_dev,
            hidden,
            intermediate,
        })
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add((keys.len() * 3 + 3) as u64, Relaxed);
    Ok(Some(y))
}

/// Prefill theo lô (M2): xem `Device::multi_begin`. `None` khi GPU tắt.
pub(crate) fn multi_begin(
    x: &[f32],
    hidden: usize,
    inter: usize,
) -> Result<Option<u64>, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    rt.dev
        .multi_begin(x, hidden, inter)
        .map(Some)
        .map_err(|err| GemvError::Device(err.msg))
}

/// Xếp expert `key` (đã giữ trên card) cho hàng `at .. at + k`. `false` khi expert không ở card
/// hoặc kiểu không phải Q4_K/Q6_K.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multi_expert(
    base: u64,
    rows: usize,
    key: ExpertKey,
    at: usize,
    k: usize,
    hidden: usize,
    inter: usize,
) -> Result<bool, GemvError> {
    if !hidden.is_multiple_of(256) || !inter.is_multiple_of(256) {
        return Ok(false);
    }
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let Some(expert) = rt.experts.get(&key) else {
        return Ok(false);
    };
    let base_ptr = expert.ptr;
    let parts = expert.parts;
    let mut mats = [DevMat {
        ptr: 0,
        rows: 0,
        cols: 0,
        kind: DevKind::Q4,
    }; 3];
    for (index, dest) in mats.iter_mut().enumerate() {
        let part = parts[index];
        let kind = match part.kind {
            0 => DevKind::Q4,
            1 => DevKind::Q6,
            _ => return Ok(false),
        };
        *dest = DevMat {
            ptr: base_ptr.saturating_add(part.offset as u64),
            rows: part.rows,
            cols: part.cols,
            kind,
        };
    }
    rt.dev
        .multi_expert(base, rows, mats, at, k, hidden, inter)
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(true)
}

/// M3: kết quả router hoãn (xem `Device::route_slots_read`).
pub(crate) fn route_slot_bytes() -> usize {
    lock().as_ref().map_or(0, |rt| rt.dev.route_slot_bytes())
}

pub(crate) fn set_route_defer(ptr: u64) {
    if let Some(rt) = lock().as_ref() {
        rt.dev.set_route_defer(ptr);
    }
}

pub(crate) fn route_slots_read(
    base: u64,
    rbs: &mut [[u32; 25]],
    inject: &mut [f32],
    mixed: &mut [f32],
) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    let started = std::time::Instant::now();
    let result = rt
        .dev
        .route_slots_read(base, rbs, inject, mixed)
        .map_err(|err| GemvError::Device(err.msg));
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    result
}

/// Xem `Device::copy_fence`.
pub(crate) fn copy_fence(freeze: bool) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    rt.dev
        .copy_fence(freeze)
        .map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn multi_finish(
    base: u64,
    hidden: usize,
    inter: usize,
    out: &mut [f32],
) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    let started = std::time::Instant::now();
    let result = rt
        .dev
        .multi_finish(base, hidden, inter, out)
        .map_err(|err| GemvError::Device(err.msg));
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    result
}

/// Đợi MoE đã xếp bằng `moe_routed_begin` và đọc kết quả.
pub(crate) fn moe_routed_finish(src: u64, y: &mut [f32]) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa MoE".into()));
    };
    let started = std::time::Instant::now();
    rt.dev
        .finish_into(src, y)
        .map_err(|err| GemvError::Device(err.msg))?;
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(())
}

pub(crate) fn try_gdn(job: &mut GdnJob<'_>) -> Result<bool, GemvError> {
    let mut slot = lock();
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
        return Err(GemvError::Device("state DeltaNet lệch slot".into()));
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

fn delta_impl(job: &mut DeltaJob<'_>) -> Result<Option<u64>, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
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
        return Err(GemvError::Device("state DeltaNet lệch slot".into()));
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

fn sigmoid_exact(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

fn softplus_exact(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

pub(crate) fn try_hc(job: &mut HcJob<'_>) -> Result<bool, GemvError> {
    let mut slot = lock();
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

pub(crate) fn try_gemv_many(
    weights: &[(&[u8], usize)],
    x: &[f32],
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    let mut slot = lock();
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

/// Residual HC trên card: ghi (đầu token, sau PLE), đọc về host (PLE, kiểm tra).
pub(crate) fn res_write(data: &[f32]) -> Result<bool, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    rt.dev
        .res_write(data)
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(true)
}

/// Buffer device `bytes` byte cho residual/đầu ra MoE của prefill theo lô.
pub(crate) fn dev_alloc(bytes: usize) -> Result<u64, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt".into()));
    };
    // Bước 2: lô prefill lớn (2k-4k token) cần thêm vài trăm MB activation. Khi card đã đầy
    // expert, tạm gỡ expert LRU không ai giữ cho tới khi cấp được.
    loop {
        match rt.dev.alloc(bytes) {
            Ok(ptr) => return Ok(ptr),
            Err(err) if err.code == CUDA_OOM => {
                if !rt.evict_one() {
                    return Err(GemvError::Device(err.msg));
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(err) => return Err(GemvError::Device(err.msg)),
        }
    }
}

pub(crate) fn dev_free(ptr: u64) {
    let mut slot = lock();
    if let Some(rt) = slot.as_mut() {
        rt.dev.free_ptr(ptr);
        if rt.shrunk {
            rt.shrunk = false;
            rt.full = false;
        }
    }
}

/// Số slot expert tối đa trên card (0 khi card tắt).
pub(crate) fn expert_slots() -> usize {
    lock().as_ref().map_or(0, |rt| rt.cap)
}

pub(crate) fn res_swap(ptr: u64, cap: usize) -> Result<(u64, usize), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    rt.dev
        .res_swap(ptr, cap)
        .map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn dev_copy(dst: u64, src: u64, bytes: usize) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    rt.dev
        .dtod(dst, src, bytes)
        .map_err(|err| GemvError::Device(err.msg))
}

fn delta_mats(rt: &Runtime, job: &DeltaJob<'_>) -> Option<(DevMat, DevMat, DevMat)> {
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

/// M4: lớp DeltaNet này chạy được đường hai lượt (mọi ma trận đã ở trên card).
pub(crate) fn delta_ready(job: &DeltaJob<'_>) -> bool {
    let slot = lock();
    slot.as_ref()
        .is_some_and(|rt| delta_mats(rt, job).is_some())
}

/// M4 lượt 1: `ba = beta · x` của một token, ghi vào `out` trên card, không đợi.
pub(crate) fn delta_ba(job: &DeltaJob<'_>, out: u64) -> Result<bool, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let Some((_, beta, _)) = delta_mats(rt, job) else {
        return Ok(false);
    };
    rt.dev
        .gemv_dev(beta, job.x_dev, out)
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(true)
}

/// M4 lượt 2: qkv/conv/silu/L2/GDN/proj của một token từ `ba` đã đọc cả lô; đầu ra ở lại card.
pub(crate) fn delta_tail(job: &DeltaJob<'_>, ba: &[f32]) -> Result<Option<u64>, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let Some((qkv, _, proj)) = delta_mats(rt, job) else {
        return Ok(None);
    };
    if ba.len() != job.beta_rows {
        return Err(GemvError::Device("ba lệch kích thước".into()));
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
        return Err(GemvError::Device("state DeltaNet lệch slot".into()));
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
        )
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(Some(y))
}

pub(crate) fn hc_inject_ptr() -> u64 {
    let slot = lock();
    slot.as_ref().map_or(0, |rt| rt.dev.hc_inject())
}

pub(crate) fn dev_read(src: u64, out: &mut [f32]) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    rt.dev
        .read_f32(src, out)
        .map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn res_read(out: &mut [f32]) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa token".into()));
    };
    rt.dev
        .res_read(out)
        .map_err(|err| GemvError::Device(err.msg))
}

/// `HC_MIX` trên residual đang ở card. `Some(con trỏ mixed)` khi đã xếp; `None` khi
/// trọng số không nằm trên card (caller dùng đường host).
pub(crate) fn hc_res(job: &super::HcResJob<'_>) -> Result<Option<u64>, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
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
    job: &super::HcResJob<'_>,
    res: &[u64],
    out: (u64, usize, u64, usize),
) -> Result<bool, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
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
            res, norm_dev, down, up, job.hc, job.hidden, job.rank, job.eps, out,
        ) {
            Ok(()) => return Ok(true),
            Err(err) if err.code == CUDA_OOM => {
                if !rt.evict_one() {
                    return Ok(false);
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(err) => return Err(GemvError::Device(err.msg)),
        }
    }
}

/// Bước 9: xem `Device::gemv_rows_dev`.
pub(crate) fn try_gemv_rows_dev(
    weights: &[(&[u8], usize)],
    cols: usize,
    x: (u64, usize, usize),
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    let mut slot = lock();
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
                if !rt.evict_one() {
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

/// Đợi card, đọc `inject` và (nếu cần) `mixed` của lần `hc_res` gần nhất.
pub(crate) fn mix_read(inject: &mut [f32], mixed: Option<&mut [f32]>) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa token".into()));
    };
    rt.dev
        .mix_read(inject, mixed)
        .map_err(|err| GemvError::Device(err.msg))
}

/// `R[s] += (src + extra) * gains[s]` trên card. `src = 0` thì khối lấy từ `host`.
pub(crate) fn combine(
    src: u64,
    host: Option<&[f32]>,
    extra: Option<&[f32]>,
    gains: &[f32],
    hidden: usize,
) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa token".into()));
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
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    loop {
        match rt
            .dev
            .hcb_combine(res, src, extra, flags, host, gains, hidden)
        {
            Ok(()) => return Ok(()),
            Err(err) if err.code == CUDA_OOM => {
                if !rt.evict_one() {
                    return Err(GemvError::Device(err.msg));
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(err) => return Err(GemvError::Device(err.msg)),
        }
    }
}

/// L11: attention decode trên card. `None` khi trọng số không resident.
pub(crate) fn try_attn_dev(job: &mut AttnJob<'_>) -> Result<Option<u64>, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    rt.attn_dev(job).map_err(|err| GemvError::Device(err.msg))
}

/// Như `try_gemv_many` nhưng `x` là con trỏ device (`cols` f32).
pub(crate) fn try_gemv_many_dev(
    weights: &[(&[u8], usize)],
    x_dev: u64,
    cols: usize,
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    let mut slot = lock();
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
    let mut slot = lock();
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
                if !rt.evict_one() {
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
    let mut slot = lock();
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

fn copied_resident(rt: &Runtime, bytes: &[u8]) -> Option<DevMat> {
    let mat = rt.resident.get(&HostKey::of(bytes))?;
    Some(DevMat {
        ptr: mat.ptr,
        rows: mat.rows,
        cols: mat.cols,
        kind: mat.kind,
    })
}

fn rebind_hit(job: &ExpertJob<'_>) -> Result<Option<ExpertHold>, GpuError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    if !rt.experts.contains_key(&job.key) {
        return Ok(None);
    }
    let hosts = host_keys(job)?;
    rt.bind_hosts(job.key, hosts);
    let last = rt.tick();
    let expert = rt.experts.get_mut(&job.key).expect("expert vừa kiểm tra");
    expert.last = last;
    expert.users = expert.users.saturating_add(1);
    Ok(Some(ExpertHold { key: job.key }))
}

fn insert_expert(job: &ExpertJob<'_>, parts: [Part; 3]) -> Result<Option<ExpertHold>, GpuError> {
    let hosts = host_keys(job)?;
    let bytes = job.blob.len();
    let raw = job.blob;
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    if rt.experts.contains_key(&job.key) {
        rt.bind_hosts(job.key, hosts);
        let last = rt.tick();
        let expert = rt.experts.get_mut(&job.key).expect("expert vừa thấy");
        expert.last = last;
        expert.users = expert.users.saturating_add(1);
        return Ok(Some(ExpertHold { key: job.key }));
    }
    // Cache đầy: lấy luôn vùng nhớ của expert ít dùng nhất. `cuMemFree` đồng bộ cả card;
    // copy vào slot cũ chỉ chạy sau các kernel đã xếp (xem `Device::upload_queued`).
    let reused = rt.reuse_slot(bytes);
    let mut tries = 0;
    let mut slot_bytes = bytes;
    let ptr = if let Some((ptr, cap)) = reused {
        slot_bytes = cap;
        ptr
    } else {
        loop {
            if tries == 8 {
                note_oom();
                return Ok(None);
            }
            tries += 1;
            if !rt.make_room(bytes)? {
                note_oom();
                return Ok(None);
            }
            match rt.dev.alloc(bytes) {
                Ok(ptr) => break ptr,
                Err(err) if err.code == CUDA_OOM => {
                    if !rt.evict_one() {
                        note_oom();
                        return Ok(None);
                    }
                }
                Err(err) => return Err(err),
            }
        }
    };
    if let Err(err) = rt.dev.upload_queued(ptr, raw) {
        let _ = rt.dev.sync_copies();
        rt.dev.free_ptr(ptr);
        return Err(err);
    }
    let key = job.key;
    let last = rt.tick();
    rt.experts.insert(
        key,
        Slot {
            ptr,
            bytes: slot_bytes,
            host: [HostKey::EMPTY; 3],
            parts,
            last,
            users: 1,
        },
    );
    rt.etab_note(key, Some((ptr, parts)));
    rt.bind_hosts(key, hosts);
    Ok(Some(ExpertHold { key }))
}

fn note_oom() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        eprintln!("llmk: VRAM hết chỗ cho expert, phần tràn chạy trên CPU");
    });
}

impl Runtime {
    fn pin(&mut self, session: &Session, mats: &[MatSpec]) -> Result<(), GpuError> {
        let mut max_rows = 0usize;
        let mut max_cols = 0usize;
        for mat in mats {
            let raw = session
                .resident_tensor(&mat.name)
                .map_err(|err| GpuError::msg(err.to_string()))?;
            let host = HostKey::of(raw);
            max_rows = max_rows.max(mat.rows);
            max_cols = max_cols.max(mat.cols);
            let bytes = mat_device_bytes(mat.rows, mat.cols, mat.ty).map_err(GpuError::msg)?;
            let quant =
                matches!(mat.ty, GgmlType::Q4K | GgmlType::Q6K) && raw.len() == bytes as usize;
            let (kind, ptr) = if mat.f32_weights {
                if raw.len() != bytes as usize {
                    return Err(GpuError::msg(format!(
                        "{} không phải f32 đủ hàng",
                        mat.name
                    )));
                }
                let ptr = self.dev.alloc(bytes as usize)?;
                if let Err(err) = self.dev.upload(ptr, raw) {
                    self.dev.free_ptr(ptr);
                    return Err(err);
                }
                (DevKind::F32, ptr)
            } else if quant {
                let ptr = self.dev.alloc(bytes as usize)?;
                if let Err(err) = self.dev.upload(ptr, raw) {
                    self.dev.free_ptr(ptr);
                    return Err(err);
                }
                if bytes >= 64 * 1024 * 1024 {
                    eprintln!(
                        "llmk: GPU nạp {} ({:.2} GiB)",
                        mat.name,
                        bytes as f64 / (1u64 << 30) as f64
                    );
                    let _ = std::io::stderr().flush();
                }
                let kind = if mat.ty == GgmlType::Q4K {
                    DevKind::Q4
                } else {
                    DevKind::Q6
                };
                (kind, ptr)
            } else {
                if bytes >= 64 * 1024 * 1024 {
                    eprintln!("llmk: GPU giải {}", mat.name);
                    let _ = std::io::stderr().flush();
                }
                let packed = pack_f16(mat.ty, raw, mat.rows, mat.cols).map_err(GpuError::msg)?;
                let need = packed.len().saturating_mul(2);
                let ptr = self.dev.alloc(need)?;
                if let Err(err) = self.dev.upload(ptr, u16_bytes(&packed)) {
                    self.dev.free_ptr(ptr);
                    return Err(err);
                }
                (DevKind::F16, ptr)
            };
            self.resident.insert(
                host,
                Mat {
                    ptr,
                    rows: mat.rows,
                    cols: mat.cols,
                    kind,
                },
            );
        }
        if max_rows > 0 || max_cols > 0 {
            self.dev
                .reserve(max_cols.saturating_mul(4), max_rows.saturating_mul(4))?;
        }
        Ok(())
    }

    fn launch(
        &mut self,
        weight: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<bool, GpuError> {
        let host = HostKey::of(weight);
        let resident = self.resident.get(&host).map(|mat| DevMat {
            ptr: mat.ptr,
            rows: mat.rows,
            cols: mat.cols,
            kind: mat.kind,
        });
        if let Some(mat) = resident {
            if mat.rows != rows || mat.cols != cols {
                return Ok(false);
            }
            let started = std::time::Instant::now();
            self.dev.gemv_kind(mat, x, y)?;
            GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            GEMV_N.fetch_add(1, Relaxed);
            return Ok(true);
        }
        let expert = self.by_host.get(&host).copied().and_then(|loc| {
            self.experts.get(&loc.key).map(|slot| {
                let part = slot.parts[loc.part];
                DevMat {
                    ptr: slot.ptr.saturating_add(part.offset as u64),
                    rows: part.rows,
                    cols: part.cols,
                    kind: match part.kind {
                        0 => DevKind::Q4,
                        _ => DevKind::Q6,
                    },
                }
            })
        });
        let Some(mat) = expert else {
            return Ok(false);
        };
        if mat.rows != rows || mat.cols != cols {
            return Ok(false);
        }
        let started = std::time::Instant::now();
        self.dev.gemv_kind(mat, x, y)?;
        GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        GEMV_N.fetch_add(1, Relaxed);
        Ok(true)
    }

    fn make_room(&mut self, bytes: usize) -> Result<bool, GpuError> {
        let floor = if self.ssm == 0 && !self.gdn_cpu {
            RESERVE + SSM_BUDGET
        } else {
            RESERVE
        };
        let need = (bytes as u64).saturating_add(floor);
        loop {
            let free = self.dev.mem_info()?.0;
            let over = self.cap == 0 || self.experts.len() >= self.cap;
            if !over && free >= need {
                return Ok(true);
            }
            self.full = true;
            if !self.evict_one() {
                return Ok(false);
            }
        }
    }

    /// Khi cache đã đầy (đủ `cap` expert hoặc VRAM đã hết một lần): gỡ expert LRU không ai
    /// giữ có slot ít nhất `bytes` byte, trả vùng nhớ và sức chứa của nó để dùng lại.
    /// Không giải phóng gì: `cuMemFree` và `cuMemAlloc` mỗi lần miss tốn hàng trăm µs.
    fn reuse_slot(&mut self, bytes: usize) -> Option<(u64, usize)> {
        if self.cap == 0 || (!self.full && self.experts.len() < self.cap) {
            return None;
        }
        let key = self
            .experts
            .iter()
            .filter(|(_, slot)| slot.users == 0 && slot.bytes >= bytes)
            .min_by_key(|(_, slot)| slot.last)
            .map(|(key, _)| *key)?;
        let slot = self.experts.remove(&key)?;
        self.etab_note(key, None);
        for host in slot.host {
            if host.len != 0 && self.by_host.get(&host).is_some_and(|loc| loc.key == key) {
                self.by_host.remove(&host);
            }
        }
        EVICT.fetch_add(1, Relaxed);
        Some((slot.ptr, slot.bytes))
    }

    fn evict_one(&mut self) -> bool {
        let victim = self
            .experts
            .iter()
            .filter(|(_, slot)| slot.users == 0)
            .min_by_key(|(_, slot)| slot.last)
            .map(|(key, _)| *key);
        let Some(key) = victim else {
            return false;
        };
        self.remove_expert(key);
        EVICT.fetch_add(1, Relaxed);
        true
    }

    fn remove_expert(&mut self, key: ExpertKey) {
        let Some(slot) = self.experts.remove(&key) else {
            return;
        };
        self.etab_note(key, None);
        for host in slot.host {
            if host.len == 0 {
                continue;
            }
            if self.by_host.get(&host).is_some_and(|loc| loc.key == key) {
                self.by_host.remove(&host);
            }
        }
        self.dev.free_ptr(slot.ptr);
    }

    fn bind_hosts(&mut self, key: ExpertKey, hosts: [HostKey; 3]) {
        let old = self
            .experts
            .get(&key)
            .map(|slot| slot.host)
            .unwrap_or([HostKey::EMPTY; 3]);
        for host in old {
            if host.len == 0 || hosts.iter().any(|next| next == &host) {
                continue;
            }
            if self.by_host.get(&host).is_some_and(|loc| loc.key == key) {
                self.by_host.remove(&host);
            }
        }
        for (part, host) in hosts.into_iter().enumerate() {
            if host.len == 0 {
                continue;
            }
            if let Some(prev) = self.by_host.insert(host, Loc { key, part })
                && prev.key != key
                && let Some(other) = self.experts.get_mut(&prev.key)
                && other.host[prev.part] == host
            {
                other.host[prev.part] = HostKey::EMPTY;
            }
        }
        if let Some(slot) = self.experts.get_mut(&key) {
            slot.host = hosts;
        }
    }

    fn ensure_ssm(&mut self, slots: usize, n_v: usize, d: usize) -> Result<bool, GpuError> {
        if self.gdn_cpu {
            return Ok(false);
        }
        if self.ssm != 0 {
            return Ok(true);
        }
        let Some(bytes) = n_v
            .checked_mul(d)
            .and_then(|n| n.checked_mul(d))
            .and_then(|n| n.checked_mul(4))
            .and_then(|stride| stride.checked_mul(slots))
        else {
            self.gdn_cpu = true;
            return Ok(false);
        };
        if bytes == 0 {
            self.gdn_cpu = true;
            return Ok(false);
        }
        match self.dev.alloc_zero(bytes) {
            Ok(ptr) => {
                self.ssm = ptr;
                self.ssm_bytes = bytes;
                Ok(true)
            }
            Err(err) => {
                if err.code == CUDA_OOM {
                    self.gdn_cpu = true;
                    Ok(false)
                } else {
                    Err(err)
                }
            }
        }
    }

    fn ensure_conv(
        &mut self,
        slots: usize,
        slot: usize,
        k: usize,
        channels: usize,
    ) -> Result<u64, GpuError> {
        let frames = k.saturating_sub(1);
        if frames == 0 || channels == 0 {
            return Ok(0);
        }
        if slot >= slots {
            return Err(GpuError::msg("slot conv lệch"));
        }
        let bytes = slots
            .saturating_mul(frames)
            .saturating_mul(channels)
            .saturating_mul(4);
        if self.conv == 0 {
            self.conv = self.dev.alloc_zero(bytes)?;
            self.conv_bytes = bytes;
        } else if self.conv_bytes != bytes {
            return Err(GpuError::msg("conv state đổi kích thước"));
        }
        let off = slot
            .saturating_mul(frames)
            .saturating_mul(channels)
            .saturating_mul(4);
        Ok(self.conv + off as u64)
    }

    fn resident_mat(&self, weight: &[u8], rows: usize, cols: usize) -> Option<DevMat> {
        let mat = self.resident.get(&HostKey::of(weight))?;
        if mat.rows != rows || mat.cols != cols {
            return None;
        }
        Some(DevMat {
            ptr: mat.ptr,
            rows: mat.rows,
            cols: mat.cols,
            kind: mat.kind,
        })
    }

    fn attn_dev(&mut self, job: &mut AttnJob<'_>) -> Result<Option<u64>, GpuError> {
        let mut mats = Vec::with_capacity(4);
        for &(weight, rows) in &job.proj {
            let Some(mat) = self.resident_mat(weight, rows, job.hidden) else {
                return Ok(None);
            };
            mats.push(mat);
        }
        let Some(out) = self.resident_mat(job.out, job.hidden, job.n_q * job.head) else {
            return Ok(None);
        };
        let q_norm = self.pinned_vec(job.q_norm)?;
        let k_norm = self.pinned_vec(job.k_norm)?;
        let kv_dim = job.n_kv * job.head;
        let need = job.k_cache.len() / kv_dim.max(1) + 1;
        // KV cache cần chỗ: thiếu VRAM thì đẩy expert LRU ra tới khi đủ.
        loop {
            match self.dev.attn_kv_reserve(job.slot, need, kv_dim) {
                Ok(()) => break,
                Err(err) => {
                    if !self.evict_one() {
                        return Err(err);
                    }
                }
            }
        }
        self.dev
            .attn_kv_sync(job.slot, job.k_cache, job.v_cache, kv_dim)?;
        let y = self.dev.attn_step(&mut super::drv::AttnLaunch {
            mats: [mats[0], mats[1], mats[2], mats[3]],
            out,
            x_dev: job.x_dev,
            q_norm,
            k_norm,
            table: job.table,
            slot: job.slot,
            n_q: job.n_q,
            n_kv: job.n_kv,
            head: job.head,
            eps: job.eps,
            kv_new: job.kv_new,
            inject: job.inject,
            sel: job.sel,
        })?;
        Ok(Some(y))
    }

    /// L16: ghi nhận ô bảng expert đổi (chèn: con trỏ 3 phần; đuổi: 0).
    fn etab_note(&mut self, key: ExpertKey, slot: Option<(u64, [Part; 3])>) {
        let (layer, expert) = (key.layer as usize, key.expert as usize);
        if self.etab == 0 || layer >= ETAB_LAYERS || expert >= ETAB_EXPERTS {
            return;
        }
        let entry = etab_entry(slot);
        self.etab_pending
            .push((layer * ETAB_EXPERTS + expert, entry));
    }

    /// L16: cấp bảng expert (nếu chưa) và dựng lại từ `experts`.
    fn ensure_etab(&mut self) -> Result<(), GpuError> {
        if self.etab != 0 {
            return Ok(());
        }
        let cells = ETAB_LAYERS * ETAB_EXPERTS;
        let mut table = vec![0u64; cells * 4];
        for (key, slot) in &self.experts {
            let (layer, expert) = (key.layer as usize, key.expert as usize);
            if layer < ETAB_LAYERS && expert < ETAB_EXPERTS {
                let at = (layer * ETAB_EXPERTS + expert) * 4;
                table[at..at + 4].copy_from_slice(&etab_entry(Some((slot.ptr, slot.parts))));
            }
        }
        let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ptr = self.dev.alloc(bytes.len())?;
        // Copy expert đang treo phải xong trước khi bảng trỏ vào chúng.
        self.dev.sync_copies()?;
        if let Err(err) = self.dev.upload(ptr, &bytes) {
            self.dev.free_ptr(ptr);
            return Err(err);
        }
        self.etab = ptr;
        self.etab_pending.clear();
        self.vecs.insert(HostKey::of(&ETAB_KEY[..]), ptr);
        Ok(())
    }

    /// Con trỏ device của vector `bytes`; chép lên ở lần đầu thấy con trỏ host này.
    fn pinned_vec(&mut self, bytes: &[u8]) -> Result<u64, GpuError> {
        let key = HostKey::of(bytes);
        if let Some(&ptr) = self.vecs.get(&key) {
            return Ok(ptr);
        }
        let ptr = self.dev.alloc(bytes.len())?;
        if let Err(err) = self.dev.upload(ptr, bytes) {
            self.dev.free_ptr(ptr);
            return Err(err);
        }
        self.vecs.insert(key, ptr);
        Ok(ptr)
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let ptrs: Vec<u64> = self
            .resident
            .values()
            .map(|mat| mat.ptr)
            .chain(self.experts.values().map(|slot| slot.ptr))
            .chain(self.vecs.values().copied())
            .chain(std::iter::once(self.ssm))
            .chain(std::iter::once(self.conv))
            .collect();
        for ptr in ptrs {
            self.dev.free_ptr(ptr);
        }
    }
}

fn parts_of(job: &ExpertJob<'_>) -> Result<Option<[Part; 3]>, GpuError> {
    if job.hidden == 0 || job.intermediate == 0 || job.part_lens.len() < 3 {
        return Err(GpuError::msg("expert rỗng"));
    }
    let specs = [
        (job.intermediate, job.hidden, job.types[0], job.part_lens[0]),
        (job.intermediate, job.hidden, job.types[1], job.part_lens[1]),
        (job.hidden, job.intermediate, job.types[2], job.part_lens[2]),
    ];
    let mut parts = [Part {
        offset: 0,
        rows: 0,
        cols: 0,
        kind: 0,
    }; 3];
    let mut at = 0usize;
    for (part, (rows, cols, ty, len)) in parts.iter_mut().zip(specs) {
        let Some((kind, block)) = quant_of(ty) else {
            return Ok(None);
        };
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::msg("tràn expert"))?;
        if elems == 0 || !elems.is_multiple_of(256) {
            return Err(GpuError::msg("expert không chia hết khối 256"));
        }
        let expect = elems / 256 * block;
        if len != expect {
            return Err(GpuError::msg("byte expert lệch khối"));
        }
        *part = Part {
            offset: at,
            rows,
            cols,
            kind,
        };
        at = at
            .checked_add(len)
            .ok_or_else(|| GpuError::msg("tràn expert"))?;
    }
    if at > job.blob.len() {
        return Err(GpuError::msg("expert ngắn hơn catalog"));
    }
    Ok(Some(parts))
}

/// L16: kích thước bảng expert trên card.
const ETAB_LAYERS: usize = 64;
const ETAB_EXPERTS: usize = 256;
/// Khoá host cố định để `Drop` giải phóng bảng expert cùng các vector ghim.
static ETAB_KEY: [u8; 1] = [0];

fn etab_entry(slot: Option<(u64, [Part; 3])>) -> [u64; 4] {
    match slot {
        Some((ptr, parts)) => [
            ptr + parts[0].offset as u64,
            ptr + parts[1].offset as u64,
            ptr + parts[2].offset as u64,
            0,
        ],
        None => [0; 4],
    }
}

/// L16: MoE chọn expert trên card (`Device::moe_gpu`). `None` khi không áp dụng được (caller
/// dùng đường host). `Some((y, rb))`: rb = ID[8], trọng số[8] (bit f32), cờ trúng[8], số trúng.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gpu_dev(
    router: &[u8],
    layer: usize,
    x_dev: u64,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    types: [GemvDType; 3],
    inject: &mut [f32],
    mixed: &mut [f32],
) -> Result<Option<(u64, [u32; 25])>, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let kind = |ty| match quant_of(ty) {
        Some((0, _)) => Some(DevKind::Q4),
        Some((1, _)) => Some(DevKind::Q6),
        _ => None,
    };
    let (Some(kg), Some(ku), Some(kd)) = (kind(types[0]), kind(types[1]), kind(types[2])) else {
        return Ok(None);
    };
    if kg as u32 != ku as u32 || layer >= ETAB_LAYERS || sgate.len() != hidden {
        return Ok(None);
    }
    let Some(mat) = rt.resident_mat(router, 256, hidden) else {
        return Ok(None);
    };
    let err = |e: GpuError| GemvError::Device(e.msg);
    rt.ensure_etab().map_err(err)?;
    // SAFETY: đọc lại vùng nhớ của `sgate` dưới dạng byte; f32 không có padding.
    let sg_bytes = unsafe {
        std::slice::from_raw_parts(sgate.as_ptr().cast::<u8>(), std::mem::size_of_val(sgate))
    };
    let sg = rt.pinned_vec(sg_bytes).map_err(err)?;
    let base = rt.etab;
    let pending: Vec<(u64, [u64; 4])> = rt
        .etab_pending
        .drain(..)
        .map(|(cell, entry)| (base + (cell * 32) as u64, entry))
        .collect();
    let tab_row = base + (layer * ETAB_EXPERTS * 32) as u64;
    let mut rb = [0u32; 25];
    let started = std::time::Instant::now();
    let y = rt
        .dev
        .moe_gpu(
            mat,
            x_dev,
            tab_row,
            sg,
            [kg, kd],
            shared,
            shared.0.rows,
            &pending,
            inject,
            mixed,
            &mut rb,
        )
        .map_err(err)?;
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(Some((y, rb)))
}

/// Bước A2: router + shared expert của cả lô prefill (`Device::moe_route_batch`). `false` khi
/// không áp dụng được (router không ở card hoặc khác F16/F32, shared không phải Q4_K/Q6_K);
/// caller về đường từng token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_route_batch(
    router: &[u8],
    x: u64,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    ys: u64,
    rbs: &mut [[u32; 25]],
) -> Result<bool, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    if sgate.len() != hidden {
        return Ok(false);
    }
    let Some(mat) = rt.resident_mat(router, 256, hidden) else {
        return Ok(false);
    };
    let quant = |m: &DevMat| matches!(m.kind, DevKind::Q4 | DevKind::Q6);
    if !matches!(mat.kind, DevKind::F16 | DevKind::F32)
        || !quant(&shared.0)
        || !quant(&shared.1)
        || !quant(&shared.2)
    {
        return Ok(false);
    }
    let err = |e: GpuError| GemvError::Device(e.msg);
    // SAFETY: đọc lại vùng nhớ của `sgate` dưới dạng byte; f32 không có padding.
    let sg_bytes = unsafe {
        std::slice::from_raw_parts(sgate.as_ptr().cast::<u8>(), std::mem::size_of_val(sgate))
    };
    let sg = rt.pinned_vec(sg_bytes).map_err(err)?;
    let started = std::time::Instant::now();
    rt.dev
        .moe_route_batch(mat, sg, shared, x, hidden, ys, rbs)
        .map_err(err)?;
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(true)
}

/// L16: cập nhật LRU cho expert trúng mà card đã chọn (như `rebind_hit`, không giữ).
pub(crate) fn touch_experts(keys: &[ExpertKey]) {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return;
    };
    for key in keys {
        if rt.experts.contains_key(key) {
            let last = rt.tick();
            if let Some(expert) = rt.experts.get_mut(key) {
                expert.last = last;
            }
            HITS.fetch_add(1, Relaxed);
        }
    }
}

fn quant_of(ty: GemvDType) -> Option<(u32, usize)> {
    match ty {
        GemvDType::Q4K => Some((0, 144)),
        GemvDType::Q6K => Some((1, 210)),
        _ => None,
    }
}

fn host_keys(job: &ExpertJob<'_>) -> Result<[HostKey; 3], GpuError> {
    let slices = split3(job.blob, job.part_lens).map_err(GpuError::msg)?;
    Ok(slices.map(HostKey::of))
}

fn split3<'a>(blob: &'a [u8], lens: &[usize]) -> Result<[&'a [u8]; 3], String> {
    if lens.len() < 3 {
        return Err("expert thiếu ba phần".into());
    }
    let mut at = 0usize;
    let mut out: [&[u8]; 3] = [&[], &[], &[]];
    for (slot, len) in out.iter_mut().zip(lens.iter().take(3)) {
        let end = at.checked_add(*len).ok_or("tràn expert")?;
        if end > blob.len() {
            return Err("expert ngắn hơn catalog".into());
        }
        *slot = &blob[at..end];
        at = end;
    }
    Ok(out)
}

fn f32_slice_bytes(src: &[f32]) -> &[u8] {
    // SAFETY: slice f32 đã khởi tạo; đọc nguyên byte little-endian, cùng thời gian sống.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), std::mem::size_of_val(src)) }
}

fn u16_bytes(src: &[u16]) -> &[u8] {
    // SAFETY: slice u16 đã khởi tạo; copy nguyên byte little-endian lên device.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), src.len().saturating_mul(2)) }
}

/// Bước B: đặt `bytes` byte của `ptr` về 0 trên stream tính.
pub(crate) fn dev_zero(ptr: u64, bytes: usize) -> Result<(), GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    rt.dev
        .zero_dev(ptr, bytes)
        .map_err(|err| GemvError::Device(err.msg))
}

/// Bước B: xếp expert nóng `(khóa, token, trọng số)` của lớp lên FP16 Tensor Core, cộng vào
/// `out` (xem `Device::mma_layer`). `false` khi có expert không ở card hoặc kiểu khác Q4_K/Q6_K.
pub(crate) fn moe_mma(
    jobs: &[(ExpertKey, Vec<u32>, Vec<f32>)],
    x: u64,
    out: u64,
    hidden: usize,
    inter: usize,
) -> Result<bool, GemvError> {
    let mut slot = lock();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let mut list = Vec::with_capacity(jobs.len());
    for (key, toks, wts) in jobs {
        let Some(expert) = rt.experts.get(key) else {
            return Ok(false);
        };
        let base_ptr = expert.ptr;
        let parts = expert.parts;
        let mut mats = [DevMat {
            ptr: 0,
            rows: 0,
            cols: 0,
            kind: DevKind::Q4,
        }; 3];
        for (index, dest) in mats.iter_mut().enumerate() {
            let part = parts[index];
            let kind = match part.kind {
                0 => DevKind::Q4,
                1 => DevKind::Q6,
                _ => return Ok(false),
            };
            *dest = DevMat {
                ptr: base_ptr.saturating_add(part.offset as u64),
                rows: part.rows,
                cols: part.cols,
                kind,
            };
        }
        list.push(MmaJob {
            mats,
            toks: toks.as_slice(),
            wts: wts.as_slice(),
        });
    }
    let started = std::time::Instant::now();
    rt.dev
        .mma_layer(&list, x, out, hidden, inter)
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(true)
}
