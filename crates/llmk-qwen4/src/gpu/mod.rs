//! GPU: ghim resident một lần, expert LRU sau router, bảng n-gram ở lại RAM.
//!
//! Ma trận f32 giữ nguyên bit. Q4_K và Q6_K giữ byte lượng tử, nhân bằng công thức
//! rút gọn `(d·s)·Σqx − (dmin·m)·Σx` ngay trên card. Expert không giải ra f16.
//! Không nạp lại phần đã nằm trên card. Không đoán expert trước router.

mod pack;

#[cfg(windows)]
mod drv;
#[cfg(windows)]
mod rt;
#[cfg(windows)]
pub(crate) use rt::{try_greedy, try_greedy_many};

mod owner;
pub(crate) use owner::Owner;

use llmk_core::{
    ExpertKey, ExpertMode, GgmlType, GgufIndex, MemoryNeed, TensorClass, block_layer, decide,
};
use llmk_cpu::{GemvDType, GemvError, gemv};

/// Chừa chỗ cho buffer kích hoạt và allocator của driver.
pub(crate) const RESERVE: u64 = 64 * 1024 * 1024;
/// L11: số vị trí tối đa của kernel `attn_dec` (mảng điểm trong shared memory).
pub(crate) const ATTN_MAX_POS: usize = 2048;

/// Loại lỗi GPU có cấu trúc, để test và caller không phải so chuỗi thông báo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuErrorKind {
    /// Máy không chạy được CUDA: thiếu `nvcuda.dll`, thiếu hàm driver, `cuInit` lỗi hoặc không có GPU.
    Unavailable,
    /// Lỗi driver CUDA hoặc lỗi kiểm tra kích thước của runtime.
    Other,
}

#[derive(Debug)]
pub(crate) struct GpuError {
    pub kind: GpuErrorKind,
    pub code: i32,
    pub msg: String,
}

impl GpuError {
    fn msg(text: impl Into<String>) -> Self {
        Self::cuda(0, text)
    }

    fn cuda(code: i32, text: impl Into<String>) -> Self {
        Self {
            kind: GpuErrorKind::Other,
            code,
            msg: text.into(),
        }
    }

    fn unavailable(code: i32, text: impl Into<String>) -> Self {
        Self {
            kind: GpuErrorKind::Unavailable,
            code,
            msg: text.into(),
        }
    }

    /// Máy không có CUDA dùng được (test GPU tự bỏ qua thay vì panic).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_unavailable(&self) -> bool {
        self.kind == GpuErrorKind::Unavailable
    }
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

pub struct VramReport {
    pub name: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub pinned_bytes: u64,
    pub expert_slot_bytes: u64,
    pub mode: ExpertMode,
    pub slots: u64,
    pub shortfall_bytes: u64,
    pub expert_shortfall_bytes: u64,
    /// Bảng n-gram không lên device.
    pub ngram_cache_bytes: u64,
}

impl VramReport {
    pub fn pinned_fits(&self) -> bool {
        self.shortfall_bytes == 0
    }
}

pub fn vram_report(index: &GgufIndex) -> Result<VramReport, String> {
    let (name, free, total) = probe_device()?;
    let layout = vram_layout(index)?;
    Ok(report_from(name, free, total, &layout))
}

/// D6: thông tin nhận diện card, dùng làm khoá cấu hình của `llmk tune`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuIdentity {
    pub name: String,
    pub total_bytes: u64,
    /// Phiên bản driver theo NVML, `unknown` khi không đọc được.
    pub driver: String,
}

pub fn gpu_identity() -> Result<GpuIdentity, String> {
    let (name, _, total_bytes) = probe_device()?;
    #[cfg(windows)]
    let driver = drv::nvml_driver_version();
    #[cfg(not(windows))]
    let driver: Option<String> = None;
    Ok(GpuIdentity {
        name,
        total_bytes,
        driver: driver.unwrap_or_else(|| "unknown".into()),
    })
}

pub(crate) struct ExpertJob<'a> {
    pub key: ExpertKey,
    pub blob: &'a [u8],
    pub part_lens: &'a [usize],
    pub types: [GemvDType; 3],
    pub hidden: usize,
    pub intermediate: usize,
}

pub(crate) struct ExpertHold {
    key: ExpertKey,
}

/// G2: chạy trên CPU khi đang giữ runtime GPU. Không được gọi CUDA từ đây.
pub(crate) type PickBlocks<'a> = &'a mut dyn FnMut(&[f32], &[f32]) -> Result<Vec<u32>, String>;

/// L11: attention decode trên card cho một lớp (xem `rt::try_attn_dev`).
pub(crate) struct AttnJob<'a> {
    /// q, k, v, khoá indexer: byte trọng số resident và số hàng.
    pub proj: [(&'a [u8], usize); 4],
    pub out: &'a [u8],
    pub hidden: usize,
    pub x_dev: u64,
    pub q_norm: &'a [u8],
    pub k_norm: &'a [u8],
    pub table: &'a [f32],
    pub slot: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head: usize,
    pub eps: f32,
    /// KV cache trên host (mọi vị trí trước vị trí mới).
    pub k_cache: &'a [f32],
    pub v_cache: &'a [f32],
    pub kv_new: &'a mut [f32],
    pub inject: &'a mut [f32],
    /// Bước 3B: vị trí được indexer chọn (tăng dần, gồm vị trí mới); rỗng = mọi vị trí.
    pub sel: &'a [u32],
    pub direct: bool,
    pub index: Option<(&'a [u8], PickBlocks<'a>)>,
}

pub(crate) struct DeltaJob<'a> {
    pub qkv: &'a [u8],
    pub qkv_rows: usize,
    pub beta: &'a [u8],
    pub beta_rows: usize,
    pub proj: &'a [u8],
    pub proj_rows: usize,
    pub x: &'a [f32],
    pub conv: &'a [f32],
    pub conv_k: usize,
    pub channels: usize,
    pub norm: &'a [f32],
    pub dt: &'a [f32],
    pub ssm_a: &'a [f32],
    pub n_qk: usize,
    pub n_v: usize,
    pub d: usize,
    pub eps: f32,
    pub slot: usize,
    pub slots: usize,
    pub y: &'a mut [f32],
    /// Khác 0: `x` đã nằm trên card ở địa chỉ này (bỏ qua `x`), kết quả ở lại card.
    pub x_dev: u64,
    /// Đọc kèm `inject` của HC ở lần đợi phase 1.
    pub inject: Option<&'a mut [f32]>,
    /// `conv` sống suốt model (địa chỉ không đổi): runtime ghim nó lên card một lần
    /// thay vì chép 128 KB mỗi lớp mỗi token. Slice tạm phải đặt `false`.
    pub stable: bool,
}

pub(crate) struct GdnJob<'a> {
    pub slot: usize,
    pub slots: usize,
    pub n_qk: usize,
    pub d: usize,
    pub eps: f32,
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub z: &'a [f32],
    pub g: &'a [f32],
    pub beta: &'a [f32],
    pub norm: &'a [f32],
    pub out: &'a mut [f32],
}

pub(crate) struct HcResJob<'a> {
    pub norm_raw: &'a [u8],
    pub down: &'a [u8],
    pub up: &'a [u8],
    pub hc: usize,
    pub hidden: usize,
    pub rank: usize,
    pub with_inject: bool,
    pub eps: f32,
}

pub(crate) struct HcJob<'a> {
    pub residual: &'a [f32],
    /// Byte f32 little-endian của trọng số RMS, ghim lên card một lần theo con trỏ host.
    pub norm_raw: &'a [u8],
    pub down: &'a [u8],
    pub up: &'a [u8],
    pub hc: usize,
    pub hidden: usize,
    pub rank: usize,
    pub with_inject: bool,
    pub eps: f32,
    pub mixed: &'a mut [f32],
    pub inject: &'a mut [f32],
}

impl Drop for ExpertHold {
    fn drop(&mut self) {
        release_expert(self.key);
    }
}

pub(crate) fn gemv_or_cpu(
    ty: GemvDType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if weight_on_device(weight, rows, cols, x, y)? {
        return Ok(());
    }
    gemv(ty, weight, rows, cols, x, y)
}

/// Giữ expert trên card đến hết SwiGLU. `_hold` phải sống đến sau GEMV.
pub(crate) fn hold_expert(job: ExpertJob<'_>) -> Result<Option<ExpertHold>, GemvError> {
    #[cfg(windows)]
    {
        rt::hold_expert(job)
    }
    #[cfg(not(windows))]
    {
        let _ = job;
        Ok(None)
    }
}

pub(crate) fn gpu_on() -> bool {
    #[cfg(windows)]
    {
        rt::gpu_is_on()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(windows)]
pub(crate) type SharedMats = (drv::DevMat, drv::DevMat, drv::DevMat);
#[cfg(not(windows))]
pub(crate) type SharedMats = ();

pub(crate) fn lookup_shared(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    intermediate: usize,
    hidden: usize,
) -> Option<SharedMats> {
    #[cfg(windows)]
    {
        rt::lookup_shared(gate, up, down, intermediate, hidden)
    }
    #[cfg(not(windows))]
    {
        let _ = (gate, up, down, intermediate, hidden);
        None
    }
}

/// Số slot expert tối đa trên card (0 khi card tắt).
pub(crate) fn expert_slots() -> usize {
    #[cfg(windows)]
    {
        rt::expert_slots()
    }
    #[cfg(not(windows))]
    {
        0
    }
}

pub(crate) fn expert_cached(key: ExpertKey) -> bool {
    #[cfg(windows)]
    {
        rt::expert_cached(key)
    }
    #[cfg(not(windows))]
    {
        let _ = key;
        false
    }
}

/// Xếp MoE trên card, không đợi; `Some(con trỏ y)` khi đã xếp. Xem `rt::moe_routed_begin`.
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
    #[cfg(windows)]
    {
        rt::moe_routed_begin(keys, weights, x, x_dev, hidden, intermediate, shared)
    }
    #[cfg(not(windows))]
    {
        let _ = (keys, weights, x, x_dev, hidden, intermediate, shared);
        Ok(None)
    }
}

/// L16: MoE chọn expert trên card. Xem `rt::moe_gpu_dev`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gpu_dev(
    router: &[u8],
    layer: usize,
    x_dev: u64,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    types: [llmk_cpu::GemvDType; 3],
    inject: &mut [f32],
    mixed: &mut [f32],
) -> Result<Option<(u64, [u32; 25])>, GemvError> {
    #[cfg(windows)]
    {
        rt::moe_gpu_dev(
            router, layer, x_dev, hidden, shared, sgate, types, inject, mixed,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (
            router, layer, x_dev, hidden, shared, sgate, types, inject, mixed,
        );
        Ok(None)
    }
}

/// Bước A2: router + shared expert của cả lô prefill trên card. Xem `rt::moe_route_batch`.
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
    #[cfg(windows)]
    {
        rt::moe_route_batch(router, x, hidden, shared, sgate, ys, rbs)
    }
    #[cfg(not(windows))]
    {
        let _ = (router, x, hidden, shared, sgate, ys, rbs);
        Ok(false)
    }
}

/// L16: cập nhật LRU cho expert trúng do card chọn.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gpu_many(
    router: &[u8],
    layer: usize,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    types: [GemvDType; 3],
    bufs: (u64, u64, u64),
    n: usize,
    inj: (u64, usize),
    early: &mut [f32],
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::moe_gpu_many(
            router, layer, hidden, shared, sgate, types, bufs, n, inj, early,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (
            router, layer, hidden, shared, sgate, types, bufs, n, inj, early,
        );
        Ok(false)
    }
}

pub(crate) fn touch_experts(keys: &[ExpertKey]) {
    #[cfg(windows)]
    rt::touch_experts(keys);
    #[cfg(not(windows))]
    let _ = keys;
}

pub(crate) fn moe_routed_finish(src: u64, y: &mut [f32]) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::moe_routed_finish(src, y)
    }
    #[cfg(not(windows))]
    {
        let _ = (src, y);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

pub(crate) fn try_delta(job: &mut DeltaJob<'_>) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::try_delta(job)
    }
    #[cfg(not(windows))]
    {
        let _ = job;
        Ok(false)
    }
}

pub(crate) fn try_gdn(job: &mut GdnJob<'_>) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::try_gdn(job)
    }
    #[cfg(not(windows))]
    {
        let _ = job;
        Ok(false)
    }
}

/// Nhiều GEMV resident cùng một `x` trong một lần đợi card. `false` khi có ma trận không
/// nằm trên card; khi đó caller tự tính từng ma trận.
pub(crate) fn try_gemv_many(
    weights: &[(&[u8], usize)],
    x: &[f32],
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::try_gemv_many(weights, x, ys)
    }
    #[cfg(not(windows))]
    {
        let _ = (weights, x, ys);
        Ok(false)
    }
}

// Residual HC sống trên card (L1). Mỗi hàm chỉ có nghĩa khi `gpu_on()`; ngoài Windows
// `res_write` trả `false` nên forward không bao giờ vào đường này.

pub(crate) fn res_write(data: &[f32]) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::res_write(data)
    }
    #[cfg(not(windows))]
    {
        let _ = data;
        Ok(false)
    }
}

/// Prefill theo lô (M2): GEMM nhiều vector cho expert trên card (`rt::multi_*`).
pub(crate) fn multi_begin(
    x: &[f32],
    hidden: usize,
    inter: usize,
) -> Result<Option<u64>, GemvError> {
    #[cfg(windows)]
    {
        rt::multi_begin(x, hidden, inter)
    }
    #[cfg(not(windows))]
    {
        let _ = (x, hidden, inter);
        Ok(None)
    }
}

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
    #[cfg(windows)]
    {
        rt::multi_expert(base, rows, key, at, k, hidden, inter)
    }
    #[cfg(not(windows))]
    {
        let _ = (base, rows, key, at, k, hidden, inter);
        Ok(false)
    }
}

/// M3: kết quả router hoãn cho prefill theo lô (`rt::route_slots_read`).
pub(crate) fn route_slot_bytes() -> usize {
    #[cfg(windows)]
    {
        rt::route_slot_bytes()
    }
    #[cfg(not(windows))]
    0
}

pub(crate) fn set_route_defer(ptr: u64) {
    #[cfg(windows)]
    rt::set_route_defer(ptr);
    #[cfg(not(windows))]
    let _ = ptr;
}

pub(crate) fn route_slots_read(
    base: u64,
    rbs: &mut [[u32; 25]],
    inject: &mut [f32],
    mixed: &mut [f32],
) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::route_slots_read(base, rbs, inject, mixed)
    }
    #[cfg(not(windows))]
    {
        let _ = (base, rbs, inject, mixed);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

/// M3: copy expert chỉ đợi kernel đã xếp tới lúc gọi (`rt::copy_fence`).
pub(crate) fn copy_fence(freeze: bool) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::copy_fence(freeze)
    }
    #[cfg(not(windows))]
    {
        let _ = freeze;
        Ok(())
    }
}

pub(crate) fn multi_finish(
    base: u64,
    hidden: usize,
    inter: usize,
    out: &mut [f32],
) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::multi_finish(base, hidden, inter, out)
    }
    #[cfg(not(windows))]
    {
        let _ = (base, hidden, inter, out);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

/// Prefill theo lô: buffer device, đổi residual đang dùng, chép device → device.
pub(crate) fn dev_alloc(bytes: usize) -> Result<u64, GemvError> {
    #[cfg(windows)]
    {
        rt::dev_alloc(bytes)
    }
    #[cfg(not(windows))]
    {
        let _ = bytes;
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

/// Bước B: xem `rt::moe_mma`.
pub(crate) fn moe_mma(
    jobs: &[(ExpertKey, Vec<u32>, Vec<f32>)],
    x: u64,
    out: u64,
    hidden: usize,
    inter: usize,
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::moe_mma(jobs, x, out, hidden, inter)
    }
    #[cfg(not(windows))]
    {
        let _ = (jobs, x, out, hidden, inter);
        Ok(false)
    }
}

/// Bước B: xem `rt::dev_zero`.
pub(crate) fn dev_zero(ptr: u64, bytes: usize) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::dev_zero(ptr, bytes)
    }
    #[cfg(not(windows))]
    {
        let _ = (ptr, bytes);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

pub(crate) fn dev_free(ptr: u64) {
    #[cfg(windows)]
    rt::dev_free(ptr);
    #[cfg(not(windows))]
    let _ = ptr;
}

/// D5: xem `rt::seq_save`.
pub(crate) fn seq_save() -> Result<Option<Vec<usize>>, GemvError> {
    #[cfg(windows)]
    {
        rt::seq_save()
    }
    #[cfg(not(windows))]
    Ok(None)
}

/// D5: xem `rt::seq_restore`.
pub(crate) fn seq_restore(kv: &[usize]) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::seq_restore(kv)
    }
    #[cfg(not(windows))]
    {
        let _ = kv;
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

/// D3: xem `rt::dev_settle`.
pub(crate) fn dev_settle() {
    #[cfg(windows)]
    rt::dev_settle();
}

/// D3: bộ nhớ GPU do llmk giữ, tính bằng byte. `live` là tổng đang cấp, `peak` là đỉnh từ lần
/// đọc trước. `other` gồm vùng tạm của prefill; ngoài prefill nó phải bằng 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemory {
    pub free: u64,
    pub total: u64,
    pub live: u64,
    pub peak: u64,
    pub allocs: u64,
    pub frees: u64,
    pub weights: u64,
    pub experts: u64,
    pub sequence: u64,
    pub scratch: u64,
    pub other: u64,
    pub pinned_host: u64,
    pub slots: usize,
    pub cap: usize,
    pub graphs: usize,
}

pub(crate) fn mem_stats() -> Option<GpuMemory> {
    #[cfg(windows)]
    {
        rt::mem_stats()
    }
    #[cfg(not(windows))]
    None
}

fn mem_report_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_MEM.on())
}

/// D3: `LLMK_GPU_MEM=1` in một dòng `LLMK_GPU_MEM` ở mỗi mốc pha. Đọc xong thì `peak` tính lại
/// từ mức đang giữ, nên mỗi dòng báo đỉnh của riêng pha vừa qua.
pub(crate) fn mem_report(phase: &str) {
    if !mem_report_on() {
        return;
    }
    let Some(m) = mem_stats() else {
        return;
    };
    let mib = |v: u64| v as f64 / (1u64 << 20) as f64;
    let host = llmk_core::memory_status().ok();
    eprintln!(
        "LLMK_GPU_MEM phase={phase} vram_free={:.0} live={:.1} peak={:.1} weights={:.1} experts={:.1} seq={:.1} scratch={:.1} other={:.1} pinned_host={:.1} slots={}/{} allocs={} frees={} graphs={} rss={:.0} ram_avail={:.0}",
        mib(m.free),
        mib(m.live),
        mib(m.peak),
        mib(m.weights),
        mib(m.experts),
        mib(m.sequence),
        mib(m.scratch),
        mib(m.other),
        mib(m.pinned_host),
        m.slots,
        m.cap,
        m.allocs,
        m.frees,
        m.graphs,
        host.map_or(0., |h| mib(h.rss_bytes)),
        host.map_or(0., |h| mib(h.available_bytes)),
    );
}

pub(crate) fn res_swap(ptr: u64, cap: usize) -> Result<(u64, usize), GemvError> {
    #[cfg(windows)]
    {
        rt::res_swap(ptr, cap)
    }
    #[cfg(not(windows))]
    {
        let _ = (ptr, cap);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

pub(crate) fn dense_stage() -> u8 {
    static STAGE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| llmk_env::GPU_DENSE_STAGE.parse::<u8>().unwrap_or(7))
}

/// Workspace dùng chung cho các lớp, giải phóng trước khi làm nóng cache decode.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct DenseBatch {
    pub stage: u8,
    pub window: usize,
    pub wide: bool,
    ptr: u64,
}
/// n_qk, n_v, channels, conv_k, qkv_rows, proj_rows cho kernel DeltaNet theo cửa sổ.
pub(crate) const DENSE_DELTA_SHAPE: (usize, usize, usize, usize, usize, usize) =
    (16, 32, 8192, 4, 12288, 2048);

pub(crate) struct DenseOptions {
    pub stage: u8,
    pub window: usize,
    pub wide: bool,
}

impl DenseOptions {
    pub fn load() -> Self {
        Self {
            stage: dense_stage(),
            window: llmk_env::GPU_DENSE_WINDOW
                .parse::<usize>()
                .unwrap_or(512)
                .clamp(64, 4096),
            wide: llmk_env::GPU_DENSE_TILE.raw().as_deref() == Some("16x64"),
        }
    }

    pub fn batch(&self, n: usize) -> DenseBatch {
        let stage = self.stage;
        let window = self.window.min(n).next_multiple_of(64);
        DenseBatch {
            stage: if (16..=32768).contains(&n) { stage } else { 0 },
            window,
            wide: self.wide,
            ptr: 0,
        }
    }
}
impl Drop for DenseBatch {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.ptr != 0 {
            rt::free_dense(self.ptr);
        }
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct DenseAttention<'a> {
    pub weights: [&'a [u8]; 4],
    pub norms: [&'a [u8]; 2],
    pub slot: usize,
    pub x: u64,
    pub out: u64,
    pub table: &'a [f32],
    pub eps: f32,
    pub selected: &'a [Vec<u32>],
    pub keys: &'a [f32],
    pub values: &'a [f32],
    pub new_k: &'a mut [f32],
    pub new_v: &'a mut [f32],
}
pub(crate) fn attention_dense(
    plan: &mut DenseBatch,
    job: &mut DenseAttention<'_>,
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::attention_dense(plan, job)
    }
    #[cfg(not(windows))]
    {
        let _ = (plan, job);
        Ok(false)
    }
}

pub(crate) fn delta_dense(
    plan: &mut DenseBatch,
    job: &DeltaJob<'_>,
    n: usize,
    bab: u64,
    host: &mut [f32],
    out: u64,
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::delta_dense(plan, job, n, bab, host, out)
    }
    #[cfg(not(windows))]
    {
        let _ = (plan, job, n, bab, host, out);
        Ok(false)
    }
}

pub(crate) fn delta_ready(job: &DeltaJob<'_>) -> bool {
    #[cfg(windows)]
    {
        rt::delta_ready(job)
    }
    #[cfg(not(windows))]
    {
        let _ = (job);
        false
    }
}

pub(crate) fn delta_ba(job: &DeltaJob<'_>, out: u64) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::delta_ba(job, out)
    }
    #[cfg(not(windows))]
    {
        let _ = (job, out);
        Ok(false)
    }
}

pub(crate) fn delta_tail(
    job: &DeltaJob<'_>,
    ba: &[f32],
    qkv_pre: u64,
    o_out: u64,
) -> Result<Option<u64>, GemvError> {
    #[cfg(windows)]
    {
        rt::delta_tail(job, ba, qkv_pre, o_out)
    }
    #[cfg(not(windows))]
    {
        let _ = (job, ba, qkv_pre, o_out);
        Ok(None)
    }
}

pub(crate) fn delta_tails(
    job: &DeltaJob<'_>,
    ba: &[f32],
    n: usize,
    qkv_pre: u64,
    o_out: u64,
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::delta_tails(job, ba, n, qkv_pre, o_out)
    }
    #[cfg(not(windows))]
    {
        let _ = (job, ba, n, qkv_pre, o_out);
        Ok(false)
    }
}

pub(crate) fn delta_proj_ready(job: &DeltaJob<'_>) -> bool {
    #[cfg(windows)]
    {
        rt::delta_proj_ready(job)
    }
    #[cfg(not(windows))]
    {
        let _ = job;
        false
    }
}

pub(crate) fn delta_proj(job: &DeltaJob<'_>, n: usize, o: u64, ys: u64) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::delta_proj(job, n, o, ys)
    }
    #[cfg(not(windows))]
    {
        let _ = (job, n, o, ys);
        Ok(false)
    }
}

pub(crate) fn delta_pre(
    job: &DeltaJob<'_>,
    n: usize,
    ba_out: u64,
    qkv_out: u64,
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::delta_pre(job, n, ba_out, qkv_out)
    }
    #[cfg(not(windows))]
    {
        let _ = (job, n, ba_out, qkv_out);
        Ok(false)
    }
}

pub(crate) fn hc_inject_ptr() -> u64 {
    #[cfg(windows)]
    {
        rt::hc_inject_ptr()
    }
    #[cfg(not(windows))]
    {
        0
    }
}

pub(crate) fn dev_read(src: u64, out: &mut [f32]) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::dev_read(src, out)
    }
    #[cfg(not(windows))]
    {
        let _ = (src, out);
        Err(GemvError::Device("không có GPU".into()))
    }
}

pub(crate) fn dev_copy(dst: u64, src: u64, bytes: usize) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::dev_copy(dst, src, bytes)
    }
    #[cfg(not(windows))]
    {
        let _ = (dst, src, bytes);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

pub(crate) fn res_read(out: &mut [f32]) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::res_read(out)
    }
    #[cfg(not(windows))]
    {
        let _ = out;
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

pub(crate) fn hc_res(job: &HcResJob<'_>) -> Result<Option<u64>, GemvError> {
    #[cfg(windows)]
    {
        rt::hc_res(job)
    }
    #[cfg(not(windows))]
    {
        let _ = job;
        Ok(None)
    }
}

/// Bước 8: `HC_MIX` theo lô: residual token `t` ở `res[t]`; `out = (x, x_stride, inj,
/// inj_stride)` (con trỏ device, bước theo f32). `false` khi không chạy được trên card.
pub(crate) fn hc_batch(
    job: &HcResJob<'_>,
    res: &[u64],
    out: (u64, usize, u64, usize),
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::hc_batch(job, res, out)
    }
    #[cfg(not(windows))]
    {
        let _ = (job, res, out);
        Ok(false)
    }
}

/// Bước 9: GEMV resident cho `m` vector đã ở card (`x = (base, stride, m)`, bước theo f32),
/// `ys[i]` là `[m, rows_i]`; một lần đợi card. `false` khi ma trận không ở card.
pub(crate) fn try_gemv_rows_dev(
    weights: &[(&[u8], usize)],
    cols: usize,
    x: (u64, usize, usize),
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::try_gemv_rows_dev(weights, cols, x, ys)
    }
    #[cfg(not(windows))]
    {
        let _ = (weights, cols, x, ys);
        Ok(false)
    }
}

pub(crate) fn mix_read(inject: &mut [f32], mixed: Option<&mut [f32]>) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::mix_read(inject, mixed)
    }
    #[cfg(not(windows))]
    {
        let _ = (inject, mixed);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

pub(crate) fn combine(
    src: u64,
    host: Option<&[f32]>,
    extra: Option<&[f32]>,
    gains: &[f32],
    hidden: usize,
) -> Result<(), GemvError> {
    #[cfg(windows)]
    {
        rt::combine(src, host, extra, gains, hidden)
    }
    #[cfg(not(windows))]
    {
        let _ = (src, host, extra, gains, hidden);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

/// Bước A: combine của cả lô prefill (xem `rt::combine_batch`).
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
    #[cfg(windows)]
    {
        rt::combine_batch(res, src, extra, flags, host, gains, hidden)
    }
    #[cfg(not(windows))]
    {
        let _ = (res, src, extra, flags, host, gains, hidden);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

pub(crate) fn try_gemv_many_dev(
    weights: &[(&[u8], usize)],
    x_dev: u64,
    cols: usize,
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::try_gemv_many_dev(weights, x_dev, cols, ys)
    }
    #[cfg(not(windows))]
    {
        let _ = (weights, x_dev, cols, ys);
        Ok(false)
    }
}

pub(crate) fn try_gemm_host(
    weights: &[(&[u8], usize)],
    cols: usize,
    xs: &[f32],
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::try_gemm_host(weights, cols, xs, ys)
    }
    #[cfg(not(windows))]
    {
        let _ = (weights, cols, xs, ys);
        Ok(false)
    }
}

pub(crate) fn gemv_enqueue(
    weight: &[u8],
    rows: usize,
    x: &[f32],
) -> Result<Option<u64>, GemvError> {
    #[cfg(windows)]
    {
        rt::gemv_enqueue(weight, rows, x)
    }
    #[cfg(not(windows))]
    {
        let _ = (weight, rows, x);
        Ok(None)
    }
}

pub(crate) fn try_attn_dev(job: AttnJob<'_>) -> Result<Option<u64>, GemvError> {
    #[cfg(windows)]
    {
        rt::try_attn_dev(job)
    }
    #[cfg(not(windows))]
    {
        let _ = job;
        Ok(None)
    }
}

pub(crate) fn try_delta_dev(job: &mut DeltaJob<'_>) -> Result<Option<u64>, GemvError> {
    #[cfg(windows)]
    {
        rt::try_delta_dev(job)
    }
    #[cfg(not(windows))]
    {
        let _ = job;
        Ok(None)
    }
}

pub(crate) fn try_hc(job: &mut HcJob<'_>) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::try_hc(job)
    }
    #[cfg(not(windows))]
    {
        let _ = job;
        Ok(false)
    }
}

pub(crate) fn profile_note() -> String {
    #[cfg(windows)]
    {
        rt::profile_note()
    }
    #[cfg(not(windows))]
    String::new()
}

fn release_expert(key: ExpertKey) {
    #[cfg(windows)]
    rt::release_expert(key);
    #[cfg(not(windows))]
    let _ = key;
}

fn weight_on_device(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::try_gemv(weight, rows, cols, x, y)
    }
    #[cfg(not(windows))]
    {
        let _ = (weight, rows, cols, x, y);
        Ok(false)
    }
}

fn probe_device() -> Result<(String, u64, u64), String> {
    #[cfg(windows)]
    {
        let dev = drv::Device::open().map_err(|err| err.to_string())?;
        let name = dev.name().map_err(|err| err.to_string())?;
        let (free, total) = dev.mem_info().map_err(|err| err.to_string())?;
        Ok((name, free, total))
    }
    #[cfg(not(windows))]
    {
        Err("GPU cần nvcuda.dll trên Windows".into())
    }
}

pub(crate) struct MatSpec {
    pub name: String,
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub f32_weights: bool,
}

pub(crate) struct VramLayout {
    pub pinned: u64,
    pub slot: u64,
    pub count: u64,
}

pub(crate) fn vram_layout(index: &GgufIndex) -> Result<VramLayout, String> {
    let mut pinned = 0u64;
    for mat in resident_mats(index)? {
        pinned = pinned
            .checked_add(mat_device_bytes(mat.rows, mat.cols, mat.ty)?)
            .ok_or_else(|| "tràn byte resident trên GPU".to_string())?;
    }
    let (slot, count) = expert_slot(index)?;
    Ok(VramLayout {
        pinned,
        slot,
        count,
    })
}

pub(crate) fn resident_mats(index: &GgufIndex) -> Result<Vec<MatSpec>, String> {
    let mut out = Vec::new();
    for tensor in &index.tensors {
        if tensor.class != TensorClass::Resident || tensor.dims.len() != 2 || !gemv_ty(tensor.ty) {
            continue;
        }
        let cols = usize::try_from(tensor.dims[0]).map_err(|_| format!("{} cột", tensor.name))?;
        let rows = usize::try_from(tensor.dims[1]).map_err(|_| format!("{} hàng", tensor.name))?;
        if rows == 0 || cols == 0 {
            continue;
        }
        out.push(MatSpec {
            name: tensor.name.clone(),
            ty: tensor.ty,
            rows,
            cols,
            f32_weights: tensor.ty == GgmlType::F32,
        });
    }
    Ok(out)
}

pub(crate) fn mat_device_bytes(rows: usize, cols: usize, ty: GgmlType) -> Result<u64, String> {
    if ty == GgmlType::F32 {
        return device_bytes(rows, cols, true);
    }
    if matches!(ty, GgmlType::Q4K | GgmlType::Q6K) {
        let block: u64 = if ty == GgmlType::Q4K { 144 } else { 210 };
        let elems = u64::try_from(rows)
            .ok()
            .and_then(|rows| {
                u64::try_from(cols)
                    .ok()
                    .and_then(|cols| rows.checked_mul(cols))
            })
            .ok_or_else(|| "tràn số phần tử".to_string())?;
        if elems.is_multiple_of(256) {
            return (elems / 256)
                .checked_mul(block)
                .ok_or_else(|| "tràn byte GPU".to_string());
        }
    }
    device_bytes(rows, cols, false)
}

fn device_bytes(rows: usize, cols: usize, f32_weights: bool) -> Result<u64, String> {
    let elems = u64::try_from(rows)
        .ok()
        .and_then(|rows| {
            u64::try_from(cols)
                .ok()
                .and_then(|cols| rows.checked_mul(cols))
        })
        .ok_or_else(|| "tràn số phần tử".to_string())?;
    let width = if f32_weights { 4 } else { 2 };
    elems
        .checked_mul(width)
        .ok_or_else(|| "tràn byte GPU".to_string())
}

fn expert_slot(index: &GgufIndex) -> Result<(u64, u64), String> {
    let Some(experts) = index.meta_u64_any(&[
        "llama.expert_count",
        "qwen4.expert_count",
        "qwen4exp.expert_count",
    ]) else {
        return Ok((0, 0));
    };
    let Some(blocks) = index.meta_u64_any(&[
        "llama.block_count",
        "qwen4.block_count",
        "qwen4exp.block_count",
    ]) else {
        return Ok((0, 0));
    };
    if experts == 0 || blocks == 0 {
        return Ok((0, 0));
    }
    let nextn = index.meta_u64("qwen4exp.nextn_predict_layers").unwrap_or(0);
    let layers = blocks.saturating_sub(nextn);
    if layers == 0 {
        return Ok((0, 0));
    }
    let mut sums: Vec<(u32, u64)> = Vec::new();
    for tensor in &index.tensors {
        if tensor.class != TensorClass::Expert {
            continue;
        }
        let Some(layer) = block_layer(&tensor.name) else {
            continue;
        };
        if u64::from(layer) >= layers {
            continue;
        }
        if matrix_elems(&tensor.dims, experts).is_none() {
            continue;
        }
        let bytes = tensor.nbytes / experts;
        if bytes == 0 || bytes.saturating_mul(experts) != tensor.nbytes {
            return Err(format!("{} không chia hết cho số expert", tensor.name));
        }
        if let Some(slot) = sums.iter_mut().find(|(id, _)| *id == layer) {
            slot.1 = slot
                .1
                .checked_add(bytes)
                .ok_or_else(|| "tràn expert".to_string())?;
        } else {
            sums.push((layer, bytes));
        }
    }
    let Some(slot) = sums.iter().map(|(_, n)| *n).max().filter(|n| *n > 0) else {
        return Ok((0, 0));
    };
    let count = layers
        .checked_mul(experts)
        .ok_or_else(|| "tràn số expert".to_string())?;
    Ok((slot, count))
}

fn matrix_elems(dims: &[u64], experts: u64) -> Option<u64> {
    if dims.len() < 2 {
        return None;
    }
    let pos = dims.iter().rposition(|d| *d == experts)?;
    let mut prod = 1u64;
    for (i, dim) in dims.iter().enumerate() {
        if i != pos {
            prod = prod.checked_mul(*dim)?;
        }
    }
    (prod > 0).then_some(prod)
}

fn gemv_ty(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::BF16
            | GgmlType::Q8_0
            | GgmlType::Q5_0
            | GgmlType::Q4K
            | GgmlType::Q6K
    )
}

fn report_from(name: String, free: u64, total: u64, layout: &VramLayout) -> VramReport {
    let budget = free.saturating_sub(RESERVE);
    let decision = decide(
        &MemoryNeed {
            pinned_bytes: layout.pinned,
            expert_bytes: layout.slot.saturating_mul(layout.count),
            expert_count: layout.count,
            ngram_bytes: 0,
            max_expert_bytes: layout.slot,
        },
        budget,
    );
    match decision {
        Ok(decision) => VramReport {
            name,
            total_bytes: total,
            free_bytes: free,
            pinned_bytes: layout.pinned,
            expert_slot_bytes: layout.slot,
            mode: decision.mode,
            slots: decision.slots,
            shortfall_bytes: decision.shortfall_bytes,
            expert_shortfall_bytes: decision.expert_shortfall_bytes,
            ngram_cache_bytes: 0,
        },
        Err(_) => VramReport {
            name,
            total_bytes: total,
            free_bytes: free,
            pinned_bytes: layout.pinned,
            expert_slot_bytes: layout.slot,
            mode: ExpertMode::Lru,
            slots: 0,
            shortfall_bytes: layout.pinned.saturating_sub(budget),
            expert_shortfall_bytes: 0,
            ngram_cache_bytes: 0,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmk_core::{OutValue, TensorOut, open, write_gguf};

    #[test]
    fn vram_layout_counts_raw_experts_and_skips_gather() {
        let f32s = |n: usize| vec![0u8; n * 4];
        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(1)),
            ("llama.expert_count".into(), OutValue::U32(2)),
        ];
        let tensors = vec![
            TensorOut {
                name: "output.weight".into(),
                dims: vec![4, 2],
                ty: GgmlType::F32,
                data: f32s(8),
            },
            TensorOut {
                name: "blk.0.attn_norm.weight".into(),
                dims: vec![4],
                ty: GgmlType::F32,
                data: f32s(4),
            },
            TensorOut {
                name: "token_embd.weight".into(),
                dims: vec![4, 2],
                ty: GgmlType::F32,
                data: f32s(8),
            },
            TensorOut {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![4, 2, 2],
                ty: GgmlType::F32,
                data: f32s(16),
            },
            TensorOut {
                name: "blk.0.ffn_up_exps.weight".into(),
                dims: vec![4, 2, 2],
                ty: GgmlType::F32,
                data: f32s(16),
            },
            TensorOut {
                name: "blk.0.ffn_down_exps.weight".into(),
                dims: vec![2, 4, 2],
                ty: GgmlType::F32,
                data: f32s(16),
            },
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path = std::env::temp_dir().join(format!("llmk-vram-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let index = open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let layout = vram_layout(&index).unwrap();
        assert_eq!(layout.pinned, 32);
        assert_eq!(layout.slot, 96);
        assert_eq!(layout.count, 2);

        let tight = report_from("cpu".into(), RESERVE + 8, RESERVE + 8, &layout);
        assert!(!tight.pinned_fits());
        assert_eq!(tight.ngram_cache_bytes, 0);

        let wide = report_from("cpu".into(), RESERVE + 128, RESERVE + 128, &layout);
        assert!(wide.pinned_fits());
        assert_eq!(wide.mode, ExpertMode::Lru);
        assert_eq!(wide.slots, 1);
        assert_eq!(wide.ngram_cache_bytes, 0);
    }
}
