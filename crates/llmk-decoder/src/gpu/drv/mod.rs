//! Driver CUDA qua `nvcuda.dll`. Không link cudart, không cần toolkit.

#![deny(clippy::undocumented_unsafe_blocks)]

/// Con trỏ tới từng tham số kernel, theo thứ tự khai báo của kernel. Biến phải là `mut`, đúng cỡ và
/// sống tới khi launch xong.
macro_rules! args {
    ($($p:ident),+ $(,)?) => { [$(std::ptr::addr_of_mut!($p).cast::<std::ffi::c_void>()),+] };
}

mod attn;
mod attn_full;
mod attn_relay;
mod close;
mod dense;
mod dl;
mod ffi;
mod flow;
mod gdn;
mod gemv;
mod graph;
mod guest;
mod hc;
mod launch;
mod long;
mod lot;
mod mem;
mod moe;
mod moe_group;
mod pick;
mod plain;
mod ple;
mod relay;
mod sketch;
mod tape;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::open_or_skip;

/// `LLMK_GPU_G3=0` tắt băng ghi: token tiếp sức chạy từng kernel.
fn tape_allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_G3.on())
}

use std::cell::Cell;
use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::GpuError;

pub(crate) use attn::{AttnLaunch, kv_growth, kv_missing, kv_step};
pub(crate) use attn_relay::AttnRelay;
pub(crate) use dense::gemm_kind;
pub(crate) use ffi::{arch_of, nvml_driver_version};
pub(crate) use flow::{FlowDelta, FlowOut};
pub(crate) use gdn::GdnLaunch;
pub(crate) use hc::HcLaunch;
pub(crate) use long::{FillBox, PackedRows};
pub(crate) use lot::{LotHc, LotMoe};
pub(crate) use moe::{ColdPair, Fp4Expert, MmaJob, MoeLaunch};
pub(crate) use moe_group::GroupJob;
pub(crate) use pick::{KeyLanes, ScanBox, ScanRow};
pub(crate) use ple::PleLaunch;
pub(crate) use relay::RelayPort;
pub(crate) use sketch::Sketch;

/// Method của `Device` theo nhóm, mỗi file `drv` một trait (`Device` giữ phần lõi trong
/// `mod.rs`, `launch.rs`, `graph.rs`). Nơi gọi cần `use ...::drv::ops::*`.
pub(crate) mod ops {
    pub(crate) use super::attn::AttnOps;
    pub(crate) use super::attn_full::AttnFullOps;
    pub(crate) use super::attn_relay::{AttnRelayOps, AttnStoreOps};
    pub(crate) use super::dense::{DenseAttnOps, DenseDeltaOps, DenseOps, IntOps, KvBackOps};
    pub(crate) use super::flow::FlowOps;
    pub(crate) use super::gdn::{GdnKernelOps, GdnOps};
    pub(crate) use super::gemv::{GemvOps, GemvRowsOps};
    pub(crate) use super::guest::GuestOps;
    pub(crate) use super::hc::{HcBatchOps, HcOps};
    pub(crate) use super::long::LongOps;
    pub(crate) use super::lot::LotOps;
    pub(crate) use super::mem::{BulkOps, CopyOps, MemOps, PinOps, PrefetchOps, PrewarmOps};
    pub(crate) use super::moe::{
        MoeBatchOps, MoeFastOps, MoeFp4Ops, MoeManyOps, MoeOps, MoePlainOps,
    };
    pub(crate) use super::moe_group::MoeGroupOps;
    pub(crate) use super::pick::PickOps;
    pub(crate) use super::plain::PlainOps;
    pub(crate) use super::ple::PleOps;
    pub(crate) use super::relay::RelayOps;
    pub(crate) use super::sketch::SketchOps;
    pub(crate) use super::tape::TapeOps;
}
use ops::*;

use ffi::*;
use gemv::*;
use launch::*;
pub(crate) use llmk_consts::decoder::gpu::drv::CUDA_OOM;
use llmk_consts::decoder::gpu::drv::{
    BLOCK, COPY_SLOTS, DEQUANT_BLOCK, GEMM_R_ROWS, MULTI_TILE, UPLOAD_ALIGN, UPLOAD_ARENA, VEC,
    WARP,
};
use llmk_consts::decoder::gpu::kernel::{
    K_ATTN_DEC, K_ATTN_GATHER, K_ATTN_MERGE, K_ATTN_PART, K_ATTN_PREP, K_CAST_ROWS,
    K_CAST_ROWS_SPLIT, K_COMB_RMS, K_COMBINE, K_CONV_COMMIT, K_CONV_ROWS, K_DELTA_FUSED, K_DEQUANT,
    K_DEQUANT_FAST, K_DEQUANT_GRP, K_DEQUANT_GRP_FAST, K_DEQUANT_SPLIT, K_DWCONV, K_FULL_MERGE,
    K_FULL_PART, K_FULL_PREP, K_GDN, K_GDN2, K_GDN2_SILU, K_GEMV, K_GEMV_ROWS, K_GREEDY,
    K_HCB_COMB, K_HCB_MIX, K_HCB_RMS, K_HCB_SS, K_HQ_MAT, K_HQ_PROJ, K_HQ_ROWS, K_INT_MAT,
    K_INT_PROJ, K_INT_ROWS, K_INT_SWIGLU, K_L2, K_MERGE_ROWS, K_MIX, K_MMA_DN, K_MMA_DN_T32,
    K_MMA_DN_T64, K_MMA_GATH, K_MMA_GATH_GRP, K_MMA_GU, K_MMA_GU_GRP_T32, K_MMA_GU_GRP_T64,
    K_MMA_GU_T32, K_MMA_GU_T64, K_MMA_PROJ_ACC_T64, K_MMA_PROJ_SPLITK, K_MMA_PROJ_SPLITK_T64,
    K_MMA_PROJ_T64, K_MMA_PROJ_T128, K_MMA_SPLITK_REDUCE, K_MOE, K_MOE_GAIN_B, K_MOE_MIX_SEG,
    K_MOE_ROUTE, K_MOE_ROUTE_128, K_MOE_ROUTE_B, K_MOE_ROUTE_N, K_PART_ROWS, K_PART_ROWS8,
    K_PART_ROWS8_FAST, K_PREP_ROWS, K_Q4, K_Q4M2, K_Q4R, K_Q4V2, K_Q4V2B, K_Q4V2SS, K_Q6, K_Q6M,
    K_Q6M2, K_Q6V2, K_Q6V2B, K_Q6V2SS, K_Q8_TILE, K_Q8DEQ, K_Q8GEMV, K_Q8GEMV_ROWS, K_RECUR_FAST,
    K_RMS, K_RMS_GATE, K_RMS_GATE_SILU, K_SCALE, K_SILU, K_SKETCH_EXACT, K_SKETCH_LEAD,
    K_SKETCH_RANK, K_SKETCH_SCAN, K_SKETCH_SEED, K_SKETCH_SEEDS, K_SPAN_MERGE, K_SPAN_PART,
    K_SPAN_PREP, K_SPAN64_MERGE, K_SPAN64_PART, K_SPAN64_PREP, K_SWIGLU, K_TILE_F16, K_TILE_F32,
    K_WIDE_PART, K_WIDE64_PART, KERNEL_NAMES,
};
/// Kernel cũ chỉ còn làm chuẩn so bit trong test.
#[cfg(test)]
use llmk_consts::decoder::gpu::kernel::{
    K_DENSE, K_DENSE_WIDE, K_MMA_GU_GRP, K_MMA_PROJ_ACC, K_RECUR,
};

/// `hc_combine` treo: `(src, extra, gain, hidden, total)` (con trỏ device + kích thước).
type PendingComb = (u64, u64, u64, u32, u32);

#[derive(Clone, Copy)]
pub(crate) enum DevKind {
    F16,
    F32,
    Q4,
    Q6,
    /// Byte Q8_0 nguyên khối (34 byte / 32 phần tử). Kernel đổi từng phần tử sang f16 như lúc
    /// ghim F16 cũ, nên kết quả trùng bit với dạng F16.
    Q8,
}

#[derive(Clone, Copy)]
pub(crate) struct DevMat {
    pub ptr: u64,
    pub rows: usize,
    pub cols: usize,
    pub kind: DevKind,
}

pub(crate) struct Device {
    api: Api,
    /// Lệnh của token tiếp sức đang gom để chạy bằng graph.
    tape: tape::Tape,
    ctx: usize,
    device: i32,
    module: usize,
    kernels: [usize; KERNEL_NAMES.len()],
    /// `LLMK_GPU_KERNEL_PROFILE=1`: đo thời gian GPU từng kernel bằng cặp cuEvent.
    kprof: Option<std::cell::RefCell<KernelProfile>>,
    /// Hình dạng GEMV của lần launch kế (rows, cols, số ma trận, byte trọng số) cho profiler.
    kshape: Cell<(u32, u32, u32, u64)>,
    stream: usize,
    x: u64,
    x_cap: usize,
    y: u64,
    y_cap: usize,
    #[cfg(test)]
    w: u64,
    #[cfg(test)]
    w_cap: usize,
    scratch: u64,
    scratch_cap: usize,
    stage: usize,
    stage_cap: usize,
    copy_buf: [usize; COPY_SLOTS],
    copy_cap: [usize; COPY_SLOTS],
    copy_at: Cell<usize>,
    /// Chỉ khởi tạo khi chép qua bộ đệm ghim trong pha trượt.
    stage_pool: std::sync::OnceLock<llmk_cpu::WorkerPool>,
    /// `mem_free_near`: `(byte trống, byte llmk đang giữ)` ở lần hỏi driver gần nhất.
    free_seen: Cell<Option<(u64, u64)>>,
    /// `LLMK_GPU_PIN_RAM`: vùng RAM chứa expert đã đăng ký với CUDA.
    /// `upload_queued` chép thẳng từ các vùng này, không qua buffer ghim trung gian.
    host_pins: mem::HostPins,
    copy_inflight: Cell<usize>,
    /// Stream riêng cho copy expert, để DMA chạy song song với kernel trên `stream`.
    cstream: usize,
    /// Ghi trên `cstream` sau mỗi copy expert; `stream` đợi nó trước MoE kế.
    copy_done: usize,
    /// M3: event riêng mỗi buffer ghim: chỉ đợi DMA của slot sắp dùng lại, không xả cả cụm.
    slot_done: [usize; COPY_SLOTS],
    /// M3: copy expert đợi một mốc tính cố định (đặt bởi `copy_fence`) thay vì mốc mới mỗi lần.
    fence_frozen: Cell<bool>,
    /// M3: khác 0 thì `moe_gpu` chép kết quả router + HC (`route_slot_bytes`) vào địa chỉ device
    /// này thay vì đọc về host và đợi; prefill theo lô đọc cả lớp một lần.
    route_defer: Cell<u64>,
    /// Ghi trên `stream` trước mỗi copy: copy đè slot cũ chỉ chạy sau kernel đã xếp.
    compute_done: usize,
    copies_pending: Cell<bool>,
    copy_profile: Option<mem::CopyProfile>,
    /// Buffer ghim + event cho lần đọc sớm `ba`/`inject` của DeltaNet phase 1 (L2).
    rb_host: usize,
    rb_cap: usize,
    rb_event: usize,
    /// Vùng đệm ghim của các lệnh chép lớn trong lô prefill.
    bulk: mem::Bulk,
    /// K/V mới của lớp attention prefill đang đọc về host.
    kv_back: dense::KvBack,
    /// Ô trọng số cho các lớp không nằm sẵn trên card.
    guest: guest::GuestPort,
    /// Hộp thư giữa card và CPU của token đang chạy.
    relay: relay::Relay,
    long: long::LongCard,
    scan: pick::ScanCard,
    /// Vùng của lượt kiểm nhiều token.
    lot: lot::Lot,
    /// Vùng đệm host (bộ nhớ thường) mà `htod_bytes` chép nguồn vào trước khi xếp
    /// lệnh chép lên card.
    /// Cấp lần đầu cần dùng, `up_want` byte. Phần đã dùng chỉ được dùng lại sau một lần
    /// `stream_sync` thành công, khi mọi lệnh chép đã xếp trên `stream` đều xong.
    up_buf: Cell<usize>,
    up_cap: Cell<usize>,
    up_used: Cell<usize>,
    up_want: Cell<usize>,
    /// Residual HC sống trên card qua mọi lớp của một token (`hc * hidden` f32).
    res: u64,
    res_cap: usize,
    /// Đầu ra HC trên card: `y` (down_rows, inject = `y[rank..]`) rồi `mixed` căn 16 byte.
    hcb: u64,
    hcb_cap: usize,
    /// Bằng `hcb` khi phần `inject` của HC một luồng (`plain_res`) đã được xoá về 0 và không ai ghi lại.
    hcb_zero: u64,
    /// Bảng RoPE của token chạy liền trên card, và byte đã chép.
    rope: (u64, Vec<u8>),
    /// Offset f32 của `mixed` trong `hcb` và `rank`, `hc`, `hidden` của lần HC gần nhất.
    hc_shape: (usize, usize, usize, usize),
    /// Buffer cho khối và gain do host đẩy lên trước `hc_combine`.
    comb: u64,
    comb_cap: usize,
    /// Token đang chạy không đợi host giữa các lớp.
    flow: flow::Flow,
    /// R8: vùng tạm dùng chung cho `hc_batch` và `hcb_combine` trong một lô prefill. Hai hàm
    /// xếp lệnh trên cùng compute stream nên lần dùng sau không đè lệnh trước còn đọc vùng này.
    batch_tmp: u64,
    batch_tmp_cap: usize,
    /// Vùng (địa chỉ, số byte) nhận kết quả `gemv_rows_dev`, dùng lại trong một lô prefill.
    rows_tmp: (u64, usize),
    /// Chỉ bật sau khi không còn expert rảnh để nhường chỗ cho HC MMA trong lô này.
    pub(super) hc_fp32_only: bool,
    /// Cổng gated RMSNorm của DeltaNet đang xếp: `z * sigmoid(z)` (`qwen35moe`) thay vì
    /// `sigmoid(z)`. Runtime đặt theo `DeltaJob::silu` trước mỗi lần xếp DeltaNet.
    pub(crate) silu_gate: bool,
    /// L8: `hc_combine` đã chép gain/extra nhưng chưa launch: `(src, extra, gain, hidden, total)`.
    /// `hc_res` kế tiếp gộp vào `comb_rms`; mọi lệnh khác (qua `bind`) launch nó trước.
    comb_pending: Cell<Option<PendingComb>>,
    /// L11: KV cache attention trên card theo slot: `(ptr, cap vị trí, số vị trí đã có)`.
    /// K ở `ptr`, V ở `ptr + cap * kv_dim * 4`; hàng `kv_dim` f32.
    pub(in crate::gpu) attn_kv: Vec<(u64, usize, usize)>,
    /// Nấc nới `attn_kv`, tính bằng vị trí (`attn::kv_step`).
    pub(in crate::gpu) kv_step: usize,
    /// Bước B: scratch của `mma_layer` (trọng số f16, activation f16, hàng/trọng số token).
    mma: u64,
    mma_cap: usize,
    /// Bước B: bản host của hàng/trọng số token vừa chép lên (sống tới lần gọi kế).
    mma_host: Vec<f32>,
    /// D3: sổ cấp phát device.
    pub(crate) mem: mem::Ledger,
    /// D3: residual do `res_write` cấp. `res` khác giá trị này khi lô prefill đang mượn lát.
    res_own: u64,
    /// PF47: đang hoãn lệnh chép expert để giao cho luồng chép trước (`PrefetchOps`).
    prefetcher: Option<mem::Prefetcher>,
    pick: sketch::PickPort,
}

fn f32_bytes(src: &[f32]) -> &[u8] {
    // SAFETY: f32 đã khởi tạo; đọc đúng số byte của slice.
    unsafe { std::slice::from_raw_parts(src.as_ptr().cast(), std::mem::size_of_val(src)) }
}

fn f32_bytes_mut(dst: &mut [f32]) -> &mut [u8] {
    // SAFETY: ghi đúng số byte của slice f32, không tạo tham chiếu alias.
    unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), std::mem::size_of_val(dst)) }
}

/// `LLMK_PROFILE`: thời gian host đứng đợi card (µs) và số lần đợi kể từ lần đọc trước.
static SYNC_US: AtomicU64 = AtomicU64::new(0);
static SYNC_N: AtomicU64 = AtomicU64::new(0);

fn sync_note(started: std::time::Instant) {
    SYNC_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    SYNC_N.fetch_add(1, Relaxed);
}

pub(crate) fn sync_take() -> (u64, u64) {
    (SYNC_N.swap(0, Relaxed), SYNC_US.swap(0, Relaxed))
}

/// `LLMK_PROFILE`: số lời gọi driver và thời gian host trong lời gọi (ns), theo loại:
/// 0 launch, 1 HtoD, 2 DtoD.
static CALL_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CALL_N: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn call_note(kind: usize, started: std::time::Instant) {
    CALL_NS[kind].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    CALL_N[kind].fetch_add(1, Relaxed);
}

/// `LLMK_PROFILE`: byte đi qua vùng đệm của `htod_bytes` và số lần phải đợi stream vì vùng đầy.
/// Thời gian chép host vào vùng đó (ns) không nằm trong `htod_ms`.
static UP_BYTES: AtomicU64 = AtomicU64::new(0);
static UP_FULL: AtomicU64 = AtomicU64::new(0);
static UP_NS: AtomicU64 = AtomicU64::new(0);

/// `LLMK_PROFILE`: số lần `upload_queued` chép thẳng từ RAM đã ghim (`LLMK_GPU_PIN_RAM`).
static PIN_UP: AtomicU64 = AtomicU64::new(0);

pub(crate) fn pin_take() -> u64 {
    PIN_UP.swap(0, Relaxed)
}

/// R8: số lần cấp hoặc tăng vùng tạm `batch_tmp`.
static BATCH_TMP_GROW: AtomicU64 = AtomicU64::new(0);

pub(crate) fn batch_tmp_take() -> u64 {
    BATCH_TMP_GROW.swap(0, Relaxed)
}

/// R8i: số lô router mà shared expert rơi khỏi MMA vì cấp phần mở rộng bị thiếu VRAM.
static SHARED_MMA_FALLBACK: AtomicU64 = AtomicU64::new(0);

pub(crate) fn shared_mma_fallback_take() -> u64 {
    SHARED_MMA_FALLBACK.swap(0, Relaxed)
}

/// `LLMK_GPU_HC_MMA`: số lần `hc_batch` chạy Tensor Core (5: FP16, còn lại: số nguyên cho Q4_K) và số lần rơi về FP32 mặc định.
static HC_MMA_N: AtomicU64 = AtomicU64::new(0);
static HC_MMA_FALLBACK: AtomicU64 = AtomicU64::new(0);

pub(crate) fn hc_mma_take() -> (u64, u64) {
    (HC_MMA_N.swap(0, Relaxed), HC_MMA_FALLBACK.swap(0, Relaxed))
}

/// `(MB, số lần đầy, ms chép host)` của vùng đệm `htod_bytes` kể từ lần đọc trước.
pub(crate) fn upload_take() -> (f64, u64, f64) {
    (
        UP_BYTES.swap(0, Relaxed) as f64 / 1e6,
        UP_FULL.swap(0, Relaxed),
        UP_NS.swap(0, Relaxed) as f64 / 1e6,
    )
}

/// `(số lần, ms)` của launch, HtoD và DtoD kể từ lần đọc trước.
pub(crate) fn call_take() -> [(u64, f64); 3] {
    std::array::from_fn(|kind| {
        (
            CALL_N[kind].swap(0, Relaxed),
            CALL_NS[kind].swap(0, Relaxed) as f64 / 1e6,
        )
    })
}

/// Mã của card theo Windows, trùng `luid_...` trong bộ đếm hiệu năng.
pub(crate) fn luid(dev: &Device) -> Option<[u8; 8]> {
    let (mut luid, mut mask) = ([0u8; 8], 0u32);
    // SAFETY: hai con trỏ tới biến cục bộ đủ cỡ, device đang mở.
    let code = unsafe { (dev.api.device_luid?)(luid.as_mut_ptr(), &mut mask, dev.device) };
    (code == 0).then_some(luid)
}

/// Đợi card xong rồi bỏ những gì gắn với vùng tạm của lượt trước. Chuỗi giữ nguyên.
pub(crate) fn settle_sequence(dev: &mut Device) -> Result<(), GpuError> {
    dev.drain()?;
    dev.free_seen.set(None);
    dev.hc_fp32_only = false;
    dev.fence_frozen.set(false);
    dev.route_defer.set(0);
    dev.copies_pending.set(false);
    Ok(())
}

impl Device {
    pub(crate) fn open() -> Result<Self, GpuError> {
        let api = Api::load()?;
        // SAFETY: nvcuda vừa nạp; các con trỏ hàm trỏ vào DLL còn nằm trong tiến trình.
        let mut dev = unsafe { api.open_device() }?;
        dev.mem.limit = llmk_env::GPU_VRAM_LIMIT
            .parse::<usize>()
            .map_or(0, |mib| mib.saturating_mul(1 << 20));
        if llmk_env::DETERMINISTIC.on() {
            mem::fix_budget(&mut dev)?;
        }
        Ok(dev)
    }

    pub(crate) fn name(&self) -> Result<String, GpuError> {
        self.bind()?;
        let mut buf = [0u8; 128];
        // SAFETY: buffer 128 byte, device id vừa retain.
        self.check(unsafe {
            (self.api.device_name)(buf.as_mut_ptr(), buf.len() as i32, self.device)
        })?;
        let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
        Ok(String::from_utf8_lossy(&buf[..end]).trim().to_string())
    }

    /// `(byte trống, tổng byte)` của card. Ngân sách cố định trả lời bằng sổ, không hỏi driver.
    pub(crate) fn mem_info(&self) -> Result<(u64, u64), GpuError> {
        self.bind()?;
        if self.mem.fixed != 0 {
            return Ok((self.mem.free_fixed(), self.mem.fixed));
        }
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: hai usize là size_t trên máy 64-bit; context đang current.
        self.check(unsafe { (self.api.mem_info)(&mut free, &mut total) })?;
        if cfg!(windows) {
            // Xem `WDDM_SPARE`: sát hạn mức thì Windows đẩy vùng nhớ của llmk sang RAM.
            free = free.saturating_sub(llmk_consts::decoder::gpu::WDDM_SPARE as usize);
        }
        if self.mem.limit != 0 {
            // Giới hạn thử nghiệm: phần còn trống không vượt hạn mức trừ phần llmk đang giữ.
            free = free.min(self.mem.room());
        }
        if self.mem.share != 0 {
            free = free.min(self.mem.share.saturating_sub(self.mem.charged));
        }
        Ok((free as u64, total as u64))
    }

    /// VRAM trống để trả lời câu "còn ít nhất `need` byte không". Trên WDDM `cuMemGetInfo` đợi
    /// các lệnh chép đang xếp (đo: 0,55 ms mỗi lần khi stream chép bận), nên khi còn dư xa
    /// `need` hàm lấy số của lần hỏi trước trừ phần llmk đã cấp thêm. Hỏi lại driver khi ước
    /// lượng tụt dưới `need` cộng 256 MiB, hoặc sau mỗi 1 GiB cấp thêm (phần làm tròn của driver
    /// không dồn quá vài chục MiB). Gần ngưỡng thì mỗi lần đều hỏi driver như trước.
    pub(crate) fn mem_free_near(&self, need: u64) -> Result<u64, GpuError> {
        const MARGIN: u64 = 256 << 20;
        const REFRESH: u64 = 1 << 30;
        if self.mem.fixed != 0 {
            return Ok(self.mem.free_fixed());
        }
        if self.mem.share != 0 {
            return Ok(self.mem_info()?.0);
        }
        let held = self.mem.bytes as u64;
        if let Some((free, then)) = self.free_seen.get() {
            let grown = held.saturating_sub(then);
            let left = free.saturating_sub(grown);
            if grown < REFRESH && left >= need.saturating_add(MARGIN) {
                return Ok(left);
            }
        }
        let (free, _) = self.mem_info()?;
        self.free_seen.set(Some((free, held)));
        Ok(free)
    }

    pub(crate) fn drain(&self) -> Result<(), GpuError> {
        // bind also flushes a deferred HC combine before reusing its source.
        self.bind()?;
        self.sync_copies()
    }

    pub(crate) fn reset_sequence(
        &mut self,
        recurrent: [(u64, usize); 2],
        keep_experts: bool,
    ) -> Result<(), GpuError> {
        settle_sequence(self)?;
        if keep_experts {
            for (_, _, have) in &mut self.attn_kv {
                *have = 0;
            }
        } else {
            // Cổng độc lập: trả cả dung lượng KV và MMA của prompt trước.
            // Chỉ gỡ con trỏ sau khi trả thành công để Drop vẫn thấy vùng còn sống.
            while let Some(&(ptr, _, _)) = self.attn_kv.last() {
                self.try_free_ptr(ptr)?;
                self.attn_kv.pop();
            }
            self.try_free_ptr(self.mma)?;
            self.mma = 0;
            self.mma_cap = 0;
        }
        for (ptr, bytes) in recurrent.into_iter().chain([(self.res, self.res_cap)]) {
            if ptr != 0 && bytes != 0 {
                self.memset_zero(ptr, bytes)?;
            }
        }
        self.stream_sync()
    }

    pub(crate) fn sync_copies(&self) -> Result<(), GpuError> {
        self.copy_sync()?;
        self.stream_sync()
    }

    fn stream_sync(&self) -> Result<(), GpuError> {
        self.tape_flush()?;
        let started = std::time::Instant::now();
        // SAFETY: stream do open tạo và chưa destroy.
        let run = self.check(unsafe { (self.api.stream_sync)(self.stream as *mut c_void) });
        sync_note(started);
        if run.is_ok() {
            // Mọi lệnh chép từ vùng đệm của `htod_bytes` đã xong.
            self.up_used.set(0);
        }
        run
    }

    /// Đợi `event` đã ghi trên stream tính.
    fn event_wait(&self, event: usize) -> Result<(), GpuError> {
        let started = std::time::Instant::now();
        // SAFETY: event do context này tạo và đã được ghi trên stream.
        let run = self.check(unsafe { (self.api.event_sync)(event as *mut c_void) });
        sync_note(started);
        run
    }

    fn bind(&self) -> Result<(), GpuError> {
        // SAFETY: ctx là primary context đã retain.
        self.check(unsafe { (self.api.set_current)(self.ctx as *mut c_void) })?;
        // Combine đang treo phải chạy trước mọi lệnh khác dùng scratch/`self.y`/residual.
        // R8i: `flush_combine` đã lấy combine khỏi hàng đợi trước khi xếp, nên lỗi ở đây (kể cả
        // OOM) không được thử lại: caller như `alloc` → `rt::dev_alloc` sẽ đẩy expert rồi cấp lại
        // và combine đó mất hẳn.
        self.flush_combine().map_err(no_retry)
    }

    fn check(&self, code: i32) -> Result<(), GpuError> {
        if code == 0 {
            Ok(())
        } else {
            Err(GpuError::cuda(code, self.describe(code)))
        }
    }

    fn describe(&self, code: i32) -> String {
        let mut ptr: *const std::ffi::c_char = std::ptr::null();
        // SAFETY: err_name ghi con trỏ chuỗi tĩnh của driver khi thành công.
        let rc = unsafe { (self.api.err_name)(code, &mut ptr) };
        if rc == 0 && !ptr.is_null() {
            // SAFETY: rc == 0 và ptr khác null: driver trả chuỗi tĩnh kết thúc bằng NUL, sống suốt tiến trình.
            let text = unsafe { CStr::from_ptr(ptr) };
            if let Ok(name) = text.to_str() {
                return format!("{name} ({code})");
            }
        }
        format!("CUDA {code}")
    }
}

/// R8: lỗi không được thử lại. Caller (`rt::hc_batch`, `rt::combine_batch`, router theo lô)
/// chỉ thử lại khi mã là OOM, vốn đúng cho lần cấp vùng tạm trước mọi launch. Lỗi từ `bind`
/// (có thể đã launch combine treo), đợi card, chép metadata hay launch thì kernel có thể đã cộng
/// vào residual: chạy lại sẽ cộng hai lần. Mã CUDA gốc giữ trong thông báo.
pub(super) fn no_retry(mut err: GpuError) -> GpuError {
    if err.code == CUDA_OOM {
        err.msg = llmk_env::text!(
            "{} (mã CUDA {}, sau khi đã xếp lệnh)",
            "{} (CUDA code {}, after commands were queued)",
            err.msg,
            err.code
        );
        err.code = 0;
    }
    err
}
