//! Driver CUDA qua `nvcuda.dll`. Không link cudart, không cần toolkit.

#![deny(clippy::undocumented_unsafe_blocks)]

mod attn;
mod dense;
mod ffi;
mod gdn;
mod gemv;
mod graph;
mod hc;
mod launch;
mod mem;
mod moe;
#[cfg(test)]
mod tests;

fn g3_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| llmk_env::GPU_G3.parse().filter(|v| *v <= 3).unwrap_or(0))
}

use std::cell::Cell;
use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::GpuError;

pub(crate) use attn::AttnLaunch;
pub(crate) use ffi::nvml_driver_version;
pub(crate) use gdn::GdnLaunch;
pub(crate) use hc::HcLaunch;
pub(crate) use moe::{MmaJob, MoeLaunch};

use ffi::*;
use gemv::*;
use launch::*;

const BLOCK: u32 = 128;

const WARP: u32 = 32;

const COPY_SLOTS: usize = 16;

const DEQUANT_BLOCK: u32 = 256;

const VEC: u32 = 256;

pub(crate) const CUDA_OOM: i32 = 2;

const K_GEMV: usize = 0;

const K_DEQUANT: usize = 1;

const K_Q4: usize = 2;

const K_Q6: usize = 3;

const K_SWIGLU: usize = 4;

const K_MOE: usize = 5;

const K_RMS: usize = 6;

const K_SCALE: usize = 7;

const K_MIX: usize = 8;

const K_GDN: usize = 9;

const K_DWCONV: usize = 10;

const K_SILU: usize = 11;

const K_L2: usize = 12;

const K_Q4V2: usize = 13;

const K_Q6V2: usize = 14;

const K_Q4V2B: usize = 15;

const K_Q6V2B: usize = 16;

const K_GDN2: usize = 17;

const K_COMBINE: usize = 18;

const K_Q4V2SS: usize = 19;

const K_Q6V2SS: usize = 20;

const K_COMB_RMS: usize = 21;

const K_ATTN_PREP: usize = 22;

const K_ATTN_DEC: usize = 23;

const K_ATTN_PART: usize = 24;

const K_ATTN_MERGE: usize = 25;

const K_MOE_ROUTE: usize = 26;

const K_Q4M: usize = 27;

const K_Q6M: usize = 28;

const K_ATTN_GATHER: usize = 29;

const K_HCB_RMS: usize = 30;

const K_HCB_SS: usize = 31;

const K_HCB_MIX: usize = 32;

const K_HCB_COMB: usize = 33;

const K_GEMV_ROWS: usize = 34;

const K_MOE_ROUTE_B: usize = 35;

const K_MOE_GAIN_B: usize = 36;

const K_MMA_GATH: usize = 37;

const K_MMA_GU: usize = 38;

const K_MMA_DN: usize = 39;

/// Số vector mỗi khối của `q4gemm8`/`q6gemm8` (`gen_gemv2.py`).
const MULTI_TILE: u32 = 8;

/// `hc_combine` treo: `(src, extra, gain, hidden, total)` (con trỏ device + kích thước).
type PendingComb = (u64, u64, u64, u32, u32);

const K_CAST_ROWS: usize = 40;
const K_DENSE: usize = 41;
const K_DENSE_WIDE: usize = 42;
const K_CONV_ROWS: usize = 43;
const K_CONV_COMMIT: usize = 44;
const K_RECUR: usize = 45;
const K_RMS_GATE: usize = 46;
const K_PREP_ROWS: usize = 47;
const K_PART_ROWS: usize = 48;
const K_MERGE_ROWS: usize = 49;
const K_DELTA_FUSED: usize = 50;
const K_GREEDY: usize = 51;
/// D5: `moe_route` cho cả lô token, một block mỗi token (`route_n.ptx`).
const K_MOE_ROUTE_N: usize = 52;
const KERNEL_NAMES: [&CStr; 53] = [
    c"gemv",
    c"dequant",
    c"q4gemv",
    c"q6gemv",
    c"swiglu",
    c"moe_mix",
    c"rms_rows",
    c"scale_silu",
    c"mix_sig",
    c"gdn",
    c"dwconv",
    c"silu_vec",
    c"l2_heads",
    c"q4gemv2",
    c"q6gemv2",
    c"q4gemv2b",
    c"q6gemv2b",
    c"gdn2",
    c"hc_combine",
    c"q4gemv2ss",
    c"q6gemv2ss",
    c"comb_rms",
    c"attn_prep",
    c"attn_dec",
    c"attn_part",
    c"attn_merge",
    c"moe_route",
    c"q4gemm8",
    c"q6gemm8",
    c"attn_gather",
    c"hcb_rms",
    c"hcb_ss",
    c"hcb_mix",
    c"hcb_comb",
    c"gemv_rows",
    c"moe_route_b",
    c"moe_gain_b",
    c"mma_gath",
    c"mma_gu",
    c"mma_dn",
    c"cast_rows",
    c"mma_proj",
    c"mma_proj_wide",
    c"conv_rows",
    c"conv_commit",
    c"recur_rows",
    c"rms_gate",
    c"prep_rows",
    c"part_rows",
    c"merge_rows",
    c"delta_fused",
    c"greedy_tile",
    c"moe_route_n",
];

#[derive(Clone, Copy)]
pub(crate) enum DevKind {
    F16,
    F32,
    Q4,
    Q6,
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
    graphs: graph::Graphs,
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
    /// Buffer ghim + event cho lần đọc sớm `ba`/`inject` của DeltaNet phase 1 (L2).
    rb_host: usize,
    rb_cap: usize,
    rb_event: usize,
    /// Residual HC sống trên card qua mọi lớp của một token (`hc * hidden` f32).
    res: u64,
    res_cap: usize,
    /// Đầu ra HC trên card: `y` (down_rows, inject = `y[rank..]`) rồi `mixed` căn 16 byte.
    hcb: u64,
    hcb_cap: usize,
    /// Offset f32 của `mixed` trong `hcb` và `rank`, `hc`, `hidden` của lần HC gần nhất.
    hc_shape: (usize, usize, usize, usize),
    /// Buffer cho khối và gain do host đẩy lên trước `hc_combine`.
    comb: u64,
    comb_cap: usize,
    /// L8: `hc_combine` đã chép gain/extra nhưng chưa launch: `(src, extra, gain, hidden, total)`.
    /// `hc_res` kế tiếp gộp vào `comb_rms`; mọi lệnh khác (qua `bind`) launch nó trước.
    comb_pending: Cell<Option<PendingComb>>,
    /// L11: KV cache attention trên card theo slot: `(ptr, cap vị trí, số vị trí đã có)`.
    /// K ở `ptr`, V ở `ptr + cap * kv_dim * 4`; hàng `kv_dim` f32.
    attn_kv: Vec<(u64, usize, usize)>,
    /// Bước B: scratch của `mma_layer` (trọng số f16, activation f16, hàng/trọng số token).
    mma: u64,
    mma_cap: usize,
    /// Bước B: bản host của hàng/trọng số token vừa chép lên (sống tới lần gọi kế).
    mma_host: Vec<f32>,
    /// D3: sổ cấp phát device.
    pub(crate) mem: mem::Ledger,
    /// D3: residual do `res_write` cấp. `res` khác giá trị này khi lô prefill đang mượn lát.
    res_own: u64,
}

impl Drop for Device {
    fn drop(&mut self) {
        let _ = self.bind();
        let _ = self.stream_sync();
        self.release_graphs();
        if self.cstream != 0 {
            // SAFETY: stream và event do ensure_copy_stream tạo; đợi DMA xong rồi huỷ.
            unsafe {
                (self.api.stream_sync)(self.cstream as *mut c_void);
                (self.api.stream_destroy)(self.cstream as *mut c_void);
            }
        }
        if self.rb_host != 0 {
            // SAFETY: buffer ghim do ensure_readback cấp; stream đã sync phía trên.
            unsafe { (self.api.host_free)(self.rb_host as *mut c_void) };
        }
        if let Some(prof) = self.kprof.take() {
            for (start, end) in prof.into_inner().events {
                // SAFETY: event do kprof_begin tạo; stream đã sync phía trên.
                unsafe {
                    (self.api.event_destroy)(start as *mut c_void);
                    (self.api.event_destroy)(end as *mut c_void);
                }
            }
        }
        for event in [self.copy_done, self.compute_done, self.rb_event]
            .into_iter()
            .chain(self.slot_done)
        {
            if event != 0 {
                // SAFETY: event do ensure_copy_stream tạo.
                unsafe { (self.api.event_destroy)(event as *mut c_void) };
            }
        }
        if self.stream != 0 {
            // Copy bất đồng bộ phải xong trước khi giải phóng bộ nhớ device.
            // SAFETY: stream do open tạo và chưa huỷ; context đã bind phía trên.
            unsafe { (self.api.stream_sync)(self.stream as *mut c_void) };
        }
        for (ptr, _, _) in std::mem::take(&mut self.attn_kv) {
            self.free_ptr(ptr);
        }
        self.free_ptr(self.x);
        self.free_ptr(self.y);
        self.free_ptr(self.res);
        self.free_ptr(self.hcb);
        self.free_ptr(self.comb);
        self.free_ptr(self.mma);
        #[cfg(test)]
        self.free_ptr(self.w);
        self.free_ptr(self.scratch);
        if self.stage != 0 {
            // SAFETY: stage do cuMemAllocHost của context này.
            unsafe { (self.api.host_free)(self.stage as *mut c_void) };
        }
        for buf in self.copy_buf {
            if buf != 0 {
                // SAFETY: buffer ghim của cụm copy, stream đã sync phía trên.
                unsafe { (self.api.host_free)(buf as *mut c_void) };
            }
        }
        if self.stream != 0 {
            // SAFETY: stream do open tạo, mọi kernel đã sync trước khi drop.
            unsafe { (self.api.stream_destroy)(self.stream as *mut c_void) };
        }
        if self.module != 0 {
            // SAFETY: module do cuModuleLoadDataEx của context này.
            unsafe { (self.api.unload)(self.module as *mut c_void) };
        }
        // SAFETY: mỗi open một lần retain.
        unsafe { (self.api.release)(self.device) };
    }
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

/// `(số lần, ms)` của launch, HtoD và DtoD kể từ lần đọc trước.
pub(crate) fn call_take() -> [(u64, f64); 3] {
    std::array::from_fn(|kind| {
        (
            CALL_N[kind].swap(0, Relaxed),
            CALL_NS[kind].swap(0, Relaxed) as f64 / 1e6,
        )
    })
}

impl Device {
    pub(crate) fn open() -> Result<Self, GpuError> {
        let api = Api::load()?;
        // SAFETY: nvcuda vừa nạp; các con trỏ hàm trỏ vào DLL còn nằm trong tiến trình.
        let mut dev = unsafe { api.open_device() }?;
        dev.mem.limit = llmk_env::GPU_VRAM_LIMIT
            .parse::<usize>()
            .map_or(0, |mib| mib.saturating_mul(1 << 20));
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

    pub(crate) fn mem_info(&self) -> Result<(u64, u64), GpuError> {
        self.bind()?;
        let mut free = 0usize;
        let mut total = 0usize;
        // SAFETY: hai usize là size_t trên máy 64-bit; context đang current.
        self.check(unsafe { (self.api.mem_info)(&mut free, &mut total) })?;
        if self.mem.limit != 0 {
            // Giới hạn thử nghiệm: phần còn trống không vượt hạn mức trừ phần llmk đang giữ.
            free = free.min(self.mem.limit.saturating_sub(self.mem.bytes));
        }
        Ok((free as u64, total as u64))
    }

    pub(crate) fn drain(&self) -> Result<(), GpuError> {
        // bind also flushes a deferred HC combine before reusing its source.
        self.bind()?;
        self.sync_copies()
    }

    pub(crate) fn reset_sequence(&mut self, recurrent: [(u64, usize); 2]) -> Result<(), GpuError> {
        self.drain()?;
        // A new prefill may assign different residual and scratch addresses.
        self.release_graphs();
        self.fence_frozen.set(false);
        self.route_defer.set(0);
        self.copies_pending.set(false);
        // Reuse allocations. No old KV row remains visible.
        for (_, _, have) in &mut self.attn_kv {
            *have = 0;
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
        let started = std::time::Instant::now();
        // SAFETY: stream do open tạo và chưa destroy.
        let run = self.check(unsafe { (self.api.stream_sync)(self.stream as *mut c_void) });
        sync_note(started);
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
        self.flush_combine()
    }

    fn check(&self, code: i32) -> Result<(), GpuError> {
        if code == 0 {
            Ok(())
        } else {
            Err(GpuError::cuda(code, self.describe(code)))
        }
    }

    fn describe(&self, code: i32) -> String {
        let mut ptr: *const i8 = std::ptr::null();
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
