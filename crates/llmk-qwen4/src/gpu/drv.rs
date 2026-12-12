//! Driver CUDA qua `nvcuda.dll`. Không link cudart, không cần toolkit.

use std::cell::Cell;
use std::ffi::{CStr, c_void};

use super::GpuError;

const BLOCK: u32 = 128;
const WARP: u32 = 32;
const COPY_SLOTS: usize = 8;
#[cfg(test)]
const DEQUANT_BLOCK: u32 = 256;
const VEC: u32 = 256;
pub(crate) const CUDA_OOM: i32 = 2;

const K_GEMV: usize = 0;
#[cfg(test)]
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
/// L12: số vị trí mỗi phần split-K của attention decode (mục tiêu).
const ATTN_SPLIT_POS: usize = 64;
/// L12: số phần split-K tối đa.
const ATTN_SPLIT_MAX: usize = 8;

/// `hc_combine` treo: `(src, extra, gain, hidden, total)` (con trỏ device + kích thước).
type PendingComb = (u64, u64, u64, u32, u32);

const KERNEL_NAMES: [&CStr; 27] = [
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
];

/// Số warp chia một hàng Q4_K/Q6_K của kernel v2; đo trên RTX 4060 (`gpu_timing`).
fn split_for(cols: usize) -> u32 {
    let nblocks = cols / 256;
    if nblocks >= 32 {
        4
    } else if nblocks >= 16 {
        2
    } else {
        1
    }
}

/// Buffer ghim chia cho các luồng pool; mỗi luồng ghi một khúc riêng.
struct StagePtr(*mut u8);

// SAFETY: `upload_queued` chỉ cho mỗi luồng ghi một khúc không chồng, join trước khi đọc.
unsafe impl Sync for StagePtr {}

impl StagePtr {
    fn get(&self) -> *mut u8 {
        self.0
    }
}

/// Một nhóm GEMV chạy chung: `tab` là bảng con trỏ trên device khi gom được.
struct Batch {
    members: Vec<usize>,
    tab: Option<u64>,
}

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

/// L11: một bước attention decode trên card (xem `Device::attn_step`).
pub(crate) struct AttnLaunch<'a> {
    /// q (q|gate theo head), k, v, khoá indexer.
    pub mats: [DevMat; 4],
    pub out: DevMat,
    pub x_dev: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    /// `(sin, cos)` IMRoPE phẳng: `[s0, c0, s1, c1, ..]`.
    pub table: &'a [f32],
    pub slot: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head: usize,
    pub eps: f32,
    /// Nhận về: k (đã norm + RoPE), v, khoá indexer của vị trí mới.
    pub kv_new: &'a mut [f32],
    pub inject: &'a mut [f32],
}

pub(crate) struct MoeLaunch<'a> {
    pub gates: &'a [DevMat],
    pub ups: &'a [DevMat],
    pub downs: &'a [DevMat],
    pub weights: &'a [f32],
    /// `(gate, up, down)` của expert dùng chung, cộng thêm với `shared_gain`.
    pub shared: Option<(DevMat, DevMat, DevMat)>,
    pub shared_gain: f32,
    pub x: &'a [f32],
    /// `x` đã nằm trên card (căn 16 byte) thì khỏi chép lên; 0 là chép `x`.
    pub x_dev: u64,
    pub hidden: usize,
    pub intermediate: usize,
}

pub(crate) struct HcLaunch<'a> {
    pub residual: &'a [f32],
    pub norm: &'a [f32],
    /// Bản ghim của `norm` trên card; 0 thì chép `norm` lên mỗi lần gọi.
    pub norm_dev: u64,
    pub down: DevMat,
    pub up: DevMat,
    pub hc: usize,
    pub hidden: usize,
    pub rank: usize,
    pub with_inject: bool,
    pub eps: f32,
    pub mixed: &'a mut [f32],
    pub inject: &'a mut [f32],
}

pub(crate) struct GdnLaunch<'a> {
    pub state: u64,
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub z: &'a [f32],
    pub g: &'a [f32],
    pub beta: &'a [f32],
    pub norm: &'a [f32],
    pub n_qk: usize,
    pub d: usize,
    pub eps: f32,
    pub out: &'a mut [f32],
}

/// Bật bằng `LLMK_GPU_KERNEL_PROFILE=1`; tắt thì không tốn gì ngoài một lần kiểm `Option`.
fn kernel_profile_on() -> bool {
    std::env::var("LLMK_GPU_KERNEL_PROFILE").is_ok_and(|v| v == "1")
}

/// Khoá thống kê: (kernel, rows, cols, số ma trận).
type KernelKey = (usize, u32, u32, u32);

#[derive(Default)]
struct KernelProfile {
    /// Cặp event (start, end) dùng lại giữa các token.
    events: Vec<(usize, usize)>,
    used: usize,
    keys: Vec<(KernelKey, u64)>,
}

/// Byte trọng số một ma trận `rows × cols` theo loại lượng tử.
fn mat_bytes(mat: &DevMat) -> u64 {
    let n = mat.rows as u64 * mat.cols as u64;
    match mat.kind {
        DevKind::Q4 => n / 256 * 144,
        DevKind::Q6 => n / 256 * 210,
        DevKind::F16 => n * 2,
        DevKind::F32 => n * 4,
    }
}

pub(crate) struct Device {
    api: Api,
    ctx: usize,
    device: i32,
    module: usize,
    kernels: [usize; 27],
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
}

struct Api {
    init: unsafe extern "system" fn(u32) -> i32,
    device_count: unsafe extern "system" fn(*mut i32) -> i32,
    device_get: unsafe extern "system" fn(*mut i32, i32) -> i32,
    device_name: unsafe extern "system" fn(*mut u8, i32, i32) -> i32,
    retain: unsafe extern "system" fn(*mut *mut c_void, i32) -> i32,
    release: unsafe extern "system" fn(i32) -> i32,
    set_current: unsafe extern "system" fn(*mut c_void) -> i32,
    mem_info: unsafe extern "system" fn(*mut usize, *mut usize) -> i32,
    alloc: unsafe extern "system" fn(*mut u64, usize) -> i32,
    free: unsafe extern "system" fn(u64) -> i32,
    htod_async: unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> i32,
    dtoh: unsafe extern "system" fn(*mut c_void, u64, usize) -> i32,
    host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize) -> i32,
    host_free: unsafe extern "system" fn(*mut c_void) -> i32,
    load: unsafe extern "system" fn(*mut *mut c_void, *const u8) -> i32,
    get_fn: unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const i8) -> i32,
    unload: unsafe extern "system" fn(*mut c_void) -> i32,
    launch: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    err_name: unsafe extern "system" fn(i32, *mut *const i8) -> i32,
    stream_create: unsafe extern "system" fn(*mut *mut c_void, u32) -> i32,
    stream_destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    stream_sync: unsafe extern "system" fn(*mut c_void) -> i32,
    memset_async: unsafe extern "system" fn(u64, u8, usize, *mut c_void) -> i32,
    set_flags: unsafe extern "system" fn(i32, u32) -> i32,
    event_create: unsafe extern "system" fn(*mut *mut c_void, u32) -> i32,
    event_destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    event_record: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    event_query: unsafe extern "system" fn(*mut c_void) -> i32,
    event_elapsed: unsafe extern "system" fn(*mut f32, *mut c_void, *mut c_void) -> i32,
    event_sync: unsafe extern "system" fn(*mut c_void) -> i32,
    dtoh_async: unsafe extern "system" fn(*mut c_void, u64, usize, *mut c_void) -> i32,
    stream_wait_event: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> i32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
}

impl Device {
    pub(crate) fn open() -> Result<Self, GpuError> {
        let api = Api::load()?;
        // SAFETY: nvcuda vừa nạp; các con trỏ hàm trỏ vào DLL còn nằm trong tiến trình.
        unsafe { api.open_device() }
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
        Ok((free as u64, total as u64))
    }

    pub(crate) fn alloc(&mut self, bytes: usize) -> Result<u64, GpuError> {
        self.bind()?;
        if bytes == 0 {
            return Err(GpuError::msg("cấp phát 0 byte"));
        }
        let mut ptr = 0u64;
        // SAFETY: context current, bytes > 0.
        self.check(unsafe { (self.api.alloc)(&mut ptr, bytes) })?;
        Ok(ptr)
    }

    pub(crate) fn free_ptr(&mut self, ptr: u64) {
        if ptr == 0 {
            return;
        }
        let _ = self.bind();
        // SAFETY: ptr do cuMemAlloc của context này trả, hoặc 0 đã loại.
        unsafe { (self.api.free)(ptr) };
    }

    pub(crate) fn reserve(&mut self, x_bytes: usize, y_bytes: usize) -> Result<(), GpuError> {
        if x_bytes > 0 {
            self.grow_x(x_bytes)?;
        }
        if y_bytes > 0 {
            self.grow_y(y_bytes)?;
        }
        Ok(())
    }

    pub(crate) fn upload(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        self.bind()?;
        if src.is_empty() {
            return Ok(());
        }
        // Bản pageable 2 MB trên WDDM chỉ đạt khoảng 1 GB/s. Bản ghim host đi gần tốc độ PCIe.
        // Copy nằm trên stream tính. Đồng bộ trước khi trả để buffer ghim được dùng lại.
        if src.len() >= 256 * 1024 {
            self.upload_staged(dst, src)
        } else {
            // SAFETY: src sống đến hết lời gọi đồng bộ; dst là bộ nhớ device.
            self.htod_async(dst, src)?;
            self.stream_sync()
        }
    }

    /// Xếp bản copy expert lên stream, không đợi từng expert.
    /// Tám buffer ghim, đủ một lớp. `stream_sync` của MoE đợi cả cụm.
    /// Chép `src` lên `dst` qua buffer ghim, trên stream copy riêng. Kernel trên stream tính
    /// chỉ thấy bản copy sau `wait_copies` (MoE gọi trước khi đọc expert). Copy chỉ chạy
    /// sau mọi kernel đã xếp trên stream tính, nên ghi đè slot cũ an toàn.
    pub(crate) fn upload_queued(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        self.bind()?;
        if src.is_empty() {
            return Ok(());
        }
        self.ensure_copy_stream()?;
        if self.copy_inflight.get() == COPY_SLOTS {
            // SAFETY: event do ensure_copy_stream tạo.
            let done = unsafe { (self.api.event_query)(self.copy_done as *mut c_void) } == 0;
            if done {
                self.copy_inflight.set(0);
            } else {
                self.copy_sync()?;
            }
        }
        let index = self.copy_at.get() % COPY_SLOTS;
        self.grow_copy_slot(index, src.len())?;
        let stage = StagePtr(self.copy_buf[index] as *mut u8);
        // Chép vào buffer ghim bằng cả pool: một luồng chỉ ~10 GB/s.
        const CHUNK: usize = 128 * 1024;
        let chunks = src.len().div_ceil(CHUNK);
        llmk_cpu::parallel_for(chunks, &|start, end| {
            let from = start * CHUNK;
            let to = (end * CHUNK).min(src.len());
            // SAFETY: slot ghim đủ `src.len()`, DMA cũ của slot đã xong; các khúc không chồng.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().add(from),
                    stage.get().add(from),
                    to - from,
                );
            }
        });
        // SAFETY: buffer vừa ghi xong, sống đến khi slot được dùng lại sau copy_sync/event.
        let stage_bytes = unsafe { std::slice::from_raw_parts(stage.get(), src.len()) };
        let cstream = self.cstream as *mut c_void;
        // SAFETY: event và stream do context này tạo.
        self.check(unsafe {
            (self.api.event_record)(self.compute_done as *mut c_void, self.stream as *mut c_void)
        })?;
        self.check(unsafe {
            (self.api.stream_wait_event)(cstream, self.compute_done as *mut c_void, 0)
        })?;
        // SAFETY: stage ghim; dst thuộc context hiện tại.
        self.check(unsafe {
            (self.api.htod_async)(dst, stage_bytes.as_ptr().cast(), stage_bytes.len(), cstream)
        })?;
        self.check(unsafe { (self.api.event_record)(self.copy_done as *mut c_void, cstream) })?;
        self.copies_pending.set(true);
        self.copy_at.set(self.copy_at.get() + 1);
        self.copy_inflight.set(self.copy_inflight.get() + 1);
        Ok(())
    }

    fn ensure_copy_stream(&mut self) -> Result<(), GpuError> {
        if self.cstream != 0 {
            return Ok(());
        }
        let mut stream: *mut c_void = std::ptr::null_mut();
        // SAFETY: context current; 1 = CU_STREAM_NON_BLOCKING.
        self.check(unsafe { (self.api.stream_create)(&mut stream, 1) })?;
        self.cstream = stream as usize;
        for slot in [&mut self.copy_done, &mut self.compute_done] {
            let mut event: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
            let code = unsafe { (self.api.event_create)(&mut event, 2) };
            if code != 0 {
                return Err(GpuError {
                    code,
                    msg: format!("cuEventCreate {code}"),
                });
            }
            *slot = event as usize;
        }
        Ok(())
    }

    /// Stream tính đợi mọi copy expert đã xếp. Không chặn host.
    fn wait_copies(&self) -> Result<(), GpuError> {
        if !self.copies_pending.get() {
            return Ok(());
        }
        // SAFETY: event và stream do context này tạo.
        self.check(unsafe {
            (self.api.stream_wait_event)(
                self.stream as *mut c_void,
                self.copy_done as *mut c_void,
                0,
            )
        })?;
        self.copies_pending.set(false);
        Ok(())
    }

    fn copy_sync(&self) -> Result<(), GpuError> {
        if self.cstream != 0 {
            // SAFETY: stream do ensure_copy_stream tạo.
            self.check(unsafe { (self.api.stream_sync)(self.cstream as *mut c_void) })?;
        }
        self.copy_inflight.set(0);
        Ok(())
    }

    fn grow_copy_slot(&mut self, index: usize, bytes: usize) -> Result<(), GpuError> {
        if bytes <= self.copy_cap[index] {
            return Ok(());
        }
        self.bind()?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: context current; bytes > 0.
        self.check(unsafe { (self.api.host_alloc)(&mut ptr, bytes) })?;
        if self.copy_buf[index] != 0 {
            // DMA của slot này phải xong trước khi giải phóng buffer.
            self.copy_sync()?;
            // SAFETY: buffer cũ của slot này, stream vừa sync.
            unsafe { (self.api.host_free)(self.copy_buf[index] as *mut c_void) };
        }
        self.copy_buf[index] = ptr as usize;
        self.copy_cap[index] = bytes;
        Ok(())
    }

    fn upload_staged(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        const CHUNK: usize = 8 * 1024 * 1024;
        self.grow_stage(src.len().min(CHUNK))?;
        let mut off = 0;
        while off < src.len() {
            let n = (src.len() - off).min(self.stage_cap);
            let stage = self.stage as *mut u8;
            // SAFETY: stage là bộ nhớ host ghim, đủ `n` byte, src còn sống.
            // Con trỏ stage còn hợp lệ đến stream_sync bên dưới.
            let stage_bytes = unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(off), stage, n);
                std::slice::from_raw_parts(stage, n)
            };
            self.htod_async(dst + off as u64, stage_bytes)?;
            // Cùng một buffer ghim. Đợi bản copy này xong rồi mới ghi đè.
            self.stream_sync()?;
            off += n;
        }
        Ok(())
    }

    fn grow_stage(&mut self, bytes: usize) -> Result<(), GpuError> {
        if bytes <= self.stage_cap {
            return Ok(());
        }
        self.bind()?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: context current; bytes > 0 vì caller chỉ gọi khi src không rỗng.
        self.check(unsafe { (self.api.host_alloc)(&mut ptr, bytes) })?;
        if self.stage != 0 {
            // SAFETY: stage do host_alloc của context này trả.
            unsafe { (self.api.host_free)(self.stage as *mut c_void) };
        }
        self.stage = ptr as usize;
        self.stage_cap = bytes;
        Ok(())
    }

    /// Giải Q4_K (`kind` 0) hoặc Q6_K (`kind` 1) vào scratch f16 và trả con trỏ đó.
    #[cfg(test)]
    pub(crate) fn quant_f16(
        &mut self,
        raw: u64,
        rows: usize,
        cols: usize,
        kind: u32,
    ) -> Result<u64, GpuError> {
        if kind != 0 && kind != 1 {
            return Err(GpuError::msg("expert không phải Q4_K/Q6_K"));
        }
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::msg("tràn expert"))?;
        if elems == 0 || !elems.is_multiple_of(256) {
            return Err(GpuError::msg("expert không chia hết khối 256"));
        }
        let Some(blocks) = u32::try_from(elems / 256).ok() else {
            return Err(GpuError::msg("quá nhiều khối expert"));
        };
        self.bind()?;
        self.grow_w(elems.saturating_mul(2))?;
        self.dequant_device(raw, self.w, blocks, kind)?;
        Ok(self.w)
    }

    #[cfg(test)]
    fn read_device(&mut self, src: u64, dst: &mut [u8]) -> Result<(), GpuError> {
        self.bind()?;
        // SAFETY: dst đủ dài; src là bộ nhớ device của context này.
        self.check(unsafe { (self.api.dtoh)(dst.as_mut_ptr().cast(), src, dst.len()) })
    }

    #[cfg(test)]
    fn dequant_device(
        &mut self,
        src: u64,
        dst: u64,
        blocks: u32,
        kind: u32,
    ) -> Result<(), GpuError> {
        if blocks == 0 {
            return Ok(());
        }
        self.bind()?;
        let mut psrc = src;
        let mut pdst = dst;
        let mut pkind = kind;
        let mut args = [
            std::ptr::addr_of_mut!(psrc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pdst).cast::<c_void>(),
            std::ptr::addr_of_mut!(pkind).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_DEQUANT], blocks, DEQUANT_BLOCK, &mut args)?;
        self.stream_sync()
    }

    pub(crate) fn gemv_kind(
        &mut self,
        mat: DevMat,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), GpuError> {
        if x.len() != mat.cols || y.len() != mat.rows {
            return Err(GpuError::msg("GEMV lệch kích thước"));
        }
        if mat.rows == 0 {
            return Ok(());
        }
        self.bind()?;
        self.grow_x(mat.cols.saturating_mul(4))?;
        self.grow_y(mat.rows.saturating_mul(4))?;
        self.htod_bytes(self.x, f32_bytes(x))?;
        self.launch_kind(mat, self.x, self.y)?;
        self.stream_sync()?;
        self.dtoh_bytes(f32_bytes_mut(y), self.y)
    }

    #[cfg(test)]
    fn moe(&mut self, job: &MoeLaunch<'_>, y: &mut [f32]) -> Result<(), GpuError> {
        if y.len() != job.hidden {
            return Err(GpuError::msg("MoE lệch kích thước"));
        }
        let y_ptr = self.moe_enqueue(job)?;
        self.finish_into(y_ptr, y)
    }

    /// Đợi stream rồi đọc `y.len()` f32 từ `src` về host.
    pub(crate) fn finish_into(&mut self, src: u64, y: &mut [f32]) -> Result<(), GpuError> {
        self.bind()?;
        self.stream_sync()?;
        self.dtoh_bytes(f32_bytes_mut(y), src)
    }

    /// Xếp MoE (expert routed trên card và shared) lên stream, không đợi.
    /// Trả con trỏ device của `y`; đọc bằng `finish_into` trước lần dùng scratch kế.
    pub(crate) fn moe_enqueue(&mut self, job: &MoeLaunch<'_>) -> Result<u64, GpuError> {
        let routed = job.weights.len();
        if (routed == 0 && job.shared.is_none())
            || job.gates.len() != routed
            || job.ups.len() != routed
            || job.downs.len() != routed
            || job.x.len() != job.hidden
        {
            return Err(GpuError::msg("MoE lệch kích thước"));
        }
        let mut gates = job.gates.to_vec();
        let mut ups = job.ups.to_vec();
        let mut downs = job.downs.to_vec();
        let mut weights = job.weights.to_vec();
        if let Some((gate, up, down)) = job.shared {
            gates.push(gate);
            ups.push(up);
            downs.push(down);
            weights.push(job.shared_gain);
        }
        let n = weights.len();
        let inter = job.intermediate;
        let hid = job.hidden;
        let off_gate = 0usize;
        let off_up = off_gate + n * inter;
        let off_h = off_up + n * inter;
        let off_down = off_h + n * inter;
        let off_y = off_down + n * hid;
        let off_a = off_y + hid;
        // Bảng con trỏ cho kernel batched: 3 u64 mỗi ma trận, căn 8 byte.
        let off_tab = (off_a + n).next_multiple_of(2);
        let need = off_tab + 2 * 3 * 3 * n;
        self.bind()?;
        self.grow_scratch(need.saturating_mul(4))?;
        // L6: `x` của MoE chính là `mixed` HC đã nằm trên card; dùng thẳng, bỏ một HtoD.
        let x_ptr = if job.x_dev != 0 && job.x_dev.is_multiple_of(16) {
            job.x_dev
        } else {
            self.grow_x(hid.saturating_mul(4))?;
            self.htod_bytes(self.x, f32_bytes(job.x))?;
            self.x
        };
        let mut first = Vec::with_capacity(2 * n);
        for i in 0..n {
            let gate = gates[i];
            let up = ups[i];
            if gate.rows != inter || gate.cols != hid || up.rows != inter || up.cols != hid {
                return Err(GpuError::msg("gate/up lệch hidden"));
            }
            first.push((gate, x_ptr, self.at(off_gate + i * inter)));
            first.push((up, x_ptr, self.at(off_up + i * inter)));
        }
        let mut second = Vec::with_capacity(n);
        for (i, down) in downs.iter().copied().enumerate() {
            if down.rows != hid || down.cols != inter {
                return Err(GpuError::msg("down lệch hidden"));
            }
            second.push((
                down,
                self.at(off_h + i * inter),
                self.at(off_down + i * hid),
            ));
        }
        // L7: hệ số expert và bảng con trỏ đi chung một HtoD.
        let plan = self.batch_tables(&[&first, &second], off_tab, Some((off_a, &weights)))?;
        self.wait_copies()?;
        self.launch_batches(&first, &plan[0])?;
        self.launch_swiglu(
            self.at(off_gate),
            self.at(off_up),
            self.at(off_h),
            n * inter,
        )?;
        self.launch_batches(&second, &plan[1])?;
        self.launch_mix_experts(self.at(off_down), self.at(off_a), self.at(off_y), hid, n)?;
        Ok(self.at(off_y))
    }

    pub(crate) fn hc(&mut self, job: &mut HcLaunch<'_>) -> Result<(), GpuError> {
        let width = job.hc.saturating_mul(job.hidden);
        let down_rows = if job.with_inject {
            job.rank + job.hc
        } else {
            job.rank
        };
        if job.residual.len() != width
            || (job.norm_dev == 0 && job.norm.len() != width)
            || job.mixed.len() != job.hidden
            || job.inject.len() != if job.with_inject { job.hc } else { 0 }
            || job.down.cols != width
            || job.down.rows != down_rows
            || job.up.cols != job.rank
            || job.up.rows != width
            || job.hidden == 0
            || job.hc == 0
        {
            return Err(GpuError::msg("HC lệch kích thước"));
        }
        // `mixed` nằm ngay sau `y`: `inject = y[rank..]` và `mixed` liền nhau,
        // nên một lần DtoH đọc cả hai.
        let off_xn = 0usize;
        let off_y = width;
        let off_mixed = off_y + down_rows;
        let off_gate = off_mixed + job.hidden;
        let off_res = off_gate + width;
        let off_norm = off_res + width;
        let need = off_norm + width;
        self.bind()?;
        self.grow_scratch(need.saturating_mul(4))?;
        self.htod_bytes(self.at(off_res), f32_bytes(job.residual))?;
        let norm_ptr = if job.norm_dev != 0 {
            job.norm_dev
        } else {
            self.htod_bytes(self.at(off_norm), f32_bytes(job.norm))?;
            self.at(off_norm)
        };
        self.launch_rms(
            self.at(off_res),
            norm_ptr,
            self.at(off_xn),
            job.hidden,
            job.hc,
            job.eps,
        )?;
        self.launch_kind(job.down, self.at(off_xn), self.at(off_y))?;
        let scale = 1.0 / job.hc as f32;
        self.launch_scale_silu(self.at(off_y), down_rows, job.rank, scale)?;
        self.launch_kind(job.up, self.at(off_y), self.at(off_gate))?;
        self.launch_mix_sig(
            self.at(off_xn),
            self.at(off_gate),
            self.at(off_mixed),
            job.hidden,
            job.hc,
            scale,
        )?;
        self.stream_sync()?;
        if job.with_inject {
            let mut both = vec![0f32; job.hc + job.hidden];
            self.dtoh_bytes(f32_bytes_mut(&mut both), self.at(off_y + job.rank))?;
            job.inject.copy_from_slice(&both[..job.hc]);
            job.mixed.copy_from_slice(&both[job.hc..]);
        } else {
            self.dtoh_bytes(f32_bytes_mut(job.mixed), self.at(off_mixed))?;
        }
        Ok(())
    }

    /// Nhiều GEMV cùng một vector `x`: một lần HtoD, một lần đợi, một lần DtoH.
    /// Mỗi hàng tính đúng như `gemv_kind` trên từng ma trận.
    pub(crate) fn gemv_many(
        &mut self,
        mats: &[DevMat],
        x: &[f32],
        x_dev: u64,
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError> {
        // `x_dev` khác 0: `x` đã nằm trên card (mixed của HC), bỏ qua slice `x`.
        let cols = if x_dev != 0 {
            mats.first().map_or(0, |m| m.cols)
        } else {
            x.len()
        };
        if mats.len() != ys.len()
            || mats
                .iter()
                .zip(ys.iter())
                .any(|(m, y)| m.cols != cols || m.rows != y.len())
        {
            return Err(GpuError::msg("GEMV gộp lệch kích thước"));
        }
        let total: usize = mats.iter().map(|m| m.rows).sum();
        if total == 0 {
            return Ok(());
        }
        self.bind()?;
        self.grow_x(cols.saturating_mul(4))?;
        self.grow_y(total.saturating_mul(4))?;
        let xp = if x_dev != 0 {
            x_dev
        } else {
            self.htod_bytes(self.x, f32_bytes(x))?;
            self.x
        };
        let mut at = 0usize;
        for mat in mats {
            self.launch_kind(*mat, xp, self.y + (at.saturating_mul(4) as u64))?;
            at += mat.rows;
        }
        self.stream_sync()?;
        let mut all = vec![0f32; total];
        self.dtoh_bytes(f32_bytes_mut(&mut all), self.y)?;
        let mut at = 0usize;
        for y in ys.iter_mut() {
            let n = y.len();
            y.copy_from_slice(&all[at..at + n]);
            at += n;
        }
        Ok(())
    }

    /// Ghi residual HC lên card (đầu token, hoặc sau PLE trên host). Không đợi.
    pub(crate) fn res_write(&mut self, data: &[f32]) -> Result<(), GpuError> {
        self.bind()?;
        let bytes = data.len().saturating_mul(4);
        if bytes > self.res_cap {
            let old = self.res;
            self.res = 0;
            self.res_cap = 0;
            self.free_ptr(old);
            self.res = self.alloc(bytes)?;
            self.res_cap = bytes;
        }
        self.htod_bytes(self.res, f32_bytes(data))
    }

    /// Đợi stream rồi đọc residual HC về host.
    pub(crate) fn res_read(&mut self, out: &mut [f32]) -> Result<(), GpuError> {
        if out.len().saturating_mul(4) > self.res_cap {
            return Err(GpuError::msg("residual trên card chưa có"));
        }
        self.bind()?;
        self.stream_sync()?;
        self.dtoh_bytes(f32_bytes_mut(out), self.res)
    }

    /// `HC_MIX` đọc residual đang nằm trên card, ghi `mixed`/`inject` vào `hcb`. Không đợi.
    /// Trả con trỏ device của `mixed` (căn 16 byte, dùng thẳng làm `x` cho GEMV v2).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_res(
        &mut self,
        norm_dev: u64,
        down: DevMat,
        up: DevMat,
        hc: usize,
        hidden: usize,
        rank: usize,
        with_inject: bool,
        eps: f32,
    ) -> Result<u64, GpuError> {
        let width = hc.saturating_mul(hidden);
        let down_rows = if with_inject { rank + hc } else { rank };
        if hidden == 0
            || hc == 0
            || norm_dev == 0
            || width.saturating_mul(4) > self.res_cap
            || down.cols != width
            || down.rows != down_rows
            || up.cols != rank
            || up.rows != width
        {
            return Err(GpuError::msg("HC trên card lệch kích thước"));
        }
        let off_mixed = down_rows.next_multiple_of(4);
        // L8: combine đang treo gộp vào rms nếu khớp hình dạng, src không chồng `xn` và
        // scratch không phải cấp lại; không thì `bind` launch nó như cũ.
        let scratch_need = width.saturating_mul(2).saturating_mul(4);
        let xn_end = self.scratch + (width.saturating_mul(4) as u64);
        let fused = match self.comb_pending.get() {
            Some((src, _, _, h, total))
                if h as usize == hidden
                    && total as usize == width
                    && scratch_need <= self.scratch_cap
                    && (src.saturating_add((hidden * 4) as u64) <= self.scratch
                        || src >= xn_end) =>
            {
                self.comb_pending.take()
            }
            _ => None,
        };
        self.bind()?;
        let need = (off_mixed + hidden).saturating_mul(4);
        if need > self.hcb_cap {
            let old = self.hcb;
            self.hcb = 0;
            self.hcb_cap = 0;
            self.free_ptr(old);
            self.hcb = self.alloc(need)?;
            self.hcb_cap = need;
        }
        // xn và gate dùng scratch: chỉ sống trong chuỗi kernel này trên cùng stream.
        self.grow_scratch(width.saturating_mul(2).saturating_mul(4))?;
        let xn = self.at(0);
        let gate = self.at(width);
        let y = self.hcb;
        let mixed = self.hcb + (off_mixed.saturating_mul(4) as u64);
        match fused {
            Some((src, extra, gain, _, _)) => {
                self.launch_comb_rms(src, extra, gain, norm_dev, xn, hidden, hc, eps)?
            }
            None => self.launch_rms(self.res, norm_dev, xn, hidden, hc, eps)?,
        }
        let scale = 1.0 / hc as f32;
        // L8: GEMV down Q4_K/Q6_K mang luôn epilogue scale+silu (bớt 1 launch mỗi HC).
        if matches!(down.kind, DevKind::Q4 | DevKind::Q6)
            && xn.is_multiple_of(16)
            && down.cols.is_multiple_of(256)
        {
            self.launch_q2_ss(down, xn, y, split_for(down.cols), rank, scale)?;
        } else {
            self.launch_kind(down, xn, y)?;
            self.launch_scale_silu(y, down_rows, rank, scale)?;
        }
        self.launch_kind(up, y, gate)?;
        self.launch_mix_sig(xn, gate, mixed, hidden, hc, scale)?;
        self.hc_shape = (off_mixed, rank, if with_inject { hc } else { 0 }, hidden);
        Ok(mixed)
    }

    /// L16: MoE chọn expert trên card. Router GEMV, `moe_route` (softmax, top-8, gain, tra bảng
    /// expert `tab_row`, dựng bảng con trỏ batched), rồi gate/up/swiglu/down/mix của expert
    /// trúng + shared xếp luôn, không đợi host. Host chỉ đợi event đọc sớm (ID, trọng số, cờ
    /// trúng, `inject`, `mixed`). `pending`: các ô bảng (địa chỉ, 4 u64) cần ghi trước, sau
    /// khi stream tính đợi copy expert. Trả con trỏ `y` (cộng của expert trúng + shared).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gpu(
        &mut self,
        router: DevMat,
        x_dev: u64,
        tab_row: u64,
        sgate: u64,
        kinds: [DevKind; 2],
        shared: (DevMat, DevMat, DevMat),
        inter: usize,
        pending: &[(u64, [u64; 4])],
        inject: &mut [f32],
        mixed: &mut [f32],
        rb: &mut [u32; 25],
    ) -> Result<u64, GpuError> {
        let (off_mixed, rank, hc, hidden) = self.hc_shape;
        let (sg, su, sd) = shared;
        if self.hcb == 0
            || inject.len() != hc
            || mixed.len() != hidden
            || router.rows != 256
            || router.cols != hidden
            || !x_dev.is_multiple_of(16)
            || !hidden.is_multiple_of(256)
            || !inter.is_multiple_of(256)
            || sg.rows != inter
            || su.rows != inter
            || sd.rows != hidden
        {
            return Err(GpuError::msg("MoE GPU route lệch kích thước"));
        }
        self.bind()?;
        if !pending.is_empty() {
            self.wait_copies()?;
            for (addr, entry) in pending {
                let bytes: Vec<u8> = entry.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.htod_bytes(*addr, &bytes)?;
            }
        }
        let i9 = 9 * inter;
        let off_g = 0usize;
        let off_u = i9;
        let off_h = 2 * i9;
        let off_d = 3 * i9;
        let off_y = off_d + 9 * hidden;
        let off_a = off_y + hidden;
        let off_tg = off_a + 16;
        let off_td = off_tg + 108;
        let off_rb = off_td + 54;
        let need = off_rb + 32;
        self.grow_scratch(need.saturating_mul(4))?;
        self.grow_y(256 * 4)?;
        let logits = self.y;
        self.launch_kind(router, x_dev, logits)?;
        let (g, u, h, d) = (
            self.at(off_g),
            self.at(off_u),
            self.at(off_h),
            self.at(off_d),
        );
        let (y, a, tg, td, rbd) = (
            self.at(off_y),
            self.at(off_a),
            self.at(off_tg),
            self.at(off_td),
            self.at(off_rb),
        );
        // L17: shared vào ô 8 của bảng batched khi cùng kiểu và hình dạng với routed.
        let batched_shared = sg.kind as u32 == kinds[0] as u32
            && su.kind as u32 == kinds[0] as u32
            && sd.kind as u32 == kinds[1] as u32
            && sg.cols == hidden
            && su.cols == hidden
            && sd.cols == inter;
        let (mut psg, mut psu, mut psd) = if batched_shared {
            (sg.ptr, su.ptr, sd.ptr)
        } else {
            (0u64, 0u64, 0u64)
        };
        let mut p = [logits, tab_row, sgate, x_dev, g, u, h, d, tg, td, a, rbd];
        let mut phid = u32::try_from(hidden).map_err(|_| GpuError::msg("hidden quá lớn"))?;
        let mut pint = u32::try_from(inter).map_err(|_| GpuError::msg("inter quá lớn"))?;
        {
            let [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11] = &mut p;
            let mut args = [
                std::ptr::addr_of_mut!(*p0).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p1).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p2).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p3).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p4).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p5).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p6).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p7).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p8).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p9).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p10).cast::<c_void>(),
                std::ptr::addr_of_mut!(*p11).cast::<c_void>(),
                std::ptr::addr_of_mut!(phid).cast::<c_void>(),
                std::ptr::addr_of_mut!(pint).cast::<c_void>(),
                std::ptr::addr_of_mut!(psg).cast::<c_void>(),
                std::ptr::addr_of_mut!(psu).cast::<c_void>(),
                std::ptr::addr_of_mut!(psd).cast::<c_void>(),
            ];
            self.enqueue(self.kernels[K_MOE_ROUTE], 1, 32, &mut args)?;
        }
        let hc_floats = off_mixed + hidden - rank;
        self.ensure_readback(128 + hc_floats.saturating_mul(4))?;
        let stream = self.stream as *mut c_void;
        // SAFETY: rb_host ghim, đủ chỗ; nguồn là bộ nhớ device của context; cùng stream.
        self.check(unsafe {
            (self.api.dtoh_async)(self.rb_host as *mut c_void, rbd, 100, stream)
        })?;
        self.check(unsafe {
            (self.api.dtoh_async)(
                (self.rb_host + 128) as *mut c_void,
                self.hcb + (rank.saturating_mul(4) as u64),
                hc_floats.saturating_mul(4),
                stream,
            )
        })?;
        // SAFETY: event do ensure_readback tạo.
        self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
        let gu = DevMat {
            ptr: 0,
            rows: inter,
            cols: hidden,
            kind: kinds[0],
        };
        let dm = DevMat {
            ptr: 0,
            rows: hidden,
            cols: inter,
            kind: kinds[1],
        };
        if batched_shared {
            self.launch_q2_batch(gu, tg, tg + 144, tg + 288, 18)?;
        } else {
            self.launch_q2_batch(gu, tg, tg + 144, tg + 288, 16)?;
            self.launch_kind(sg, x_dev, g + (8 * inter * 4) as u64)?;
            self.launch_kind(su, x_dev, u + (8 * inter * 4) as u64)?;
        }
        self.launch_swiglu(g, u, h, i9)?;
        if batched_shared {
            self.launch_q2_batch(dm, td, td + 72, td + 144, 9)?;
        } else {
            self.launch_q2_batch(dm, td, td + 72, td + 144, 8)?;
            self.launch_kind(sd, h + (8 * inter * 4) as u64, d + (8 * hidden * 4) as u64)?;
        }
        self.launch_mix_experts(d, a, y, hidden, 9)?;
        // SAFETY: event vừa ghi trên stream này.
        self.check(unsafe { (self.api.event_sync)(self.rb_event as *mut c_void) })?;
        // SAFETY: DtoH trước event đã xong; rb_host đủ 128 byte + `hc_floats` f32.
        let words = unsafe { std::slice::from_raw_parts(self.rb_host as *const u32, 25) };
        rb.copy_from_slice(words);
        // SAFETY: như trên.
        let hcv =
            unsafe { std::slice::from_raw_parts((self.rb_host + 128) as *const f32, hc_floats) };
        inject.copy_from_slice(&hcv[..hc]);
        mixed.copy_from_slice(&hcv[off_mixed - rank..off_mixed - rank + hidden]);
        Ok(y)
    }

    /// Đợi stream, đọc `inject` (và `mixed` nếu cần) của lần `hc_res` gần nhất. Một DtoH.
    pub(crate) fn mix_read(
        &mut self,
        inject: &mut [f32],
        mixed: Option<&mut [f32]>,
    ) -> Result<(), GpuError> {
        let (off_mixed, rank, hc, hidden) = self.hc_shape;
        if self.hcb == 0 || inject.len() != hc || mixed.as_ref().is_some_and(|m| m.len() != hidden)
        {
            return Err(GpuError::msg("đọc HC lệch kích thước"));
        }
        self.bind()?;
        self.stream_sync()?;
        match mixed {
            Some(mixed) => {
                let mut all = vec![0f32; off_mixed + hidden - rank];
                self.dtoh_bytes(
                    f32_bytes_mut(&mut all),
                    self.hcb + (rank.saturating_mul(4) as u64),
                )?;
                inject.copy_from_slice(&all[..hc]);
                mixed.copy_from_slice(&all[off_mixed - rank..]);
            }
            None => {
                self.dtoh_bytes(
                    f32_bytes_mut(inject),
                    self.hcb + (rank.saturating_mul(4) as u64),
                )?;
            }
        }
        Ok(())
    }

    /// `R[s] += (src + extra) * gain[s]` trên card, nhân rồi cộng làm tròn riêng như CPU.
    /// `src` là con trỏ device (0 thì lấy `host` chép lên). Không đợi.
    pub(crate) fn hc_combine(
        &mut self,
        src: u64,
        host: Option<&[f32]>,
        extra: Option<&[f32]>,
        gains: &[f32],
        hidden: usize,
    ) -> Result<(), GpuError> {
        let hc = gains.len();
        let total = hc.saturating_mul(hidden);
        if hc == 0
            || total.saturating_mul(4) > self.res_cap
            || host.is_some_and(|h| h.len() != hidden)
            || extra.is_some_and(|e| e.len() != hidden)
            || (src == 0) == host.is_none()
        {
            return Err(GpuError::msg("combine lệch kích thước"));
        }
        self.bind()?;
        // comb = [gain (hc, đệm lên 4)] [host hoặc extra (hidden)]
        let off_v = hc.next_multiple_of(4);
        let need = (off_v + hidden).saturating_mul(4);
        if need > self.comb_cap {
            let old = self.comb;
            self.comb = 0;
            self.comb_cap = 0;
            self.free_ptr(old);
            self.comb = self.alloc(need)?;
            self.comb_cap = need;
        }
        let gain_ptr = self.comb;
        let v_ptr = self.comb + (off_v.saturating_mul(4) as u64);
        self.htod_bytes(gain_ptr, f32_bytes(gains))?;
        let (psrc, pextra) = match (host, extra) {
            (Some(h), _) => {
                self.htod_bytes(v_ptr, f32_bytes(h))?;
                (v_ptr, 0u64)
            }
            (None, Some(e)) => {
                self.htod_bytes(v_ptr, f32_bytes(e))?;
                (src, v_ptr)
            }
            (None, None) => (src, 0u64),
        };
        let Some(ptotal) = u32::try_from(total).ok() else {
            return Err(GpuError::msg("residual quá dài"));
        };
        let phidden = u32::try_from(hidden).unwrap_or(0);
        // L8: treo lại; `hc_res` kế gộp vào `comb_rms`, lệnh khác launch qua `bind`.
        self.comb_pending
            .set(Some((psrc, pextra, gain_ptr, phidden, ptotal)));
        Ok(())
    }

    /// GEMV với `x` từ host, kết quả ở lại card (`self.y`). Không đợi.
    pub(crate) fn gemv_enqueue(&mut self, mat: DevMat, x: &[f32]) -> Result<u64, GpuError> {
        if x.len() != mat.cols || mat.rows == 0 {
            return Err(GpuError::msg("GEMV lệch kích thước"));
        }
        self.bind()?;
        self.grow_x(mat.cols.saturating_mul(4))?;
        self.grow_y(mat.rows.saturating_mul(4))?;
        self.htod_bytes(self.x, f32_bytes(x))?;
        self.launch_kind(mat, self.x, self.y)?;
        Ok(self.y)
    }

    pub(crate) fn gdn_heads(&mut self, job: &mut GdnLaunch<'_>) -> Result<(), GpuError> {
        let d = job.d;
        let n_qk = job.n_qk;
        if d != 128 || n_qk == 0 || job.state == 0 {
            return Err(GpuError::msg("GDN chỉ chạy head 128"));
        }
        let n_v = job.g.len();
        if job.q.len() != n_qk * d
            || job.k.len() != n_qk * d
            || job.v.len() != n_v * d
            || job.z.len() != n_v * d
            || job.beta.len() != n_v
            || job.norm.len() != d
            || job.out.len() != n_v * d
            || n_v == 0
        {
            return Err(GpuError::msg("GDN lệch kích thước"));
        }
        let off_q = 0usize;
        let off_k = n_qk * d;
        let off_v = off_k + n_qk * d;
        let off_z = off_v + n_v * d;
        let off_g = off_z + n_v * d;
        let off_beta = off_g + n_v;
        let off_norm = off_beta + n_v;
        let off_o = off_norm + d;
        let need = off_o + n_v * d;
        self.bind()?;
        self.grow_scratch(need.saturating_mul(4))?;
        self.htod_bytes(self.at(off_q), f32_bytes(job.q))?;
        self.htod_bytes(self.at(off_k), f32_bytes(job.k))?;
        self.htod_bytes(self.at(off_v), f32_bytes(job.v))?;
        self.htod_bytes(self.at(off_z), f32_bytes(job.z))?;
        self.htod_bytes(self.at(off_g), f32_bytes(job.g))?;
        self.htod_bytes(self.at(off_beta), f32_bytes(job.beta))?;
        self.htod_bytes(self.at(off_norm), f32_bytes(job.norm))?;
        let mut ps = job.state;
        let mut pq = self.at(off_q);
        let mut pk = self.at(off_k);
        let mut pv = self.at(off_v);
        let mut pz = self.at(off_z);
        let mut pg = self.at(off_g);
        let mut pb = self.at(off_beta);
        let mut pn = self.at(off_norm);
        let mut po = self.at(off_o);
        let mut pd = u32::try_from(d).unwrap_or(0);
        let mut pnqk = u32::try_from(n_qk).unwrap_or(0);
        let mut peps = job.eps;
        let mut args = [
            std::ptr::addr_of_mut!(ps).cast::<c_void>(),
            std::ptr::addr_of_mut!(pq).cast::<c_void>(),
            std::ptr::addr_of_mut!(pk).cast::<c_void>(),
            std::ptr::addr_of_mut!(pv).cast::<c_void>(),
            std::ptr::addr_of_mut!(pz).cast::<c_void>(),
            std::ptr::addr_of_mut!(pg).cast::<c_void>(),
            std::ptr::addr_of_mut!(pb).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
            std::ptr::addr_of_mut!(po).cast::<c_void>(),
            std::ptr::addr_of_mut!(pd).cast::<c_void>(),
            std::ptr::addr_of_mut!(pnqk).cast::<c_void>(),
            std::ptr::addr_of_mut!(peps).cast::<c_void>(),
        ];
        let grid = u32::try_from(n_v).map_err(|_| GpuError::msg("quá nhiều head"))?;
        if d == 128 {
            self.enqueue(self.kernels[K_GDN2], grid, 512, &mut args)?;
        } else {
            let block = u32::try_from(d).map_err(|_| GpuError::msg("head quá dài"))?;
            self.enqueue(self.kernels[K_GDN], grid, block, &mut args)?;
        }
        self.stream_sync()?;
        self.dtoh_bytes(f32_bytes_mut(job.out), po)
    }

    /// qkv, beta, conv, silu, L2 trên card. Chỉ kéo beta về host.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_phase1(
        &mut self,
        qkv: DevMat,
        beta: DevMat,
        x: &[f32],
        x_dev: u64,
        conv_w: &[f32],
        conv_dev: u64,
        hist: u64,
        channels: usize,
        k: usize,
        n_qk: usize,
        d: usize,
        eps: f32,
        ba: &mut [f32],
        inject: Option<&mut [f32]>,
    ) -> Result<(), GpuError> {
        let x_len = if x_dev != 0 { qkv.cols } else { x.len() };
        if k == 0
            || d != 128
            || x_len != qkv.cols
            || x_len != beta.cols
            || ba.len() != beta.rows
            || conv_w.len() != k.saturating_mul(channels)
            || qkv.rows < channels
        {
            return Err(GpuError::msg("DeltaNet phase 1 lệch kích thước"));
        }
        self.bind()?;
        self.grow_x(x_len.saturating_mul(4))?;
        self.grow_y(qkv.rows.saturating_mul(4))?;
        let conv_bytes = conv_w.len().saturating_mul(4);
        self.grow_scratch(beta.rows.saturating_mul(4).saturating_add(conv_bytes))?;
        // `x_dev` khác 0: `x` đã nằm trên card (mixed của HC), không chép lên.
        let xp = if x_dev != 0 {
            x_dev
        } else {
            self.htod_bytes(self.x, f32_bytes(x))?;
            self.x
        };
        // `conv_dev` khác 0: trọng số conv đã ghim trên card, khỏi chép 128 KB mỗi lớp.
        let conv_ptr = if conv_dev != 0 {
            conv_dev
        } else {
            let ptr = self.scratch + (beta.rows.saturating_mul(4) as u64);
            self.htod_bytes(ptr, f32_bytes(conv_w))?;
            ptr
        };
        // L2: `beta` trước, rồi đọc sớm `ba` (+ `inject` của HC) qua buffer ghim và một
        // event; GEMV qkv/conv/silu/l2 vẫn chạy trên card trong lúc host tính beta/g và
        // xếp phase 2. Các kernel độc lập nên kết quả trùng bit với thứ tự cũ.
        self.launch_kind(beta, xp, self.scratch)?;
        let (_, rank, hc, _) = self.hc_shape;
        let inj_len = inject.as_ref().map_or(0, |i| i.len());
        if inject.is_some() && (self.hcb == 0 || inj_len != hc) {
            return Err(GpuError::msg("đọc HC lệch kích thước"));
        }
        let ba_bytes = ba.len().saturating_mul(4);
        self.ensure_readback(ba_bytes.saturating_add(inj_len.saturating_mul(4)))?;
        let stream = self.stream as *mut c_void;
        // SAFETY: rb_host ghim, đủ chỗ; nguồn là bộ nhớ device của context; cùng stream.
        self.check(unsafe {
            (self.api.dtoh_async)(self.rb_host as *mut c_void, self.scratch, ba_bytes, stream)
        })?;
        if inj_len != 0 {
            self.check(unsafe {
                (self.api.dtoh_async)(
                    (self.rb_host + ba_bytes) as *mut c_void,
                    self.hcb + (rank.saturating_mul(4) as u64),
                    inj_len.saturating_mul(4),
                    stream,
                )
            })?;
        }
        // SAFETY: event do ensure_readback tạo.
        self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
        self.launch_kind(qkv, xp, self.y)?;
        self.launch_dwconv(self.y, hist, conv_ptr, self.y, channels, k)?;
        self.launch_silu(self.y, channels)?;
        let q_ptr = self.y;
        let k_ptr = self.y + ((n_qk.saturating_mul(d).saturating_mul(4)) as u64);
        // L8: q và k liền nhau (k = q + n_qk·d), mỗi head một block độc lập → một launch.
        debug_assert_eq!(k_ptr, q_ptr + (n_qk * d * 4) as u64);
        let _ = k_ptr;
        self.launch_l2(q_ptr, n_qk.saturating_mul(2), eps)?;
        // SAFETY: event vừa ghi trên stream này.
        self.check(unsafe { (self.api.event_sync)(self.rb_event as *mut c_void) })?;
        // SAFETY: DtoH trước event đã xong; rb_host đủ `ba_bytes + inj_len * 4` byte.
        let host =
            unsafe { std::slice::from_raw_parts(self.rb_host as *const f32, ba.len() + inj_len) };
        ba.copy_from_slice(&host[..ba.len()]);
        if let Some(inject) = inject {
            inject.copy_from_slice(&host[ba.len()..]);
        }
        Ok(())
    }

    /// Đảm bảo KV cache của `slot` chứa được `need` vị trí. Cấp lại (bội 256 vị trí) thì
    /// số vị trí về 0 để `attn_kv_sync` chép lại từ bản trên host.
    pub(crate) fn attn_kv_reserve(
        &mut self,
        slot: usize,
        need: usize,
        kv_dim: usize,
    ) -> Result<(), GpuError> {
        if self.attn_kv.len() <= slot {
            self.attn_kv.resize(slot + 1, (0, 0, 0));
        }
        let (ptr, cap, _) = self.attn_kv[slot];
        if need <= cap {
            return Ok(());
        }
        let new_cap = need.next_multiple_of(256);
        let fresh = self.alloc(new_cap.saturating_mul(kv_dim).saturating_mul(8))?;
        if ptr != 0 {
            self.free_ptr(ptr);
        }
        self.attn_kv[slot] = (fresh, new_cap, 0);
        Ok(())
    }

    /// Chép các vị trí host có mà card chưa có (`k`, `v`: mọi vị trí, hàng `kv_dim`).
    pub(crate) fn attn_kv_sync(
        &mut self,
        slot: usize,
        k: &[f32],
        v: &[f32],
        kv_dim: usize,
    ) -> Result<(), GpuError> {
        let Some(&(ptr, cap, have)) = self.attn_kv.get(slot) else {
            return Err(GpuError::msg("KV attention chưa cấp"));
        };
        let host_n = k.len() / kv_dim.max(1);
        if ptr == 0 || host_n > cap || v.len() != k.len() {
            return Err(GpuError::msg("KV attention lệch kích thước"));
        }
        let from = if have > host_n { 0 } else { have };
        if from < host_n {
            self.bind()?;
            let row = kv_dim.saturating_mul(4) as u64;
            let span = from * kv_dim..host_n * kv_dim;
            self.htod_bytes(ptr + from as u64 * row, f32_bytes(&k[span.clone()]))?;
            self.htod_bytes(ptr + (cap + from) as u64 * row, f32_bytes(&v[span]))?;
        }
        self.attn_kv[slot].2 = host_n;
        Ok(())
    }

    /// L11: q/k/v/indexer GEMV, norm + RoPE, ghi KV, attention decode, GEMV output — tất cả
    /// trên card. Đọc sớm (buffer ghim + event) k/v/khoá indexer mới và `inject` của HC;
    /// chỉ đợi tới đó, decode + output vẫn chạy khi host làm tiếp. Trả con trỏ output.
    pub(crate) fn attn_step(&mut self, j: &mut AttnLaunch<'_>) -> Result<u64, GpuError> {
        let head = j.head;
        let kv_dim = j.n_kv.saturating_mul(head);
        let [mq, mk, mv, mi] = j.mats;
        let Some(&(kv_ptr, cap, have)) = self.attn_kv.get(j.slot) else {
            return Err(GpuError::msg("KV attention chưa cấp"));
        };
        let n_pos = have + 1;
        let (_, rank, hc, _) = self.hc_shape;
        if head != 256
            || j.n_q == 0
            || j.n_kv == 0
            || !j.n_q.is_multiple_of(j.n_kv)
            || kv_ptr == 0
            || n_pos > cap
            || n_pos > super::ATTN_MAX_POS
            || mq.rows != j.n_q * head * 2
            || mk.rows != kv_dim
            || mv.rows != kv_dim
            || j.out.cols != j.n_q * head
            || j.kv_new.len() != 2 * kv_dim + mi.rows
            || j.table.len() > head
            || !j.table.len().is_multiple_of(2)
            || j.inject.len() != hc
            || self.hcb == 0
        {
            return Err(GpuError::msg("attention trên card lệch kích thước"));
        }
        self.bind()?;
        let r4 = |n: usize| n.next_multiple_of(4);
        let off_qg = 0usize;
        let off_k = r4(mq.rows);
        let off_v = off_k + r4(kv_dim);
        let off_i = off_v + r4(kv_dim);
        let off_qn = off_i + r4(mi.rows);
        let off_att = off_qn + j.n_q * head;
        let off_tab = off_att + j.n_q * head;
        // L12: split-K khi đủ vị trí; mỗi (head, phần) ghi (max, sum, pad, pad, acc[256]).
        let splits = n_pos.div_ceil(ATTN_SPLIT_POS).clamp(1, ATTN_SPLIT_MAX);
        let off_part = off_tab + r4(j.table.len().max(4));
        let total = off_part + j.n_q * splits * 260;
        self.grow_scratch(total.saturating_mul(4))?;
        self.grow_y(j.out.rows.saturating_mul(4))?;
        if !j.table.is_empty() {
            self.htod_bytes(self.at(off_tab), f32_bytes(j.table))?;
        }
        let xp = j.x_dev;
        self.launch_kind(mq, xp, self.at(off_qg))?;
        self.launch_kind(mk, xp, self.at(off_k))?;
        self.launch_kind(mv, xp, self.at(off_v))?;
        self.launch_kind(mi, xp, self.at(off_i))?;
        let row = kv_dim.saturating_mul(4) as u64;
        let kc = kv_ptr;
        let vc = kv_ptr + cap as u64 * row;
        let kc_pos = kc + have as u64 * row;
        let vc_pos = vc + have as u64 * row;
        {
            let mut pqg = self.at(off_qg);
            let mut pk = self.at(off_k);
            let mut pv = self.at(off_v);
            let mut pqw = j.q_norm;
            let mut pkw = j.k_norm;
            let mut ptab = self.at(off_tab);
            let mut phalf = (j.table.len() / 2) as u32;
            let mut pqo = self.at(off_qn);
            let mut pko = kc_pos;
            let mut pvo = vc_pos;
            let mut peps = j.eps;
            let mut pnq = j.n_q as u32;
            let mut args = [
                std::ptr::addr_of_mut!(pqg).cast::<c_void>(),
                std::ptr::addr_of_mut!(pk).cast::<c_void>(),
                std::ptr::addr_of_mut!(pv).cast::<c_void>(),
                std::ptr::addr_of_mut!(pqw).cast::<c_void>(),
                std::ptr::addr_of_mut!(pkw).cast::<c_void>(),
                std::ptr::addr_of_mut!(ptab).cast::<c_void>(),
                std::ptr::addr_of_mut!(phalf).cast::<c_void>(),
                std::ptr::addr_of_mut!(pqo).cast::<c_void>(),
                std::ptr::addr_of_mut!(pko).cast::<c_void>(),
                std::ptr::addr_of_mut!(pvo).cast::<c_void>(),
                std::ptr::addr_of_mut!(peps).cast::<c_void>(),
                std::ptr::addr_of_mut!(pnq).cast::<c_void>(),
            ];
            self.enqueue(
                self.kernels[K_ATTN_PREP],
                (j.n_q + j.n_kv) as u32,
                256,
                &mut args,
            )?;
        }
        let kv_bytes = kv_dim * 4;
        let idx_bytes = mi.rows * 4;
        let inj_bytes = hc * 4;
        self.ensure_readback(2 * kv_bytes + idx_bytes + inj_bytes)?;
        let stream = self.stream as *mut c_void;
        let host = self.rb_host;
        let copies = [
            (host, kc_pos, kv_bytes),
            (host + kv_bytes, vc_pos, kv_bytes),
            (host + 2 * kv_bytes, self.at(off_i), idx_bytes),
            (
                host + 2 * kv_bytes + idx_bytes,
                self.hcb + (rank.saturating_mul(4) as u64),
                inj_bytes,
            ),
        ];
        for (dst, src, bytes) in copies {
            // SAFETY: rb_host ghim, đủ chỗ; nguồn là bộ nhớ device của context; cùng stream.
            self.check(unsafe { (self.api.dtoh_async)(dst as *mut c_void, src, bytes, stream) })?;
        }
        // SAFETY: event do ensure_readback tạo.
        self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
        {
            let mut pq = self.at(off_qn);
            let mut pk = kc;
            let mut pv = vc;
            let mut pg = self.at(off_qg);
            let mut po = self.at(off_att);
            let mut pnpos = n_pos as u32;
            let mut pkvd = kv_dim as u32;
            let mut pgroup = (j.n_q / j.n_kv) as u32;
            let mut pscale = 1.0 / (head as f32).sqrt();
            let mut args = [
                std::ptr::addr_of_mut!(pq).cast::<c_void>(),
                std::ptr::addr_of_mut!(pk).cast::<c_void>(),
                std::ptr::addr_of_mut!(pv).cast::<c_void>(),
                std::ptr::addr_of_mut!(pg).cast::<c_void>(),
                std::ptr::addr_of_mut!(po).cast::<c_void>(),
                std::ptr::addr_of_mut!(pnpos).cast::<c_void>(),
                std::ptr::addr_of_mut!(pkvd).cast::<c_void>(),
                std::ptr::addr_of_mut!(pgroup).cast::<c_void>(),
                std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
            ];
            if splits == 1 {
                self.enqueue(self.kernels[K_ATTN_DEC], j.n_q as u32, 256, &mut args)?;
            }
        }
        if splits > 1 {
            let mut pq = self.at(off_qn);
            let mut pk = kc;
            let mut pv = vc;
            let mut ppart = self.at(off_part);
            let mut pnpos = n_pos as u32;
            let mut pkvd = kv_dim as u32;
            let mut pgroup = (j.n_q / j.n_kv) as u32;
            let mut pscale = 1.0 / (head as f32).sqrt();
            let mut pchunk = n_pos.div_ceil(splits) as u32;
            let mut args = [
                std::ptr::addr_of_mut!(pq).cast::<c_void>(),
                std::ptr::addr_of_mut!(pk).cast::<c_void>(),
                std::ptr::addr_of_mut!(pv).cast::<c_void>(),
                std::ptr::addr_of_mut!(ppart).cast::<c_void>(),
                std::ptr::addr_of_mut!(pnpos).cast::<c_void>(),
                std::ptr::addr_of_mut!(pkvd).cast::<c_void>(),
                std::ptr::addr_of_mut!(pgroup).cast::<c_void>(),
                std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
                std::ptr::addr_of_mut!(pchunk).cast::<c_void>(),
            ];
            self.enqueue_2d(
                self.kernels[K_ATTN_PART],
                j.n_q as u32,
                splits as u32,
                256,
                &mut args,
            )?;
            let mut ppart = self.at(off_part);
            let mut pg = self.at(off_qg);
            let mut po = self.at(off_att);
            let mut pns = splits as u32;
            let mut args = [
                std::ptr::addr_of_mut!(ppart).cast::<c_void>(),
                std::ptr::addr_of_mut!(pg).cast::<c_void>(),
                std::ptr::addr_of_mut!(po).cast::<c_void>(),
                std::ptr::addr_of_mut!(pns).cast::<c_void>(),
            ];
            self.enqueue(self.kernels[K_ATTN_MERGE], j.n_q as u32, 256, &mut args)?;
        }
        self.launch_kind(j.out, self.at(off_att), self.y)?;
        self.attn_kv[j.slot].2 = n_pos;
        // SAFETY: event vừa ghi trên stream này.
        self.check(unsafe { (self.api.event_sync)(self.rb_event as *mut c_void) })?;
        let n_new = j.kv_new.len();
        // SAFETY: các DtoH trước event đã xong; rb_host đủ `n_new + hc` f32.
        let back = unsafe { std::slice::from_raw_parts(host as *const f32, n_new + hc) };
        j.kv_new.copy_from_slice(&back[..n_new]);
        j.inject.copy_from_slice(&back[n_new..]);
        Ok(self.y)
    }

    /// Buffer ghim `bytes` byte và event cho lần đọc sớm của DeltaNet.
    fn ensure_readback(&mut self, bytes: usize) -> Result<(), GpuError> {
        if self.rb_event == 0 {
            let mut event: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
            self.check(unsafe { (self.api.event_create)(&mut event, 2) })?;
            self.rb_event = event as usize;
        }
        if bytes <= self.rb_cap {
            return Ok(());
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: context current; bytes > 0.
        self.check(unsafe { (self.api.host_alloc)(&mut ptr, bytes.max(4096)) })?;
        if self.rb_host != 0 {
            // Lần đọc trước đã xong (event_sync) trước khi tới đây.
            // SAFETY: buffer cũ do lần gọi trước cấp.
            unsafe { (self.api.host_free)(self.rb_host as *mut c_void) };
        }
        self.rb_host = ptr as usize;
        self.rb_cap = bytes.max(4096);
        Ok(())
    }

    /// GDN đọc qkv đang ở trên card, rồi nhân `proj`. Một lần đợi.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_phase2(
        &mut self,
        proj: DevMat,
        state: u64,
        n_qk: usize,
        n_v: usize,
        d: usize,
        eps: f32,
        norm: &[f32],
        g: &[f32],
        beta_h: &[f32],
        y: Option<&mut [f32]>,
    ) -> Result<u64, GpuError> {
        if d != 128
            || state == 0
            || g.len() != n_v
            || beta_h.len() != n_v
            || norm.len() != d
            || proj.cols != n_v.saturating_mul(d)
            || y.as_ref().is_some_and(|y| y.len() != proj.rows)
        {
            return Err(GpuError::msg("DeltaNet phase 2 lệch kích thước"));
        }
        if proj.rows.saturating_mul(4) > self.y_cap {
            return Err(GpuError::msg("buffer qkv không đủ chỗ cho ssm_out"));
        }
        self.grow_x(n_v.saturating_mul(d).saturating_mul(4))?;
        let o = self.x;
        let q = self.y;
        let k = self.y + ((n_qk.saturating_mul(d).saturating_mul(4)) as u64);
        let v = self.y + ((n_qk.saturating_mul(2).saturating_mul(d).saturating_mul(4)) as u64);
        let z = self.y
            + (((n_qk.saturating_mul(2).saturating_add(n_v))
                .saturating_mul(d)
                .saturating_mul(4)) as u64);
        self.gdn_ptrs(state, q, k, v, z, g, beta_h, norm, n_qk, n_v, d, eps, o)?;
        let y_ptr = self.y;
        self.launch_kind(proj, o, y_ptr)?;
        // Không có `y`: kết quả ở lại card (`y_ptr`) cho `hc_combine`, không đợi.
        if let Some(y) = y {
            self.stream_sync()?;
            self.dtoh_bytes(f32_bytes_mut(y), y_ptr)?;
        }
        Ok(y_ptr)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_ptrs(
        &mut self,
        state: u64,
        q: u64,
        k: u64,
        v: u64,
        z: u64,
        g: &[f32],
        beta: &[f32],
        norm: &[f32],
        n_qk: usize,
        n_v: usize,
        d: usize,
        eps: f32,
        o: u64,
    ) -> Result<(), GpuError> {
        let off_g = 0usize;
        let off_b = n_v;
        let off_n = n_v.saturating_mul(2);
        let need = off_n.saturating_add(d);
        self.grow_scratch(need.saturating_mul(4))?;
        // g, beta, norm liền nhau trong scratch: một HtoD thay vì ba.
        let mut packed = Vec::with_capacity(need);
        packed.extend_from_slice(g);
        packed.extend_from_slice(beta);
        packed.extend_from_slice(norm);
        self.htod_bytes(self.at(off_g), f32_bytes(&packed))?;
        let mut ps = state;
        let mut pq = q;
        let mut pk = k;
        let mut pv = v;
        let mut pz = z;
        let mut pg = self.at(off_g);
        let mut pb = self.at(off_b);
        let mut pn = self.at(off_n);
        let mut po = o;
        let mut pd = u32::try_from(d).unwrap_or(0);
        let mut pnqk = u32::try_from(n_qk).unwrap_or(0);
        let mut peps = eps;
        let mut args = [
            std::ptr::addr_of_mut!(ps).cast::<c_void>(),
            std::ptr::addr_of_mut!(pq).cast::<c_void>(),
            std::ptr::addr_of_mut!(pk).cast::<c_void>(),
            std::ptr::addr_of_mut!(pv).cast::<c_void>(),
            std::ptr::addr_of_mut!(pz).cast::<c_void>(),
            std::ptr::addr_of_mut!(pg).cast::<c_void>(),
            std::ptr::addr_of_mut!(pb).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
            std::ptr::addr_of_mut!(po).cast::<c_void>(),
            std::ptr::addr_of_mut!(pd).cast::<c_void>(),
            std::ptr::addr_of_mut!(pnqk).cast::<c_void>(),
            std::ptr::addr_of_mut!(peps).cast::<c_void>(),
        ];
        let grid = u32::try_from(n_v).map_err(|_| GpuError::msg("quá nhiều head"))?;
        if d != 128 {
            return Err(GpuError::msg("gdn2 cần d = 128"));
        }
        self.enqueue(self.kernels[K_GDN2], grid, 512, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dwconv(
        &self,
        cur: u64,
        hist: u64,
        w: u64,
        out: u64,
        channels: usize,
        k: usize,
    ) -> Result<(), GpuError> {
        let mut pcur = cur;
        let mut ph = hist;
        let mut pw = w;
        let mut po = out;
        let mut pch = u32::try_from(channels).unwrap_or(0);
        let mut pk = u32::try_from(k).unwrap_or(0);
        let mut args = [
            std::ptr::addr_of_mut!(pcur).cast::<c_void>(),
            std::ptr::addr_of_mut!(ph).cast::<c_void>(),
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(po).cast::<c_void>(),
            std::ptr::addr_of_mut!(pch).cast::<c_void>(),
            std::ptr::addr_of_mut!(pk).cast::<c_void>(),
        ];
        let grid = (channels as u32).div_ceil(128);
        self.enqueue(self.kernels[K_DWCONV], grid, 128, &mut args)
    }

    fn launch_silu(&self, x: u64, n: usize) -> Result<(), GpuError> {
        let mut px = x;
        let mut pn = u32::try_from(n).unwrap_or(0);
        let mut args = [
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
        ];
        self.enqueue(
            self.kernels[K_SILU],
            (n as u32).div_ceil(128),
            128,
            &mut args,
        )
    }

    fn launch_l2(&self, x: u64, heads: usize, eps: f32) -> Result<(), GpuError> {
        if heads == 0 {
            return Ok(());
        }
        let mut px = x;
        let mut ph = u32::try_from(heads).unwrap_or(0);
        let mut pe = eps;
        let mut args = [
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(ph).cast::<c_void>(),
            std::ptr::addr_of_mut!(pe).cast::<c_void>(),
        ];
        let grid = u32::try_from(heads).unwrap_or(0);
        self.enqueue(self.kernels[K_L2], grid, 128, &mut args)
    }

    pub(crate) fn alloc_zero(&mut self, bytes: usize) -> Result<u64, GpuError> {
        let ptr = self.alloc(bytes)?;
        if let Err(err) = self.memset_zero(ptr, bytes) {
            self.free_ptr(ptr);
            return Err(err);
        }
        Ok(ptr)
    }

    fn at(&self, floats: usize) -> u64 {
        self.scratch + (floats.saturating_mul(4) as u64)
    }

    fn htod_async(&self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: src sống đến lần stream_sync của caller; dst thuộc context hiện tại.
        self.check(unsafe {
            (self.api.htod_async)(
                dst,
                src.as_ptr().cast(),
                src.len(),
                self.stream as *mut c_void,
            )
        })
    }

    fn htod_bytes(&self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        // Caller giữ `src` đến lần stream_sync kế, trước khi đọc kết quả về host.
        self.htod_async(dst, src)
    }

    fn dtoh_bytes(&self, dst: &mut [u8], src: u64) -> Result<(), GpuError> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: dst đủ dài; src là bộ nhớ device, kernel trên stream đã sync.
        self.check(unsafe { (self.api.dtoh)(dst.as_mut_ptr().cast(), src, dst.len()) })
    }

    fn memset_zero(&self, ptr: u64, bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        // SAFETY: ptr vừa alloc trong context này. Lệnh nằm trên stream tính,
        // trước kernel đọc cùng vùng nhớ.
        self.check(unsafe { (self.api.memset_async)(ptr, 0, bytes, self.stream as *mut c_void) })
    }

    fn enqueue(
        &self,
        func: usize,
        grid: u32,
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        self.enqueue_2d(func, grid, 1, block, args)
    }

    fn enqueue_2d(
        &self,
        func: usize,
        grid: u32,
        grid_y: u32,
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        if grid == 0 || grid_y == 0 {
            return Ok(());
        }
        let shape = self.kshape.replace((0, 0, 0, 0));
        let timed = match &self.kprof {
            Some(prof) => Some(self.kprof_begin(prof, func, shape)?),
            None => None,
        };
        // HtoD và memset đã nằm trên stream này, nên kernel thấy bản copy đã xong.
        // SAFETY: context current; driver chép args trước khi trả; stream còn sống.
        let launched = self.check(unsafe {
            (self.api.launch)(
                func as *mut c_void,
                grid,
                grid_y,
                1,
                block,
                1,
                1,
                0,
                self.stream as *mut c_void,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        });
        if let Some(end) = timed {
            // SAFETY: event do kprof_begin tạo, stream còn sống.
            self.check(unsafe {
                (self.api.event_record)(end as *mut c_void, self.stream as *mut c_void)
            })?;
        }
        launched
    }

    /// Ghi event bắt đầu cho kernel `func`, trả event kết thúc.
    fn kprof_begin(
        &self,
        prof: &std::cell::RefCell<KernelProfile>,
        func: usize,
        shape: (u32, u32, u32, u64),
    ) -> Result<usize, GpuError> {
        let mut prof = prof.borrow_mut();
        if prof.used == prof.events.len() {
            let mut pair = [0usize; 2];
            for slot in &mut pair {
                let mut event: *mut c_void = std::ptr::null_mut();
                // SAFETY: context current; 0 = event có đo thời gian.
                self.check(unsafe { (self.api.event_create)(&mut event, 0) })?;
                *slot = event as usize;
            }
            prof.events.push((pair[0], pair[1]));
        }
        let (start, end) = prof.events[prof.used];
        prof.used += 1;
        let kernel = self
            .kernels
            .iter()
            .position(|&k| k == func)
            .unwrap_or(usize::MAX);
        prof.keys
            .push(((kernel, shape.0, shape.1, shape.2), shape.3));
        // SAFETY: event vừa tạo/dùng lại, stream còn sống.
        self.check(unsafe {
            (self.api.event_record)(start as *mut c_void, self.stream as *mut c_void)
        })?;
        Ok(end)
    }

    /// Đợi card, cộng thời gian mọi kernel đã đo từ lần trước theo khoá, rồi đặt lại.
    /// `kprof span_us=.. sum_us=.. tên:rows:cols:n=calls,us,bytes;...`; rỗng khi tắt.
    pub(crate) fn kprof_flush(&mut self) -> Result<String, GpuError> {
        let Some(prof) = &self.kprof else {
            return Ok(String::new());
        };
        self.bind()?;
        self.stream_sync()?;
        let mut prof = prof.borrow_mut();
        let mut acc: std::collections::BTreeMap<KernelKey, (u64, f64, u64)> =
            std::collections::BTreeMap::new();
        let mut sum = 0f64;
        let mut span = 0f32;
        for i in 0..prof.used {
            let (start, end) = prof.events[i];
            let mut ms = 0f32;
            // SAFETY: hai event đã ghi trên stream vừa sync.
            self.check(unsafe {
                (self.api.event_elapsed)(&mut ms, start as *mut c_void, end as *mut c_void)
            })?;
            let (key, bytes) = prof.keys[i];
            let entry = acc.entry(key).or_default();
            entry.0 += 1;
            entry.1 += f64::from(ms) * 1000.0;
            entry.2 += bytes;
            sum += f64::from(ms) * 1000.0;
        }
        if prof.used > 0 {
            let first = prof.events[0].0;
            let last = prof.events[prof.used - 1].1;
            // SAFETY: như trên.
            self.check(unsafe {
                (self.api.event_elapsed)(&mut span, first as *mut c_void, last as *mut c_void)
            })?;
        }
        prof.used = 0;
        prof.keys.clear();
        let mut out = format!(
            "kprof span_us={:.0} sum_us={sum:.0}",
            f64::from(span) * 1000.0
        );
        for ((kernel, rows, cols, n), (calls, us, bytes)) in acc {
            let name = KERNEL_NAMES
                .get(kernel)
                .map_or("?".into(), |c| c.to_string_lossy().into_owned());
            out.push_str(&format!(
                " {name}:{rows}:{cols}:{n}={calls},{us:.1},{bytes}"
            ));
        }
        Ok(out)
    }

    pub(crate) fn sync_copies(&self) -> Result<(), GpuError> {
        self.copy_sync()?;
        self.stream_sync()
    }

    fn stream_sync(&self) -> Result<(), GpuError> {
        // SAFETY: stream do open tạo và chưa destroy.
        self.check(unsafe { (self.api.stream_sync)(self.stream as *mut c_void) })?;
        Ok(())
    }

    fn launch_kind(&self, mat: DevMat, x: u64, y: u64) -> Result<(), GpuError> {
        if self.kprof.is_some() {
            self.kshape
                .set((mat.rows as u32, mat.cols as u32, 1, mat_bytes(&mat)));
        }
        let Some(rows) = u32::try_from(mat.rows).ok() else {
            return Err(GpuError::msg("quá nhiều hàng cho grid CUDA"));
        };
        let Some(cols) = u32::try_from(mat.cols).ok() else {
            return Err(GpuError::msg("quá nhiều cột cho GEMV CUDA"));
        };
        let mut pw = mat.ptr;
        let mut px = x;
        let mut py = y;
        let mut pcols = cols;
        match mat.kind {
            DevKind::Q4 | DevKind::Q6 if x.is_multiple_of(16) && mat.cols.is_multiple_of(256) => {
                self.launch_q2(mat, x, y, split_for(mat.cols))
            }
            DevKind::Q4 | DevKind::Q6 => {
                if !mat.cols.is_multiple_of(256) {
                    return Err(GpuError::msg("cột không chia hết 256"));
                }
                let func = if matches!(mat.kind, DevKind::Q4) {
                    self.kernels[K_Q4]
                } else {
                    self.kernels[K_Q6]
                };
                let mut args = [
                    std::ptr::addr_of_mut!(pw).cast::<c_void>(),
                    std::ptr::addr_of_mut!(px).cast::<c_void>(),
                    std::ptr::addr_of_mut!(py).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
                ];
                self.enqueue(func, rows, WARP, &mut args)
            }
            DevKind::F16 | DevKind::F32 => {
                let mut pesz = if matches!(mat.kind, DevKind::F16) {
                    2u32
                } else {
                    4
                };
                let mut args = [
                    std::ptr::addr_of_mut!(pw).cast::<c_void>(),
                    std::ptr::addr_of_mut!(px).cast::<c_void>(),
                    std::ptr::addr_of_mut!(py).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pesz).cast::<c_void>(),
                ];
                self.enqueue(self.kernels[K_GEMV], rows, BLOCK, &mut args)
            }
        }
    }

    /// Q4_K/Q6_K GEMV bản 2 (`gen_gemv2.py`): 4 warp mỗi khối, `split` warp chia một hàng.
    /// `x` phải căn 16 byte.
    /// Gom các GEMV của mỗi pha thành nhóm cùng loại và hình dạng, ghi bảng con trỏ của mọi
    /// nhóm vào scratch từ `off_tab` (số f32) bằng một lần copy. Phần tử không gom được
    /// (loại khác Q4_K/Q6_K, x lệch căn) thành nhóm một phần tử, chạy bằng `launch_kind`.
    /// `head = Some((off, v))`: `v` nằm ở `off` (số f32), ngay trước `off_tab`; chép chung
    /// với bảng trong một HtoD.
    fn batch_tables(
        &self,
        phases: &[&[(DevMat, u64, u64)]],
        off_tab: usize,
        head: Option<(usize, &[f32])>,
    ) -> Result<Vec<Vec<Batch>>, GpuError> {
        let mut host: Vec<u64> = Vec::new();
        let mut plans = Vec::with_capacity(phases.len());
        for items in phases {
            let mut groups: Vec<(Vec<usize>, bool)> = Vec::new();
            for (index, (mat, x, _)) in items.iter().enumerate() {
                let batchable = matches!(mat.kind, DevKind::Q4 | DevKind::Q6)
                    && x.is_multiple_of(16)
                    && mat.cols.is_multiple_of(256);
                let found = groups.iter_mut().find(|(members, ok)| {
                    let head = items[members[0]].0;
                    *ok && batchable
                        && head.kind as u32 == mat.kind as u32
                        && head.rows == mat.rows
                        && head.cols == mat.cols
                });
                match found {
                    Some((members, _)) => members.push(index),
                    None => groups.push((vec![index], batchable)),
                }
            }
            let mut plan = Vec::with_capacity(groups.len());
            for (members, ok) in groups {
                if !ok || members.len() == 1 {
                    plan.push(Batch { members, tab: None });
                    continue;
                }
                let start = host.len();
                host.extend(members.iter().map(|&i| items[i].0.ptr));
                host.extend(members.iter().map(|&i| items[i].1));
                host.extend(members.iter().map(|&i| items[i].2));
                let tab = self.at(off_tab) + (start * 8) as u64;
                plan.push(Batch {
                    members,
                    tab: Some(tab),
                });
            }
            plans.push(plan);
        }
        let tab_bytes = host.iter().flat_map(|p| p.to_le_bytes());
        match head {
            Some((off, v)) if off + v.len() <= off_tab => {
                // Một HtoD: `v`, đệm 0 tới `off_tab`, rồi bảng con trỏ (nếu có).
                let mut bytes: Vec<u8> = Vec::with_capacity((off_tab - off) * 4 + host.len() * 8);
                bytes.extend_from_slice(f32_bytes(v));
                bytes.resize((off_tab - off) * 4, 0);
                if !host.is_empty() {
                    bytes.extend(tab_bytes);
                }
                self.htod_bytes(self.at(off), &bytes)?;
            }
            Some(_) => return Err(GpuError::msg("đầu bảng chồng lên bảng con trỏ")),
            None => {
                if !host.is_empty() {
                    let bytes: Vec<u8> = tab_bytes.collect();
                    self.htod_bytes(self.at(off_tab), &bytes)?;
                }
            }
        }
        Ok(plans)
    }

    fn launch_batches(&self, items: &[(DevMat, u64, u64)], plan: &[Batch]) -> Result<(), GpuError> {
        for batch in plan {
            match batch.tab {
                Some(tab) => {
                    let mat = items[batch.members[0]].0;
                    let n = batch.members.len() as u64;
                    self.launch_q2_batch(mat, tab, tab + 8 * n, tab + 16 * n, n as u32)?;
                }
                None => {
                    for &i in &batch.members {
                        let (mat, x, y) = items[i];
                        self.launch_kind(mat, x, y)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// `n` ma trận cùng loại và hình dạng `mat`; bảng con trỏ w, x, y trên device.
    fn launch_q2_batch(
        &self,
        mat: DevMat,
        tab_w: u64,
        tab_x: u64,
        tab_y: u64,
        n: u32,
    ) -> Result<(), GpuError> {
        let (Ok(rows), Ok(cols)) = (u32::try_from(mat.rows), u32::try_from(mat.cols)) else {
            return Err(GpuError::msg("GEMV v2 quá lớn"));
        };
        let func = match mat.kind {
            DevKind::Q4 => self.kernels[K_Q4V2B],
            DevKind::Q6 => self.kernels[K_Q6V2B],
            _ => return Err(GpuError::msg("GEMV v2 chỉ nhận Q4_K/Q6_K")),
        };
        if self.kprof.is_some() {
            let bytes = mat_bytes(&mat) * u64::from(n);
            self.kshape
                .set((mat.rows as u32, mat.cols as u32, n, bytes));
        }
        let split = split_for(mat.cols);
        let mut pw = tab_w;
        let mut px = tab_x;
        let mut py = tab_y;
        let mut pcols = cols;
        let mut prows = rows;
        let mut psplit = split;
        let mut args = [
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
            std::ptr::addr_of_mut!(prows).cast::<c_void>(),
            std::ptr::addr_of_mut!(psplit).cast::<c_void>(),
        ];
        let rows_per_block = 4 / split;
        self.enqueue_2d(func, rows.div_ceil(rows_per_block), n, 128, &mut args)
    }

    /// Như `launch_q2` nhưng `y[r] = acc·scale`, rồi `silu` khi `r < rank` (`scale_silu` gộp).
    fn launch_q2_ss(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        split: u32,
        rank: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        if !matches!(split, 1 | 2 | 4) || !mat.cols.is_multiple_of(256) || !x.is_multiple_of(16) {
            return Err(GpuError::msg("GEMV v2: split, cột hoặc căn x không hợp lệ"));
        }
        let (Ok(rows), Ok(cols), Ok(rank)) = (
            u32::try_from(mat.rows),
            u32::try_from(mat.cols),
            u32::try_from(rank),
        ) else {
            return Err(GpuError::msg("GEMV v2 quá lớn"));
        };
        let func = match mat.kind {
            DevKind::Q4 => self.kernels[K_Q4V2SS],
            DevKind::Q6 => self.kernels[K_Q6V2SS],
            _ => return Err(GpuError::msg("GEMV v2 chỉ nhận Q4_K/Q6_K")),
        };
        if self.kprof.is_some() {
            self.kshape.set((rows, cols, 1, mat_bytes(&mat)));
        }
        let mut pw = mat.ptr;
        let mut px = x;
        let mut py = y;
        let mut pcols = cols;
        let mut prows = rows;
        let mut psplit = split;
        let mut prank = rank;
        let mut pscale = scale;
        let mut args = [
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
            std::ptr::addr_of_mut!(prows).cast::<c_void>(),
            std::ptr::addr_of_mut!(psplit).cast::<c_void>(),
            std::ptr::addr_of_mut!(prank).cast::<c_void>(),
            std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
        ];
        let rows_per_block = 4 / split;
        self.enqueue(func, rows.div_ceil(rows_per_block), 128, &mut args)
    }

    fn launch_q2(&self, mat: DevMat, x: u64, y: u64, split: u32) -> Result<(), GpuError> {
        if !matches!(split, 1 | 2 | 4) || !mat.cols.is_multiple_of(256) || !x.is_multiple_of(16) {
            return Err(GpuError::msg("GEMV v2: split, cột hoặc căn x không hợp lệ"));
        }
        let (Ok(rows), Ok(cols)) = (u32::try_from(mat.rows), u32::try_from(mat.cols)) else {
            return Err(GpuError::msg("GEMV v2 quá lớn"));
        };
        let func = match mat.kind {
            DevKind::Q4 => self.kernels[K_Q4V2],
            DevKind::Q6 => self.kernels[K_Q6V2],
            _ => return Err(GpuError::msg("GEMV v2 chỉ nhận Q4_K/Q6_K")),
        };
        if self.kprof.is_some() {
            self.kshape
                .set((mat.rows as u32, mat.cols as u32, 1, mat_bytes(&mat)));
        }
        let mut pw = mat.ptr;
        let mut px = x;
        let mut py = y;
        let mut pcols = cols;
        let mut prows = rows;
        let mut psplit = split;
        let mut args = [
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
            std::ptr::addr_of_mut!(prows).cast::<c_void>(),
            std::ptr::addr_of_mut!(psplit).cast::<c_void>(),
        ];
        let rows_per_block = 4 / split;
        self.enqueue(func, rows.div_ceil(rows_per_block), 128, &mut args)
    }

    fn launch_swiglu(&self, gate: u64, up: u64, h: u64, n: usize) -> Result<(), GpuError> {
        let Some(count) = u32::try_from(n).ok() else {
            return Err(GpuError::msg("SwiGLU quá dài"));
        };
        let mut pg = gate;
        let mut pu = up;
        let mut ph = h;
        let mut pn = count;
        let mut args = [
            std::ptr::addr_of_mut!(pg).cast::<c_void>(),
            std::ptr::addr_of_mut!(pu).cast::<c_void>(),
            std::ptr::addr_of_mut!(ph).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SWIGLU], count.div_ceil(VEC), VEC, &mut args)
    }

    fn launch_mix_experts(
        &self,
        down: u64,
        weights: u64,
        y: u64,
        hidden: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let Some(hid) = u32::try_from(hidden).ok() else {
            return Err(GpuError::msg("hidden quá dài"));
        };
        let Some(count) = u32::try_from(n).ok() else {
            return Err(GpuError::msg("quá nhiều expert"));
        };
        let mut pdown = down;
        let mut pa = weights;
        let mut py = y;
        let mut phidden = hid;
        let mut pn = count;
        let mut args = [
            std::ptr::addr_of_mut!(pdown).cast::<c_void>(),
            std::ptr::addr_of_mut!(pa).cast::<c_void>(),
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(phidden).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_MOE], hid.div_ceil(VEC), VEC, &mut args)
    }

    fn launch_rms(
        &self,
        input: u64,
        weight: u64,
        out: u64,
        hidden: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let Some(len) = u32::try_from(hidden).ok() else {
            return Err(GpuError::msg("RMS quá dài"));
        };
        let Some(grid) = u32::try_from(rows).ok() else {
            return Err(GpuError::msg("quá nhiều luồng HC"));
        };
        let mut pin = input;
        let mut pw = weight;
        let mut pout = out;
        let mut plen = len;
        let mut peps = eps;
        let mut args = [
            std::ptr::addr_of_mut!(pin).cast::<c_void>(),
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(pout).cast::<c_void>(),
            std::ptr::addr_of_mut!(plen).cast::<c_void>(),
            std::ptr::addr_of_mut!(peps).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_RMS], grid, VEC, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_comb_rms(
        &self,
        src: u64,
        extra: u64,
        gain: u64,
        weight: u64,
        out: u64,
        hidden: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let (Ok(len), Ok(grid)) = (u32::try_from(hidden), u32::try_from(rows)) else {
            return Err(GpuError::msg("RMS quá dài"));
        };
        let mut psrc = src;
        let mut pextra = extra;
        let mut pgain = gain;
        let mut pin = self.res;
        let mut pw = weight;
        let mut pout = out;
        let mut plen = len;
        let mut peps = eps;
        let mut args = [
            std::ptr::addr_of_mut!(psrc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pextra).cast::<c_void>(),
            std::ptr::addr_of_mut!(pgain).cast::<c_void>(),
            std::ptr::addr_of_mut!(pin).cast::<c_void>(),
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(pout).cast::<c_void>(),
            std::ptr::addr_of_mut!(plen).cast::<c_void>(),
            std::ptr::addr_of_mut!(peps).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_COMB_RMS], grid, VEC, &mut args)
    }

    fn launch_scale_silu(&self, y: u64, n: usize, rank: usize, scale: f32) -> Result<(), GpuError> {
        let Some(count) = u32::try_from(n).ok() else {
            return Err(GpuError::msg("silu quá dài"));
        };
        let Some(rank) = u32::try_from(rank).ok() else {
            return Err(GpuError::msg("rank quá dài"));
        };
        let mut py = y;
        let mut pn = count;
        let mut prank = rank;
        let mut pscale = scale;
        let mut args = [
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
            std::ptr::addr_of_mut!(prank).cast::<c_void>(),
            std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SCALE], count.div_ceil(VEC), VEC, &mut args)
    }

    fn launch_mix_sig(
        &self,
        xn: u64,
        gate: u64,
        out: u64,
        hidden: usize,
        hc: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let Some(len) = u32::try_from(hidden).ok() else {
            return Err(GpuError::msg("hidden quá dài"));
        };
        let Some(streams) = u32::try_from(hc).ok() else {
            return Err(GpuError::msg("quá nhiều luồng HC"));
        };
        let mut pxn = xn;
        let mut pgate = gate;
        let mut pout = out;
        let mut phidden = len;
        let mut phc = streams;
        let mut pscale = scale;
        let mut args = [
            std::ptr::addr_of_mut!(pxn).cast::<c_void>(),
            std::ptr::addr_of_mut!(pgate).cast::<c_void>(),
            std::ptr::addr_of_mut!(pout).cast::<c_void>(),
            std::ptr::addr_of_mut!(phidden).cast::<c_void>(),
            std::ptr::addr_of_mut!(phc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_MIX], len.div_ceil(VEC), VEC, &mut args)
    }

    fn grow_x(&mut self, need: usize) -> Result<(), GpuError> {
        if need <= self.x_cap {
            return Ok(());
        }
        let old = self.x;
        self.x = 0;
        self.x_cap = 0;
        self.free_ptr(old);
        self.x = self.alloc(need)?;
        self.x_cap = need;
        Ok(())
    }

    fn grow_y(&mut self, need: usize) -> Result<(), GpuError> {
        if need <= self.y_cap {
            return Ok(());
        }
        let old = self.y;
        self.y = 0;
        self.y_cap = 0;
        self.free_ptr(old);
        self.y = self.alloc(need)?;
        self.y_cap = need;
        Ok(())
    }

    #[cfg(test)]
    fn grow_w(&mut self, need: usize) -> Result<(), GpuError> {
        if need <= self.w_cap {
            return Ok(());
        }
        let old = self.w;
        self.w = 0;
        self.w_cap = 0;
        self.free_ptr(old);
        self.w = self.alloc(need)?;
        self.w_cap = need;
        Ok(())
    }

    fn grow_scratch(&mut self, need: usize) -> Result<(), GpuError> {
        if need <= self.scratch_cap {
            return Ok(());
        }
        let old = self.scratch;
        self.scratch = 0;
        self.scratch_cap = 0;
        self.free_ptr(old);
        self.scratch = self.alloc(need)?;
        self.scratch_cap = need;
        Ok(())
    }

    fn bind(&self) -> Result<(), GpuError> {
        // SAFETY: ctx là primary context đã retain.
        self.check(unsafe { (self.api.set_current)(self.ctx as *mut c_void) })?;
        // Combine đang treo phải chạy trước mọi lệnh khác dùng scratch/`self.y`/residual.
        self.flush_combine()
    }

    /// Launch `hc_combine` đang treo (nếu có) như bình thường.
    fn flush_combine(&self) -> Result<(), GpuError> {
        let Some((src, extra, gain, hidden, total)) = self.comb_pending.take() else {
            return Ok(());
        };
        let mut pres = self.res;
        let mut psrc = src;
        let mut pextra = extra;
        let mut pgain = gain;
        let mut phidden = hidden;
        let mut ptot = total;
        let mut args = [
            std::ptr::addr_of_mut!(pres).cast::<c_void>(),
            std::ptr::addr_of_mut!(psrc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pextra).cast::<c_void>(),
            std::ptr::addr_of_mut!(pgain).cast::<c_void>(),
            std::ptr::addr_of_mut!(phidden).cast::<c_void>(),
            std::ptr::addr_of_mut!(ptot).cast::<c_void>(),
        ];
        self.enqueue(
            self.kernels[K_COMBINE],
            total.div_ceil(BLOCK),
            BLOCK,
            &mut args,
        )
    }

    fn check(&self, code: i32) -> Result<(), GpuError> {
        if code == 0 {
            Ok(())
        } else {
            Err(GpuError {
                code,
                msg: self.describe(code),
            })
        }
    }

    fn describe(&self, code: i32) -> String {
        let mut ptr: *const i8 = std::ptr::null();
        // SAFETY: err_name ghi con trỏ chuỗi tĩnh của driver khi thành công.
        let rc = unsafe { (self.api.err_name)(code, &mut ptr) };
        if rc == 0 && !ptr.is_null() {
            let text = unsafe { CStr::from_ptr(ptr) };
            if let Ok(name) = text.to_str() {
                return format!("{name} ({code})");
            }
        }
        format!("CUDA {code}")
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        let _ = self.bind();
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
        for event in [self.copy_done, self.compute_done, self.rb_event] {
            if event != 0 {
                // SAFETY: event do ensure_copy_stream tạo.
                unsafe { (self.api.event_destroy)(event as *mut c_void) };
            }
        }
        if self.stream != 0 {
            // Copy bất đồng bộ phải xong trước khi giải phóng bộ nhớ device.
            unsafe { (self.api.stream_sync)(self.stream as *mut c_void) };
        }
        self.free_ptr(self.x);
        self.free_ptr(self.y);
        self.free_ptr(self.res);
        self.free_ptr(self.hcb);
        self.free_ptr(self.comb);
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

impl Api {
    fn load() -> Result<Self, GpuError> {
        let lib = load_nvcuda()?;
        Ok(Self {
            init: sym(lib, "cuInit")?,
            device_count: sym(lib, "cuDeviceGetCount")?,
            device_get: sym(lib, "cuDeviceGet")?,
            device_name: sym(lib, "cuDeviceGetName")?,
            retain: sym(lib, "cuDevicePrimaryCtxRetain")?,
            release: sym(lib, "cuDevicePrimaryCtxRelease")?,
            set_current: sym(lib, "cuCtxSetCurrent")?,
            mem_info: sym(lib, "cuMemGetInfo_v2")?,
            alloc: sym(lib, "cuMemAlloc_v2")?,
            free: sym(lib, "cuMemFree_v2")?,
            htod_async: sym(lib, "cuMemcpyHtoDAsync_v2")?,
            dtoh: sym(lib, "cuMemcpyDtoH_v2")?,
            host_alloc: sym(lib, "cuMemAllocHost_v2")?,
            host_free: sym(lib, "cuMemFreeHost")?,
            load: sym(lib, "cuModuleLoadData")?,
            get_fn: sym(lib, "cuModuleGetFunction")?,
            unload: sym(lib, "cuModuleUnload")?,
            launch: sym(lib, "cuLaunchKernel")?,
            err_name: sym(lib, "cuGetErrorName")?,
            stream_create: sym(lib, "cuStreamCreate")?,
            stream_destroy: sym(lib, "cuStreamDestroy_v2")?,
            stream_sync: sym(lib, "cuStreamSynchronize")?,
            memset_async: sym(lib, "cuMemsetD8Async")?,
            set_flags: sym(lib, "cuDevicePrimaryCtxSetFlags")?,
            event_create: sym(lib, "cuEventCreate")?,
            event_destroy: sym(lib, "cuEventDestroy_v2")?,
            event_record: sym(lib, "cuEventRecord")?,
            event_query: sym(lib, "cuEventQuery")?,
            event_elapsed: sym(lib, "cuEventElapsedTime")?,
            event_sync: sym(lib, "cuEventSynchronize")?,
            dtoh_async: sym(lib, "cuMemcpyDtoHAsync_v2")?,
            stream_wait_event: sym(lib, "cuStreamWaitEvent")?,
        })
    }

    unsafe fn open_device(self) -> Result<Device, GpuError> {
        // SAFETY: caller vừa load DLL; cuInit một lần cho tiến trình.
        let code = unsafe { (self.init)(0) };
        if code != 0 {
            return Err(GpuError {
                code,
                msg: format!("cuInit {code}"),
            });
        }
        let mut count = 0i32;
        let code = unsafe { (self.device_count)(&mut count) };
        if code != 0 || count <= 0 {
            return Err(GpuError {
                code,
                msg: "không có GPU CUDA".into(),
            });
        }
        let mut device = 0i32;
        let code = unsafe { (self.device_get)(&mut device, 0) };
        if code != 0 {
            return Err(GpuError {
                code,
                msg: format!("cuDeviceGet {code}"),
            });
        }
        // Spin giúp lần sync ngắn hơn. Bỏ qua nếu context đã được tạo trước đó.
        let _ = unsafe { (self.set_flags)(device, 1) };
        let mut ctx: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (self.retain)(&mut ctx, device) };
        if code != 0 || ctx.is_null() {
            return Err(GpuError {
                code,
                msg: format!("không giữ được primary context ({code})"),
            });
        }
        let code = unsafe { (self.set_current)(ctx) };
        if code != 0 {
            unsafe { (self.release)(device) };
            return Err(GpuError {
                code,
                msg: format!("cuCtxSetCurrent {code}"),
            });
        }
        let mut stream: *mut c_void = std::ptr::null_mut();
        let code = unsafe { (self.stream_create)(&mut stream, 1) };
        if code != 0 || stream.is_null() {
            unsafe { (self.release)(device) };
            return Err(GpuError {
                code,
                msg: format!("không tạo được stream ({code})"),
            });
        }
        let module = match load_module(&self) {
            Ok(module) => module,
            Err(err) => {
                unsafe { (self.stream_destroy)(stream) };
                unsafe { (self.release)(device) };
                return Err(err);
            }
        };
        let mut kernels = [0usize; 27];
        for (slot, name) in KERNEL_NAMES.iter().enumerate() {
            match kernel(&self, module, name) {
                Ok(func) => kernels[slot] = func as usize,
                Err(err) => {
                    unsafe { (self.unload)(module) };
                    unsafe { (self.stream_destroy)(stream) };
                    unsafe { (self.release)(device) };
                    return Err(err);
                }
            }
        }
        Ok(Device {
            api: self,
            ctx: ctx as usize,
            device,
            module: module as usize,
            kernels,
            stream: stream as usize,
            x: 0,
            x_cap: 0,
            y: 0,
            y_cap: 0,
            #[cfg(test)]
            w: 0,
            #[cfg(test)]
            w_cap: 0,
            scratch: 0,
            scratch_cap: 0,
            stage: 0,
            stage_cap: 0,
            copy_buf: [0; COPY_SLOTS],
            copy_cap: [0; COPY_SLOTS],
            copy_at: Cell::new(0),
            copy_inflight: Cell::new(0),
            cstream: 0,
            copy_done: 0,
            compute_done: 0,
            copies_pending: Cell::new(false),
            rb_host: 0,
            rb_cap: 0,
            rb_event: 0,
            res: 0,
            res_cap: 0,
            hcb: 0,
            hcb_cap: 0,
            hc_shape: (0, 0, 0, 0),
            kprof: kernel_profile_on().then(|| std::cell::RefCell::new(KernelProfile::default())),
            kshape: Cell::new((0, 0, 0, 0)),
            comb: 0,
            comb_cap: 0,
            comb_pending: Cell::new(None),
            attn_kv: Vec::new(),
        })
    }
}

fn kernel(api: &Api, module: *mut c_void, name: &CStr) -> Result<*mut c_void, GpuError> {
    let mut func: *mut c_void = std::ptr::null_mut();
    let code = unsafe { (api.get_fn)(&mut func, module, name.as_ptr()) };
    if code != 0 || func.is_null() {
        return Err(GpuError {
            code,
            msg: format!("không thấy kernel {} ({code})", name.to_string_lossy()),
        });
    }
    Ok(func)
}

fn load_module(api: &Api) -> Result<*mut c_void, GpuError> {
    let mut image = include_str!("gemv.ptx").as_bytes().to_vec();
    image.push(0);
    let mut module: *mut c_void = std::ptr::null_mut();
    // SAFETY: image là PTX kết thúc bằng NUL; context đã current.
    let code = unsafe { (api.load)(&mut module, image.as_ptr()) };
    if code != 0 || module.is_null() {
        let detail = ptx_log(&image).unwrap_or_default();
        return Err(GpuError {
            code,
            msg: format!("PTX không nạp được ({code}) {detail}"),
        });
    }
    Ok(module)
}

fn ptx_log(image: &[u8]) -> Option<String> {
    let name: Vec<u16> = "nvcuda.dll"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let lib = unsafe { LoadLibraryW(name.as_ptr()) };
    if lib.is_null() {
        return None;
    }
    let sym = b"cuModuleLoadDataEx\0";
    let func = unsafe { GetProcAddress(lib, sym.as_ptr().cast()) };
    if func.is_null() {
        return None;
    }
    type LoadEx = unsafe extern "system" fn(
        *mut *mut c_void,
        *const u8,
        u32,
        *mut u32,
        *mut *mut c_void,
    ) -> i32;
    let load_ex: LoadEx = unsafe { std::mem::transmute(func) };
    let mut log = vec![0u8; 8192];
    let mut log_size = log.len() as u32;
    let mut options = [5u32, 6u32];
    let mut module = std::ptr::null_mut();
    let mut vals = [
        log.as_mut_ptr() as *mut c_void,
        (&mut log_size) as *mut u32 as *mut c_void,
    ];
    let code = unsafe {
        load_ex(
            &mut module,
            image.as_ptr(),
            2,
            options.as_mut_ptr(),
            vals.as_mut_ptr(),
        )
    };
    let n = log.iter().position(|b| *b == 0).unwrap_or(log.len());
    let text = String::from_utf8_lossy(&log[..n]).trim().to_string();
    if text.is_empty() {
        Some(format!("log rỗng ({code})"))
    } else {
        Some(text)
    }
}

fn load_nvcuda() -> Result<*mut c_void, GpuError> {
    let name: Vec<u16> = "nvcuda.dll"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: tên DLL kết thúc bằng NUL.
    let lib = unsafe { LoadLibraryW(name.as_ptr()) };
    if lib.is_null() {
        Err(GpuError::msg("không thấy nvcuda.dll"))
    } else {
        Ok(lib)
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

fn sym<T>(lib: *mut c_void, name: &str) -> Result<T, GpuError> {
    let mut cstr = Vec::with_capacity(name.len() + 1);
    cstr.extend(name.bytes());
    cstr.push(0);
    // SAFETY: lib là nvcuda.dll; tên hàm kết thúc bằng NUL.
    let ptr = unsafe { GetProcAddress(lib, cstr.as_ptr().cast()) };
    if ptr.is_null() {
        return Err(GpuError::msg(format!("nvcuda.dll thiếu {name}")));
    }
    // SAFETY: GetProcAddress trả con trỏ hàm cùng kích thước với *mut c_void.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Đo kernel và độ trễ: `cargo test --release -p llmk-qwen4 gpu_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "đo trên GPU thật"]
    fn gpu_timing() {
        let mut dev = Device::open().unwrap();
        let mut seed = 0x1234_5678u32;
        let mut rand_bytes = |n: usize, bb: usize, d_at: usize| {
            let mut v = vec![0u8; n];
            for b in &mut v {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *b = seed as u8;
            }
            for blk in v.chunks_mut(bb) {
                blk[d_at..d_at + 2].copy_from_slice(&0x2c00u16.to_le_bytes());
                if bb == 144 {
                    // dmin của Q4_K cũng phải là f16 hữu hạn.
                    blk[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
                }
            }
            v
        };
        let cases = [
            ("hc_down q4", DevKind::Q4, 260usize, 8192usize),
            ("hc_up q4", DevKind::Q4, 8192, 256),
            ("qkv q6", DevKind::Q6, 12288, 2048),
            ("ssm_out q4", DevKind::Q4, 2048, 4096),
            ("shexp gate q4", DevKind::Q4, 512, 2048),
            ("lm_head q6", DevKind::Q6, 248320, 2048),
        ];
        dev.grow_x(64 * 1024).unwrap();
        dev.grow_y(248320 * 4).unwrap();
        for (name, kind, rows, cols) in cases {
            let (bb, d_at) = if matches!(kind, DevKind::Q4) {
                (144, 0)
            } else {
                (210, 208)
            };
            let bytes = rand_bytes(rows * cols / 256 * bb, bb, d_at);
            let ptr = dev.alloc(bytes.len()).unwrap();
            dev.upload(ptr, &bytes).unwrap();
            let x = vec![0.5f32; cols];
            dev.htod_bytes(dev.x, f32_bytes(&x)).unwrap();
            let mat = DevMat {
                ptr,
                rows,
                cols,
                kind,
            };
            for _ in 0..5 {
                dev.launch_kind(mat, dev.x, dev.y).unwrap();
            }
            dev.stream_sync().unwrap();
            let n = 200;
            let t = std::time::Instant::now();
            for _ in 0..n {
                dev.launch_kind(mat, dev.x, dev.y).unwrap();
            }
            dev.stream_sync().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            eprintln!(
                "{name:<14} {rows:>6}x{cols:<5} {us:>8.1} us  {:>6.1} GB/s",
                bytes.len() as f64 / us / 1e3
            );
            dev.free_ptr(ptr);
        }
        for (name, kind, rows, cols) in cases {
            let (bb, d_at) = if matches!(kind, DevKind::Q4) {
                (144, 0)
            } else {
                (210, 208)
            };
            let bytes = rand_bytes(rows * cols / 256 * bb, bb, d_at);
            let ptr = dev.alloc(bytes.len()).unwrap();
            dev.upload(ptr, &bytes).unwrap();
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
                .collect();
            dev.htod_bytes(dev.x, f32_bytes(&x)).unwrap();
            let mat = DevMat {
                ptr,
                rows,
                cols,
                kind,
            };
            let mut want = vec![0f32; rows];
            // x lệch 4 byte để đi đường v1.
            dev.htod_bytes(dev.x + 4, f32_bytes(&x)).unwrap();
            dev.launch_kind(mat, dev.x + 4, dev.y).unwrap();
            dev.stream_sync().unwrap();
            dev.dtoh_bytes(f32_bytes_mut(&mut want), dev.y).unwrap();
            dev.htod_bytes(dev.x, f32_bytes(&x)).unwrap();
            for split in [1u32, 2, 4] {
                let mut got = vec![0f32; rows];
                dev.memset_zero(dev.y, rows * 4).unwrap();
                dev.launch_q2(mat, dev.x, dev.y, split).unwrap();
                dev.stream_sync().unwrap();
                dev.dtoh_bytes(f32_bytes_mut(&mut got), dev.y).unwrap();
                let num: f64 = got
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| ((a - b) as f64).powi(2))
                    .sum();
                let den: f64 = want.iter().map(|b| (*b as f64).powi(2)).sum();
                let rel = (num / den.max(1e-30)).sqrt();
                let n = 200;
                let t = std::time::Instant::now();
                for _ in 0..n {
                    dev.launch_q2(mat, dev.x, dev.y, split).unwrap();
                }
                dev.stream_sync().unwrap();
                let us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
                eprintln!(
                    "v2 {name:<14} split={split} {us:>8.1} us {:>6.1} GB/s  lệch v1 {rel:.2e}",
                    bytes.len() as f64 / us / 1e3
                );
                assert!(rel < 1e-5, "{name} split {split}: lệch {rel}");
            }
            dev.free_ptr(ptr);
        }
        let n = 2000;
        let t = std::time::Instant::now();
        for _ in 0..n {
            dev.stream_sync().unwrap();
        }
        eprintln!(
            "sync rỗng            {:>8.1} us",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
        let mut back = vec![0f32; 2048];
        let up = vec![1f32; 2048];
        let t = std::time::Instant::now();
        for _ in 0..n {
            dev.htod_bytes(dev.x, f32_bytes(&up)).unwrap();
            dev.launch_silu(dev.x, 2048).unwrap();
            dev.stream_sync().unwrap();
            dev.dtoh_bytes(f32_bytes_mut(&mut back), dev.x).unwrap();
        }
        eprintln!(
            "lên 8KB+kernel+về 8KB {:>8.1} us",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
        let t = std::time::Instant::now();
        for _ in 0..n {
            dev.launch_silu(dev.x, 2048).unwrap();
        }
        dev.stream_sync().unwrap();
        eprintln!(
            "launch kernel nhỏ     {:>8.1} us",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
    }

    #[test]
    fn gemv_matches_exact_f32_sums_when_a_device_is_present() {
        let mut dev = match Device::open() {
            Ok(dev) => dev,
            Err(err) => {
                let msg = err.to_string();
                if msg.contains("nvcuda") || msg.contains("không có GPU") || msg.contains("cuInit")
                {
                    return;
                }
                panic!("{msg}");
            }
        };
        let mut y = [0f32; 2];
        let w16 = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0].map(llmk_cpu::f32_to_f16);
        let bytes = unsafe { std::slice::from_raw_parts(w16.as_ptr().cast::<u8>(), w16.len() * 2) };
        let x = [1.0f32, 2.0, 3.0, 4.0];
        run(&mut dev, bytes, 2, 4, 2, &x, &mut y).unwrap();
        assert_eq!(y, [1.0, 8.0], "f16 hàng riêng");

        let ones = vec![llmk_cpu::f32_to_f16(1.0); 130];
        let raw = unsafe { std::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), ones.len() * 2) };
        let mut y1 = [0f32; 1];
        let x1 = vec![1.0f32; 130];
        run(&mut dev, raw, 1, 130, 2, &x1, &mut y1).unwrap();
        assert_eq!(y1[0], 130.0, "f16 đuôi không chia hết 128");

        let wide = vec![llmk_cpu::f32_to_f16(1.0); 2048];
        let raw = unsafe { std::slice::from_raw_parts(wide.as_ptr().cast::<u8>(), wide.len() * 2) };
        let xw = vec![1.0f32; 2048];
        run(&mut dev, raw, 1, 2048, 2, &xw, &mut y1).unwrap();
        assert_eq!(y1[0], 2048.0, "f16 2048 cột");

        let w32 = [3.0f32, 0.0, 0.0, 4.0];
        let raw = unsafe { std::slice::from_raw_parts(w32.as_ptr().cast::<u8>(), 16) };
        let mut y2 = [0f32; 2];
        run(&mut dev, raw, 2, 2, 4, &[1.0, 1.0], &mut y2).unwrap();
        assert_eq!(y2, [3.0, 4.0], "f32");
    }

    #[test]
    fn dequant_q4_and_q6_match_cpu_f16_bits() {
        let mut dev = match Device::open() {
            Ok(dev) => dev,
            Err(err) => {
                let msg = err.to_string();
                if msg.contains("nvcuda") || msg.contains("không có GPU") || msg.contains("cuInit")
                {
                    return;
                }
                panic!("{msg}");
            }
        };
        check_kind(&mut dev, 0, 144, |block, out| {
            llmk_cpu::dequant_block_q4_k(block, out).unwrap();
        });
        check_kind(&mut dev, 1, 210, |block, out| {
            llmk_cpu::dequant_block_q6_k(block, out).unwrap();
        });
    }

    fn check_kind(dev: &mut Device, kind: u32, block_bytes: usize, cpu: fn(&[u8], &mut [f32])) {
        let mut raw = Vec::new();
        for seed in [3u8, 9] {
            let mut block: Vec<u8> = (0..block_bytes)
                .map(|i| seed.wrapping_mul(17).wrapping_add(i as u8))
                .collect();
            block[0] = 0x00;
            block[1] = 0x3c;
            if kind == 0 {
                block[2] = 0x00;
                block[3] = 0x38;
            } else {
                let d = block_bytes - 2;
                block[d] = 0x00;
                block[d + 1] = 0x3c;
            }
            raw.extend_from_slice(&block);
        }
        let mut expect = Vec::new();
        for block in raw.chunks(block_bytes) {
            let mut row = [0f32; 256];
            cpu(block, &mut row);
            expect.extend(row.map(llmk_cpu::f32_to_f16));
        }
        let src = dev.alloc(raw.len()).unwrap();
        dev.upload(src, &raw).unwrap();
        let dst = dev.quant_f16(src, 2, 256, kind).unwrap();
        let mut got = vec![0u8; expect.len() * 2];
        dev.read_device(dst, &mut got).unwrap();
        let got_u16 = got.as_chunks::<2>().0;
        for (i, (want, bytes)) in expect.iter().zip(got_u16).enumerate() {
            let have = u16::from_le_bytes(*bytes);
            assert_eq!(have, *want, "kind {kind} phần tử {i}");
        }
        dev.free_ptr(src);
    }

    fn run(
        dev: &mut Device,
        weight: &[u8],
        rows: usize,
        cols: usize,
        esz: u32,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), GpuError> {
        let ptr = dev.alloc(weight.len())?;
        let result = (|| {
            dev.upload(ptr, weight)?;
            let kind = if esz == 2 { DevKind::F16 } else { DevKind::F32 };
            dev.gemv_kind(
                DevMat {
                    ptr,
                    rows,
                    cols,
                    kind,
                },
                x,
                y,
            )
        })();
        dev.free_ptr(ptr);
        result
    }

    fn open_or_skip() -> Option<Device> {
        match Device::open() {
            Ok(dev) => Some(dev),
            Err(err) => {
                let msg = err.to_string();
                if msg.contains("nvcuda") || msg.contains("không có GPU") || msg.contains("cuInit")
                {
                    None
                } else {
                    panic!("{msg}");
                }
            }
        }
    }

    #[test]
    fn qgemv_matches_dequant_dot() {
        let Some(mut dev) = open_or_skip() else {
            return;
        };
        check_quant(&mut dev, 0, 144, |block, out| {
            llmk_cpu::dequant_block_q4_k(block, out).unwrap();
        });
        check_quant(&mut dev, 1, 210, |block, out| {
            llmk_cpu::dequant_block_q6_k(block, out).unwrap();
        });
    }

    fn check_quant(dev: &mut Device, kind: u32, block_bytes: usize, cpu: fn(&[u8], &mut [f32])) {
        let rows = 2usize;
        let blocks = 2usize;
        let cols = blocks * 256;
        let mut raw = Vec::new();
        for row in 0..rows {
            for block_i in 0..blocks {
                let mut block: Vec<u8> = (0..block_bytes)
                    .map(|i| {
                        (row as u8)
                            .wrapping_mul(13)
                            .wrapping_add(block_i as u8)
                            .wrapping_mul(17)
                            .wrapping_add(i as u8)
                    })
                    .collect();
                if kind == 0 {
                    block[0] = 0x00;
                    block[1] = 0x3c;
                    block[2] = 0x00;
                    block[3] = 0x38;
                } else {
                    let d = block_bytes - 2;
                    block[d] = 0x00;
                    block[d + 1] = 0x3c;
                }
                raw.extend_from_slice(&block);
            }
        }
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 3) % 17) as f32 / 8.0 - 1.0)
            .collect();
        let row_bytes = blocks * block_bytes;
        let mut expect = vec![0f32; rows];
        for row in 0..rows {
            let mut acc = 0f32;
            for block_i in 0..blocks {
                let block = &raw[row * row_bytes + block_i * block_bytes
                    ..row * row_bytes + (block_i + 1) * block_bytes];
                let mut w = [0f32; 256];
                cpu(block, &mut w);
                for (i, weight) in w.iter().enumerate() {
                    acc += weight * x[block_i * 256 + i];
                }
            }
            expect[row] = acc;
        }
        let ptr = dev.alloc(raw.len()).unwrap();
        dev.upload(ptr, &raw).unwrap();
        let mut got = vec![0f32; rows];
        let dev_kind = if kind == 0 { DevKind::Q4 } else { DevKind::Q6 };
        dev.gemv_kind(
            DevMat {
                ptr,
                rows,
                cols,
                kind: dev_kind,
            },
            &x,
            &mut got,
        )
        .unwrap();
        dev.free_ptr(ptr);
        for (row, (want, have)) in expect.iter().zip(&got).enumerate() {
            let denom = want.abs().max(1.0);
            assert!(
                (want - have).abs() / denom < 1e-3,
                "kind {kind} hàng {row}: {have} khác {want}"
            );
        }
    }

    #[test]
    fn fused_moe_matches_silu_on_identity() {
        let Some(mut dev) = open_or_skip() else {
            return;
        };
        let hidden = 2usize;
        let ident = [1f32, 0.0, 0.0, 1.0];
        let raw = f32_bytes(&ident);
        let ptr = dev.alloc(raw.len()).unwrap();
        dev.upload(ptr, raw).unwrap();
        let mat = DevMat {
            ptr,
            rows: hidden,
            cols: hidden,
            kind: DevKind::F32,
        };
        let x = [0.5f32, -0.25];
        let mut y = [0f32; 2];
        dev.moe(
            &MoeLaunch {
                gates: &[mat],
                ups: &[mat],
                downs: &[mat],
                weights: &[1.0],
                shared: None,
                shared_gain: 0.0,
                x: &x,
                x_dev: 0,
                hidden,
                intermediate: hidden,
            },
            &mut y,
        )
        .unwrap();
        dev.free_ptr(ptr);
        for i in 0..2 {
            let want = x[i] * crate::exp::sigmoid(x[i]) * x[i];
            assert!((y[i] - want).abs() < 1e-3, "moe {i}: {} khác {want}", y[i]);
        }
    }

    /// MoE dùng kernel batched cho gate/up (Q4_K) và down (Q6_K); so với từng GEMV riêng.
    #[test]
    fn batched_moe_matches_single_gemvs() {
        let Some(mut dev) = open_or_skip() else {
            return;
        };
        let (hidden, inter, routed) = (512usize, 256usize, 3usize);
        let mut seed = 0x9e37_79b9u32;
        let mut quant = |rows: usize, cols: usize, kind: DevKind| -> Vec<u8> {
            let (bb, d_at) = if matches!(kind, DevKind::Q4) {
                (144, 0)
            } else {
                (210, 208)
            };
            let mut v = vec![0u8; rows * cols / 256 * bb];
            for b in &mut v {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *b = seed as u8;
            }
            for blk in v.chunks_mut(bb) {
                blk[d_at..d_at + 2].copy_from_slice(&0x2400u16.to_le_bytes());
                if bb == 144 {
                    blk[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
                }
            }
            v
        };
        let mut ptrs = Vec::new();
        let mut upload = |dev: &mut Device, bytes: Vec<u8>, rows, cols, kind| {
            let ptr = dev.alloc(bytes.len()).unwrap();
            dev.upload(ptr, &bytes).unwrap();
            ptrs.push(ptr);
            DevMat {
                ptr,
                rows,
                cols,
                kind,
            }
        };
        let mut gates = Vec::new();
        let mut ups = Vec::new();
        let mut downs = Vec::new();
        for _ in 0..=routed {
            gates.push(upload(
                &mut dev,
                quant(inter, hidden, DevKind::Q4),
                inter,
                hidden,
                DevKind::Q4,
            ));
            ups.push(upload(
                &mut dev,
                quant(inter, hidden, DevKind::Q4),
                inter,
                hidden,
                DevKind::Q4,
            ));
            downs.push(upload(
                &mut dev,
                quant(hidden, inter, DevKind::Q6),
                hidden,
                inter,
                DevKind::Q6,
            ));
        }
        let x: Vec<f32> = (0..hidden)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let weights = [0.5f32, 0.3, 0.2];
        let gain = 0.7f32;
        let mut have = vec![0f32; hidden];
        dev.moe(
            &MoeLaunch {
                gates: &gates[..routed],
                ups: &ups[..routed],
                downs: &downs[..routed],
                weights: &weights,
                shared: Some((gates[routed], ups[routed], downs[routed])),
                shared_gain: gain,
                x: &x,
                x_dev: 0,
                hidden,
                intermediate: inter,
            },
            &mut have,
        )
        .unwrap();
        // Tham chiếu: từng GEMV một, SwiGLU và cộng trên host.
        dev.grow_x(hidden * 4).unwrap();
        dev.grow_y(hidden * 4).unwrap();
        let gemv = |dev: &mut Device, mat: DevMat, input: &[f32], rows: usize| -> Vec<f32> {
            dev.htod_bytes(dev.x, f32_bytes(input)).unwrap();
            dev.launch_kind(mat, dev.x, dev.y).unwrap();
            dev.stream_sync().unwrap();
            let mut out = vec![0f32; rows];
            dev.dtoh_bytes(f32_bytes_mut(&mut out), dev.y).unwrap();
            out
        };
        let mut want = vec![0f32; hidden];
        for e in 0..=routed {
            let g = gemv(&mut dev, gates[e], &x, inter);
            let u = gemv(&mut dev, ups[e], &x, inter);
            let h: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(g, u)| g * crate::exp::sigmoid(*g) * u)
                .collect();
            let y = gemv(&mut dev, downs[e], &h, hidden);
            let w = if e < routed { weights[e] } else { gain };
            for (acc, v) in want.iter_mut().zip(&y) {
                *acc += w * v;
            }
        }
        for ptr in ptrs {
            dev.free_ptr(ptr);
        }
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        for (i, (w, h)) in want.iter().zip(&have).enumerate() {
            assert!((w - h).abs() / scale < 1e-4, "moe {i}: {h} khác {w}");
        }
    }

    #[test]
    fn gdn_matches_the_cpu_delta_rule() {
        let Some(mut dev) = open_or_skip() else {
            return;
        };
        let d = 128usize;
        let n_qk = 2usize;
        let n_v = 2usize;
        let wave = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|i| ((i % 9) as f32 - 4.0) * scale).collect()
        };
        let q = wave(n_qk * d, 0.02);
        let k = wave(n_qk * d, 0.03);
        let v = wave(n_v * d, 0.04);
        let z = wave(n_v * d, 0.1);
        let g = vec![-0.2f32, -0.05];
        let beta = vec![0.4f32, 0.7];
        let norm = vec![1f32; d];
        let bytes = n_v * d * d * 4;
        let state = dev.alloc_zero(bytes).unwrap();
        let mut cpu_s = vec![0f32; n_v * d * d];
        let mut gpu_o = vec![0f32; n_v * d];
        for _ in 0..2 {
            dev.gdn_heads(&mut GdnLaunch {
                state,
                q: &q,
                k: &k,
                v: &v,
                z: &z,
                g: &g,
                beta: &beta,
                norm: &norm,
                n_qk,
                d,
                eps: 1e-6,
                out: &mut gpu_o,
            })
            .unwrap();
            let mut cpu_o = vec![0f32; n_v * d];
            for h in 0..n_v {
                let qk = h % n_qk;
                crate::exp::gdn(
                    &q[qk * d..(qk + 1) * d],
                    &k[qk * d..(qk + 1) * d],
                    &v[h * d..(h + 1) * d],
                    g[h],
                    beta[h],
                    &mut cpu_s[h * d * d..(h + 1) * d * d],
                    &mut cpu_o[h * d..(h + 1) * d],
                );
                let mut normed = vec![0f32; d];
                crate::norm::rms_norm(&cpu_o[h * d..(h + 1) * d], &norm, 1e-6, &mut normed)
                    .unwrap();
                for i in 0..d {
                    cpu_o[h * d + i] = normed[i] * crate::exp::sigmoid(z[h * d + i]);
                }
            }
            for (i, (want, have)) in cpu_o.iter().zip(&gpu_o).enumerate() {
                let denom = want.abs().max(1e-3);
                assert!(
                    (want - have).abs() / denom < 2e-2,
                    "gdn [{i}]: {have} khác {want}"
                );
            }
        }
        dev.free_ptr(state);
    }

    #[test]
    fn hc_mix_matches_rms_silu_on_one_stream() {
        let Some(mut dev) = open_or_skip() else {
            return;
        };
        let hidden = 4usize;
        let mut ident = vec![0f32; hidden * hidden];
        for i in 0..hidden {
            ident[i * hidden + i] = 1.0;
        }
        let raw = f32_bytes(&ident);
        let ptr = dev.alloc(raw.len()).unwrap();
        dev.upload(ptr, raw).unwrap();
        let mat = DevMat {
            ptr,
            rows: hidden,
            cols: hidden,
            kind: DevKind::F32,
        };
        let residual = [1.0f32, 0.0, 0.0, 0.0];
        let norm = [1.0f32; 4];
        let mut mixed = [0f32; 4];
        dev.hc(&mut HcLaunch {
            residual: &residual,
            norm: &norm,
            norm_dev: 0,
            down: mat,
            up: mat,
            hc: 1,
            hidden,
            rank: hidden,
            with_inject: false,
            eps: 1e-6,
            mixed: &mut mixed,
            inject: &mut [],
        })
        .unwrap();
        dev.free_ptr(ptr);
        let mut xn = [0f32; 4];
        crate::norm::rms_norm(&residual, &norm, 1e-6, &mut xn).unwrap();
        let mut gate = xn;
        for value in &mut gate {
            *value *= crate::exp::sigmoid(*value);
        }
        for i in 0..4 {
            let want = xn[i] * crate::exp::sigmoid(gate[i]);
            assert!(
                (mixed[i] - want).abs() < 1e-2,
                "hc {i}: {} khác {want}",
                mixed[i]
            );
        }
    }

    #[test]
    fn hc_inject_stays_linear_while_rank_is_silu() {
        let Some(mut dev) = open_or_skip() else {
            return;
        };
        let hidden = 2usize;
        let rank = 2usize;
        let hc = 1usize;
        let down_rows = rank + hc;
        let mut down_w = vec![0f32; down_rows * hidden];
        down_w[0] = 1.0;
        down_w[3] = 1.0;
        down_w[4] = 1.0;
        let mut up_w = vec![0f32; hidden * rank];
        up_w[0] = 1.0;
        up_w[3] = 1.0;
        let down_raw = f32_bytes(&down_w);
        let up_raw = f32_bytes(&up_w);
        let down_ptr = dev.alloc(down_raw.len()).unwrap();
        let up_ptr = dev.alloc(up_raw.len()).unwrap();
        dev.upload(down_ptr, down_raw).unwrap();
        dev.upload(up_ptr, up_raw).unwrap();
        let residual = [3.0f32, 4.0];
        let norm = [1.0f32, 1.0];
        let mut mixed = [0f32; 2];
        let mut inject = [0f32; 1];
        dev.hc(&mut HcLaunch {
            residual: &residual,
            norm: &norm,
            norm_dev: 0,
            down: DevMat {
                ptr: down_ptr,
                rows: down_rows,
                cols: hidden,
                kind: DevKind::F32,
            },
            up: DevMat {
                ptr: up_ptr,
                rows: hidden,
                cols: rank,
                kind: DevKind::F32,
            },
            hc,
            hidden,
            rank,
            with_inject: true,
            eps: 1e-6,
            mixed: &mut mixed,
            inject: &mut inject,
        })
        .unwrap();
        dev.free_ptr(down_ptr);
        dev.free_ptr(up_ptr);
        let mut xn = [0f32; 2];
        crate::norm::rms_norm(&residual, &norm, 1e-6, &mut xn).unwrap();
        let y0 = xn[0] * crate::exp::sigmoid(xn[0]);
        let y1 = xn[1] * crate::exp::sigmoid(xn[1]);
        let want0 = xn[0] * crate::exp::sigmoid(y0);
        let want1 = xn[1] * crate::exp::sigmoid(y1);
        assert!((inject[0] - xn[0]).abs() < 1e-3, "inject {}", inject[0]);
        assert!((mixed[0] - want0).abs() < 1e-2, "mix0 {}", mixed[0]);
        assert!((mixed[1] - want1).abs() < 1e-2, "mix1 {}", mixed[1]);
    }
}
