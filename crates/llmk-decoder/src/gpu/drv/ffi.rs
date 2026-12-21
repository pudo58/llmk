//! FFI CUDA Driver API: bảng hàm `Api` lấy từ `nvcuda.dll`, mở device, nạp module PTX.

use super::*;

pub(super) struct Api {
    pub(super) graph: Option<graph::GraphApi>,
    pub(super) init: unsafe extern "system" fn(u32) -> i32,
    pub(super) device_count: unsafe extern "system" fn(*mut i32) -> i32,
    pub(super) device_get: unsafe extern "system" fn(*mut i32, i32) -> i32,
    pub(super) device_name: unsafe extern "system" fn(*mut u8, i32, i32) -> i32,
    pub(super) retain: unsafe extern "system" fn(*mut *mut c_void, i32) -> i32,
    pub(super) release: unsafe extern "system" fn(i32) -> i32,
    pub(super) set_current: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) mem_info: unsafe extern "system" fn(*mut usize, *mut usize) -> i32,
    pub(super) alloc: unsafe extern "system" fn(*mut u64, usize) -> i32,
    pub(super) free: unsafe extern "system" fn(u64) -> i32,
    pub(super) htod_async: unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> i32,
    pub(super) dtoh: unsafe extern "system" fn(*mut c_void, u64, usize) -> i32,
    pub(super) dtod_async: unsafe extern "system" fn(u64, u64, usize, *mut c_void) -> i32,
    pub(super) host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize) -> i32,
    pub(super) host_free: unsafe extern "system" fn(*mut c_void) -> i32,
    /// `cuMemHostRegister_v2(p, bytes, flags)`: ghim vùng RAM có sẵn để DMA đọc thẳng.
    pub(super) host_register: unsafe extern "system" fn(*mut c_void, usize, u32) -> i32,
    pub(super) host_unregister: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) load: unsafe extern "system" fn(*mut *mut c_void, *const u8) -> i32,
    pub(super) get_fn: unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const i8) -> i32,
    pub(super) unload: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) launch: unsafe extern "system" fn(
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
    pub(super) err_name: unsafe extern "system" fn(i32, *mut *const i8) -> i32,
    pub(super) stream_create: unsafe extern "system" fn(*mut *mut c_void, u32) -> i32,
    pub(super) stream_destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) stream_sync: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) memset_async: unsafe extern "system" fn(u64, u8, usize, *mut c_void) -> i32,
    pub(super) set_flags: unsafe extern "system" fn(i32, u32) -> i32,
    pub(super) event_create: unsafe extern "system" fn(*mut *mut c_void, u32) -> i32,
    pub(super) event_destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) event_record: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    pub(super) event_elapsed: unsafe extern "system" fn(*mut f32, *mut c_void, *mut c_void) -> i32,
    pub(super) event_sync: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) dtoh_async: unsafe extern "system" fn(*mut c_void, u64, usize, *mut c_void) -> i32,
    pub(super) stream_wait_event: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> i32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
}

impl Api {
    pub(super) fn load() -> Result<Self, GpuError> {
        let lib = load_nvcuda()?;
        Ok(Self {
            graph: graph::GraphApi::load(lib),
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
            dtod_async: sym(lib, "cuMemcpyDtoDAsync_v2")?,
            host_alloc: sym(lib, "cuMemAllocHost_v2")?,
            host_free: sym(lib, "cuMemFreeHost")?,
            host_register: sym(lib, "cuMemHostRegister_v2")?,
            host_unregister: sym(lib, "cuMemHostUnregister")?,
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
            event_elapsed: sym(lib, "cuEventElapsedTime")?,
            event_sync: sym(lib, "cuEventSynchronize")?,
            dtoh_async: sym(lib, "cuMemcpyDtoHAsync_v2")?,
            stream_wait_event: sym(lib, "cuStreamWaitEvent")?,
        })
    }

    pub(super) unsafe fn open_device(self) -> Result<Device, GpuError> {
        // SAFETY: caller vừa load DLL; cuInit một lần cho tiến trình.
        let code = unsafe { (self.init)(0) };
        if code != 0 {
            return Err(GpuError::unavailable(code, format!("cuInit {code}")));
        }
        let mut count = 0i32;
        // SAFETY: cuInit đã thành công; count là biến cục bộ hợp lệ để ghi.
        let code = unsafe { (self.device_count)(&mut count) };
        if code != 0 || count <= 0 {
            return Err(GpuError::unavailable(code, "không có GPU CUDA"));
        }
        let mut device = 0i32;
        // SAFETY: count > 0 nên thiết bị 0 tồn tại; device là biến cục bộ hợp lệ để ghi.
        let code = unsafe { (self.device_get)(&mut device, 0) };
        if code != 0 {
            return Err(GpuError::cuda(code, format!("cuDeviceGet {code}")));
        }
        // Spin giúp lần sync ngắn hơn. Bỏ qua nếu context đã được tạo trước đó.
        // SAFETY: device hợp lệ từ cuDeviceGet; chỉ đặt cờ spin, lỗi được bỏ qua có chủ đích.
        let _ = unsafe { (self.set_flags)(device, 1) };
        let mut ctx: *mut c_void = std::ptr::null_mut();
        // SAFETY: device hợp lệ; ctx là biến cục bộ nhận primary context.
        let code = unsafe { (self.retain)(&mut ctx, device) };
        if code != 0 || ctx.is_null() {
            return Err(GpuError::cuda(
                code,
                format!("không giữ được primary context ({code})"),
            ));
        }
        // SAFETY: ctx vừa retain thành công và khác null.
        let code = unsafe { (self.set_current)(ctx) };
        if code != 0 {
            // SAFETY: hoàn tác đúng một lần retain phía trên.
            unsafe { (self.release)(device) };
            return Err(GpuError::cuda(code, format!("cuCtxSetCurrent {code}")));
        }
        let mut stream: *mut c_void = std::ptr::null_mut();
        // SAFETY: context đã current; stream là biến cục bộ nhận handle.
        let code = unsafe { (self.stream_create)(&mut stream, 1) };
        if code != 0 || stream.is_null() {
            // SAFETY: hoàn tác đúng một lần retain phía trên.
            unsafe { (self.release)(device) };
            return Err(GpuError::cuda(
                code,
                format!("không tạo được stream ({code})"),
            ));
        }
        let module = match load_module(&self) {
            Ok(module) => module,
            Err(err) => {
                // SAFETY: stream do stream_create phía trên tạo, chưa có lệnh nào; huỷ đúng một lần.
                unsafe { (self.stream_destroy)(stream) };
                // SAFETY: hoàn tác đúng một lần retain phía trên.
                unsafe { (self.release)(device) };
                return Err(err);
            }
        };
        let mut kernels = [0usize; KERNEL_NAMES.len()];
        for (slot, name) in KERNEL_NAMES.iter().enumerate() {
            match kernel(&self, module, name) {
                Ok(func) => kernels[slot] = func as usize,
                Err(err) => {
                    // SAFETY: module do load_module phía trên nạp; gỡ đúng một lần.
                    unsafe { (self.unload)(module) };
                    // SAFETY: stream do stream_create phía trên tạo, chưa có lệnh nào; huỷ đúng một lần.
                    unsafe { (self.stream_destroy)(stream) };
                    // SAFETY: hoàn tác đúng một lần retain phía trên.
                    unsafe { (self.release)(device) };
                    return Err(err);
                }
            }
        }
        Ok(Device {
            graphs: graph::Graphs::default(),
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
            stage_pool: std::sync::OnceLock::new(),
            free_seen: Cell::new(None),
            host_pins: std::collections::HashMap::new(),
            copy_inflight: Cell::new(0),
            cstream: 0,
            copy_done: 0,
            slot_done: [0; COPY_SLOTS],
            fence_frozen: Cell::new(false),
            route_defer: Cell::new(0),
            compute_done: 0,
            copies_pending: Cell::new(false),
            rb_host: 0,
            rb_cap: 0,
            up_buf: Cell::new(0),
            up_cap: Cell::new(0),
            up_used: Cell::new(0),
            up_want: Cell::new(UPLOAD_ARENA),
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
            batch_tmp: 0,
            batch_tmp_cap: 0,
            hc_fp32_only: false,
            silu_gate: false,
            comb_pending: Cell::new(None),
            attn_kv: Vec::new(),
            mma: 0,
            mma_cap: 0,
            mma_host: Vec::new(),
            mem: Default::default(),
            res_own: 0,
            prefetcher: None,
        })
    }
}

pub(super) fn kernel(api: &Api, module: *mut c_void, name: &CStr) -> Result<*mut c_void, GpuError> {
    let mut func: *mut c_void = std::ptr::null_mut();
    // SAFETY: module vừa nạp trong context hiện tại; name kết thúc bằng NUL; func là biến cục bộ.
    let code = unsafe { (api.get_fn)(&mut func, module, name.as_ptr()) };
    if code != 0 || func.is_null() {
        return Err(GpuError::cuda(
            code,
            format!("không thấy kernel {} ({code})", name.to_string_lossy()),
        ));
    }
    Ok(func)
}

pub(super) fn load_module(api: &Api) -> Result<*mut c_void, GpuError> {
    let mut image = concat!(
        include_str!("../gemv.ptx"),
        "\n",
        include_str!("../prefill.ptx"),
        "\n",
        include_str!("../delta.ptx"),
        "\n",
        include_str!("../attention_rows.ptx"),
        "\n",
        include_str!("../route_n.ptx"),
        "\n",
        include_str!("../moe_seg.ptx"),
        "\n",
        include_str!("../attn_group.ptx"),
        "\n",
        include_str!("../moe_group.ptx"),
        "\n",
        include_str!("../hc_split.ptx"),
        "\n",
        include_str!("../hc_reord.ptx"),
        "\n",
        include_str!("../rows.ptx"),
        "\n",
        include_str!("../proj_tile.ptx"),
        "\n",
        include_str!("../attn_fast.ptx"),
        "\n",
        include_str!("../recur_fast.ptx"),
        "\n",
        include_str!("../moe_fast.ptx"),
        "\n",
        include_str!("../ple.ptx"),
        "\n",
        include_str!("../plain.ptx"),
        "\n",
        include_str!("../q8.ptx")
    )
    .as_bytes()
    .to_vec();
    image.push(0);
    let mut module: *mut c_void = std::ptr::null_mut();
    // SAFETY: image là PTX kết thúc bằng NUL; context đã current.
    let code = unsafe { (api.load)(&mut module, image.as_ptr()) };
    if code != 0 || module.is_null() {
        let detail = ptx_log(&image).unwrap_or_default();
        return Err(GpuError::cuda(
            code,
            format!("PTX không nạp được ({code}) {detail}"),
        ));
    }
    Ok(module)
}

pub(super) fn ptx_log(image: &[u8]) -> Option<String> {
    let name: Vec<u16> = "nvcuda.dll"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: tên DLL là UTF-16 kết thúc bằng NUL.
    let lib = unsafe { LoadLibraryW(name.as_ptr()) };
    if lib.is_null() {
        return None;
    }
    let sym = b"cuModuleLoadDataEx\0";
    // SAFETY: lib khác null; tên hàm là chuỗi byte kết thúc bằng NUL.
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
    // SAFETY: func là cuModuleLoadDataEx khác null; chữ ký LoadEx khớp CUDA Driver API.
    let load_ex: LoadEx = unsafe { std::mem::transmute(func) };
    let mut log = vec![0u8; 8192];
    let mut log_size = log.len() as u32;
    let mut options = [5u32, 6u32];
    let mut module = std::ptr::null_mut();
    let mut vals = [
        log.as_mut_ptr() as *mut c_void,
        (&mut log_size) as *mut u32 as *mut c_void,
    ];
    // SAFETY: options/vals đủ 2 phần tử; log, log_size sống hết lời gọi; image kết thúc bằng NUL.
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

/// D6: phiên bản driver NVIDIA đọc qua NVML (`nvml.dll`). `None` khi máy không có NVML.
pub(crate) fn nvml_driver_version() -> Option<String> {
    let name: Vec<u16> = "nvml.dll"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: tên DLL là UTF-16 kết thúc bằng NUL.
    let lib = unsafe { LoadLibraryW(name.as_ptr()) };
    if lib.is_null() {
        return None;
    }
    let find = |sym: &[u8]| {
        // SAFETY: lib khác null; tên hàm là chuỗi byte kết thúc bằng NUL.
        let ptr = unsafe { GetProcAddress(lib, sym.as_ptr().cast()) };
        (!ptr.is_null()).then_some(ptr)
    };
    type Plain = unsafe extern "C" fn() -> i32;
    type Version = unsafe extern "C" fn(*mut u8, u32) -> i32;
    // SAFETY: ba con trỏ khác null; chữ ký khớp nvmlInit_v2, nvmlSystemGetDriverVersion và
    // nvmlShutdown của NVML.
    let (init, version, shutdown) = unsafe {
        (
            std::mem::transmute::<*mut c_void, Plain>(find(b"nvmlInit_v2\0")?),
            std::mem::transmute::<*mut c_void, Version>(find(b"nvmlSystemGetDriverVersion\0")?),
            std::mem::transmute::<*mut c_void, Plain>(find(b"nvmlShutdown\0")?),
        )
    };
    // SAFETY: NVML cho phép init nhiều lần, mỗi lần đi kèm một shutdown.
    if unsafe { init() } != 0 {
        return None;
    }
    let mut buf = [0u8; 96];
    // SAFETY: buffer 96 byte sống hết lời gọi; NVML ghi chuỗi kết thúc bằng NUL.
    let code = unsafe { version(buf.as_mut_ptr(), buf.len() as u32) };
    // SAFETY: đã init thành công ở trên.
    unsafe { shutdown() };
    if code != 0 {
        return None;
    }
    let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
    let text = String::from_utf8_lossy(&buf[..end]).trim().to_string();
    (!text.is_empty()).then_some(text)
}

pub(super) fn load_nvcuda() -> Result<*mut c_void, GpuError> {
    let name: Vec<u16> = "nvcuda.dll"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    // SAFETY: tên DLL kết thúc bằng NUL.
    let lib = unsafe { LoadLibraryW(name.as_ptr()) };
    if lib.is_null() {
        Err(GpuError::unavailable(0, "không thấy nvcuda.dll"))
    } else {
        Ok(lib)
    }
}

pub(super) fn sym<T>(lib: *mut c_void, name: &str) -> Result<T, GpuError> {
    let mut cstr = Vec::with_capacity(name.len() + 1);
    cstr.extend(name.bytes());
    cstr.push(0);
    // SAFETY: lib là nvcuda.dll; tên hàm kết thúc bằng NUL.
    let ptr = unsafe { GetProcAddress(lib, cstr.as_ptr().cast()) };
    if ptr.is_null() {
        return Err(GpuError::unavailable(0, format!("nvcuda.dll thiếu {name}")));
    }
    // SAFETY: GetProcAddress trả con trỏ hàm cùng kích thước với *mut c_void.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}
