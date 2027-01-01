//! FFI CUDA Driver API: bảng hàm `Api` lấy từ thư viện driver (`dl::cuda_lib`), mở device,
//! nạp module PTX.

use super::*;

pub(super) type EventQuery = unsafe extern "system" fn(*mut c_void) -> i32;
pub(super) type EventElapsed = unsafe extern "system" fn(*mut f32, *mut c_void, *mut c_void) -> i32;

/// `CUDA_MEMCPY2D` của `cuda.h`.
#[repr(C)]
pub(super) struct Copy2d {
    pub(super) src_x: usize,
    pub(super) src_y: usize,
    pub(super) src_type: u32,
    pub(super) src_host: *const c_void,
    pub(super) src_device: u64,
    pub(super) src_array: *mut c_void,
    pub(super) src_pitch: usize,
    pub(super) dst_x: usize,
    pub(super) dst_y: usize,
    pub(super) dst_type: u32,
    pub(super) dst_host: *mut c_void,
    pub(super) dst_device: u64,
    pub(super) dst_array: *mut c_void,
    pub(super) dst_pitch: usize,
    pub(super) width: usize,
    pub(super) height: usize,
}

pub(super) struct Api {
    pub(super) graph: Option<graph::GraphApi>,
    pub(super) init: unsafe extern "system" fn(u32) -> i32,
    pub(super) device_count: unsafe extern "system" fn(*mut i32) -> i32,
    pub(super) device_get: unsafe extern "system" fn(*mut i32, i32) -> i32,
    pub(super) device_name: unsafe extern "system" fn(*mut u8, i32, i32) -> i32,
    /// `cuDeviceGetLuid(luid, node_mask, device)`, chỉ có trên Windows.
    pub(super) device_luid: Option<unsafe extern "system" fn(*mut u8, *mut u32, i32) -> i32>,
    pub(super) retain: unsafe extern "system" fn(*mut *mut c_void, i32) -> i32,
    pub(super) release: unsafe extern "system" fn(i32) -> i32,
    pub(super) set_current: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) mem_info: unsafe extern "system" fn(*mut usize, *mut usize) -> i32,
    pub(super) alloc: unsafe extern "system" fn(*mut u64, usize) -> i32,
    pub(super) free: unsafe extern "system" fn(u64) -> i32,
    pub(super) htod_async: unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> i32,
    pub(super) dtoh: unsafe extern "system" fn(*mut c_void, u64, usize) -> i32,
    pub(super) dtod_async: unsafe extern "system" fn(u64, u64, usize, *mut c_void) -> i32,
    pub(super) dtod_2d: unsafe extern "system" fn(*const Copy2d, *mut c_void) -> i32,
    pub(super) host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize) -> i32,
    pub(super) host_free: unsafe extern "system" fn(*mut c_void) -> i32,
    /// `cuMemHostRegister_v2(p, bytes, flags)`: ghim vùng RAM có sẵn để DMA đọc thẳng.
    pub(super) host_register: unsafe extern "system" fn(*mut c_void, usize, u32) -> i32,
    pub(super) host_unregister: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) load: unsafe extern "system" fn(*mut *mut c_void, *const u8) -> i32,
    pub(super) get_fn:
        unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const std::ffi::c_char) -> i32,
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
    pub(super) err_name: unsafe extern "system" fn(i32, *mut *const std::ffi::c_char) -> i32,
    pub(super) stream_create: unsafe extern "system" fn(*mut *mut c_void, u32) -> i32,
    pub(super) stream_destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) stream_sync: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) memset_async: unsafe extern "system" fn(u64, u8, usize, *mut c_void) -> i32,
    pub(super) set_flags: unsafe extern "system" fn(i32, u32) -> i32,
    pub(super) event_create: unsafe extern "system" fn(*mut *mut c_void, u32) -> i32,
    pub(super) event_destroy: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) event_record: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    /// `cuDeviceGetAttribute(out, attribute, device)`; chỉ dùng để nhận đời card.
    pub(super) device_attr: Option<unsafe extern "system" fn(*mut i32, i32, i32) -> i32>,
    pub(super) event_query: Option<EventQuery>,
    pub(super) stream_query: Option<EventQuery>,
    pub(super) event_elapsed: Option<EventElapsed>,
    pub(super) event_sync: unsafe extern "system" fn(*mut c_void) -> i32,
    pub(super) dtoh_async: unsafe extern "system" fn(*mut c_void, u64, usize, *mut c_void) -> i32,
    pub(super) stream_wait_event: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> i32,
}

/// Kiến trúc card dạng `sm_XY` (Ampere là 80). `None` khi driver không trả lời.
pub(crate) fn arch_of(dev: &Device) -> Option<u32> {
    let attr = dev.api.device_attr?;
    // 75 và 76: COMPUTE_CAPABILITY_MAJOR và _MINOR.
    let read = |which: i32| {
        let mut value = 0i32;
        // SAFETY: `value` là biến cục bộ hợp lệ để ghi; `dev.device` lấy từ cuDeviceGet.
        let code = unsafe { attr(&mut value, which, dev.device) };
        (code == 0).then_some(value)
    };
    u32::try_from(read(75)? * 10 + read(76)?).ok()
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
            device_luid: sym(lib, "cuDeviceGetLuid").ok(),
            retain: sym(lib, "cuDevicePrimaryCtxRetain")?,
            release: sym(lib, "cuDevicePrimaryCtxRelease")?,
            set_current: sym(lib, "cuCtxSetCurrent")?,
            mem_info: sym(lib, "cuMemGetInfo_v2")?,
            alloc: sym(lib, "cuMemAlloc_v2")?,
            free: sym(lib, "cuMemFree_v2")?,
            htod_async: sym(lib, "cuMemcpyHtoDAsync_v2")?,
            dtoh: sym(lib, "cuMemcpyDtoH_v2")?,
            dtod_async: sym(lib, "cuMemcpyDtoDAsync_v2")?,
            dtod_2d: sym(lib, "cuMemcpy2DAsync_v2")?,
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
            device_attr: sym(lib, "cuDeviceGetAttribute").ok(),
            event_query: sym(lib, "cuEventQuery").ok(),
            stream_query: sym(lib, "cuStreamQuery").ok(),
            event_elapsed: sym(lib, "cuEventElapsedTime").ok(),
            event_sync: sym(lib, "cuEventSynchronize")?,
            dtoh_async: sym(lib, "cuMemcpyDtoHAsync_v2")?,
            stream_wait_event: sym(lib, "cuStreamWaitEvent")?,
        })
    }

    /// Khởi tạo CUDA và giữ primary context của card 0, đặt nó làm context hiện tại.
    fn open_context(&self) -> Result<(i32, *mut c_void), GpuError> {
        // SAFETY: caller vừa load DLL; cuInit một lần cho tiến trình.
        let code = unsafe { (self.init)(0) };
        if code != 0 {
            return Err(GpuError::unavailable(code, format!("cuInit {code}")));
        }
        let mut count = 0i32;
        // SAFETY: cuInit đã thành công; count là biến cục bộ hợp lệ để ghi.
        let code = unsafe { (self.device_count)(&mut count) };
        if code != 0 || count <= 0 {
            return Err(GpuError::unavailable(
                code,
                llmk_env::tr!("không có GPU CUDA", "no CUDA GPU"),
            ));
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
                llmk_env::text!(
                    "không giữ được primary context ({code})",
                    "cannot retain the primary context ({code})"
                ),
            ));
        }
        // SAFETY: ctx vừa retain thành công và khác null.
        let code = unsafe { (self.set_current)(ctx) };
        if code != 0 {
            // SAFETY: hoàn tác đúng một lần retain phía trên.
            unsafe { (self.release)(device) };
            return Err(GpuError::cuda(code, format!("cuCtxSetCurrent {code}")));
        }
        Ok((device, ctx))
    }

    fn open_stream(&self) -> Result<*mut c_void, GpuError> {
        let mut stream: *mut c_void = std::ptr::null_mut();
        // SAFETY: context đã current; stream là biến cục bộ nhận handle.
        let code = unsafe { (self.stream_create)(&mut stream, 1) };
        if code != 0 || stream.is_null() {
            return Err(GpuError::cuda(
                code,
                llmk_env::text!(
                    "không tạo được stream ({code})",
                    "cannot create the stream ({code})"
                ),
            ));
        }
        Ok(stream)
    }

    /// Nạp PTX và tìm mọi kernel. Lỗi thì đã gỡ module.
    fn open_kernels(&self) -> Result<(*mut c_void, [usize; KERNEL_NAMES.len()]), GpuError> {
        let module = load_module(self)?;
        let mut kernels = [0usize; KERNEL_NAMES.len()];
        for (slot, name) in kernels.iter_mut().zip(KERNEL_NAMES) {
            match kernel(self, module, name) {
                Ok(func) => *slot = func as usize,
                Err(err) => {
                    // SAFETY: module do load_module phía trên nạp; gỡ đúng một lần.
                    unsafe { (self.unload)(module) };
                    return Err(err);
                }
            }
        }
        Ok((module, kernels))
    }

    pub(super) unsafe fn open_device(self) -> Result<Device, GpuError> {
        let (device, ctx) = self.open_context()?;
        let stream = self.open_stream().inspect_err(|_| {
            // SAFETY: hoàn tác đúng một lần retain của `open_context`.
            unsafe { (self.release)(device) };
        })?;
        let (module, kernels) = self.open_kernels().inspect_err(|_| {
            // SAFETY: stream vừa tạo, chưa có lệnh nào; huỷ đúng một lần.
            unsafe { (self.stream_destroy)(stream) };
            // SAFETY: hoàn tác đúng một lần retain của `open_context`.
            unsafe { (self.release)(device) };
        })?;
        Ok(Device {
            tape: tape::Tape::new(
                KERNEL_NAMES
                    .iter()
                    .zip(kernels)
                    .filter_map(|(name, func)| {
                        let sizes = tape::param_sizes(ptx_text(), name.to_str().ok()?)?;
                        Some((func, sizes))
                    })
                    .collect(),
            ),
            copy_profile: mem::CopyProfile::new(&self),
            ctx: ctx as usize,
            device,
            module: module as usize,
            kernels,
            stream: stream as usize,
            pick: Default::default(),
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
            host_pins: mem::HostPins::default(),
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
            bulk: mem::Bulk::default(),
            kv_back: dense::KvBack::default(),
            relay: relay::Relay::default(),
            long: long::LongCard::default(),
            scan: pick::ScanCard::default(),
            lot: lot::Lot::default(),
            res: 0,
            res_cap: 0,
            hcb: 0,
            hcb_cap: 0,
            hcb_zero: 0,
            guest: Default::default(),
            rope: (0, Vec::new()),
            hc_shape: (0, 0, 0, 0),
            kprof: (kernel_profile_on() && self.event_elapsed.is_some())
                .then(|| std::cell::RefCell::new(KernelProfile::default())),
            kshape: Cell::new((0, 0, 0, 0)),
            comb: 0,
            comb_cap: 0,
            batch_tmp: 0,
            batch_tmp_cap: 0,
            rows_tmp: (0, 0),
            hc_fp32_only: false,
            silu_gate: false,
            comb_pending: Cell::new(None),
            attn_kv: Vec::new(),
            kv_step: llmk_consts::decoder::gpu::drv::attn::KV_STEP_MIN,
            mma: 0,
            mma_cap: 0,
            mma_host: Vec::new(),
            mem: Default::default(),
            res_own: 0,
            prefetcher: None,
            flow: Default::default(),
            api: self,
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
            llmk_env::text!(
                "không thấy kernel {} ({code})",
                "kernel {} not found ({code})",
                name.to_string_lossy()
            ),
        ));
    }
    Ok(func)
}

/// Mã PTX của mọi kernel, nạp thành một module.
fn ptx_text() -> &'static str {
    concat!(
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
        include_str!("../q8.ptx"),
        "\n",
        include_str!("../flow.ptx"),
        "\n",
        include_str!("../host.ptx"),
        "\n",
        include_str!("../sketch.ptx"),
        "\n",
        include_str!("../sketch_any.ptx"),
        "\n",
        include_str!("../long.ptx"),
        "\n",
        include_str!("../attn_full.ptx"),
        "\n",
        include_str!("../route_plain.ptx"),
        "\n",
        include_str!("../proj_int.ptx"),
        "\n",
        include_str!("../attn_wide.ptx"),
        "\n",
        include_str!("../plain_step.ptx"),
        "\n",
        include_str!("../hc_int.ptx"),
        "\n",
        include_str!("../mxfp4.ptx")
    )
}

pub(super) fn load_module(api: &Api) -> Result<*mut c_void, GpuError> {
    let mut image = ptx_text().as_bytes().to_vec();
    image.push(0);
    let mut module: *mut c_void = std::ptr::null_mut();
    // SAFETY: image là PTX kết thúc bằng NUL; context đã current.
    let code = unsafe { (api.load)(&mut module, image.as_ptr()) };
    if code != 0 || module.is_null() {
        let detail = ptx_log(&image).unwrap_or_default();
        return Err(GpuError::cuda(
            code,
            llmk_env::text!(
                "PTX không nạp được ({code}) {detail}",
                "cannot load PTX ({code}) {detail}"
            ),
        ));
    }
    Ok(module)
}

pub(super) fn ptx_log(image: &[u8]) -> Option<String> {
    let lib = super::dl::open_cuda();
    if lib.is_null() {
        return None;
    }
    let func = super::dl::symbol(lib, b"cuModuleLoadDataEx\0");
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
    let mut options = [5u32, 6u32];
    let mut module = std::ptr::null_mut();
    let mut vals = [
        log.as_mut_ptr() as *mut c_void,
        // Tuỳ chọn 6 nhận thẳng kích thước buffer, không phải con trỏ tới nó.
        std::ptr::without_provenance_mut(log.len()),
    ];
    // SAFETY: options/vals đủ 2 phần tử; log sống hết lời gọi; image kết thúc bằng NUL.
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
        Some(llmk_env::text!("log rỗng ({code})", "empty log ({code})"))
    } else {
        Some(text)
    }
}

/// D6: phiên bản driver NVIDIA đọc qua NVML. `None` khi máy không có NVML.
pub(crate) fn nvml_driver_version() -> Option<String> {
    let lib = super::dl::open_nvml();
    if lib.is_null() {
        return None;
    }
    let find = |sym: &[u8]| {
        let ptr = super::dl::symbol(lib, sym);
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
    let lib = super::dl::open_cuda();
    if lib.is_null() {
        Err(GpuError::unavailable(
            0,
            llmk_env::text!("không thấy {}", "{} not found", super::dl::cuda_lib()),
        ))
    } else {
        Ok(lib)
    }
}

pub(super) fn sym<T>(lib: *mut c_void, name: &str) -> Result<T, GpuError> {
    let mut cstr = Vec::with_capacity(name.len() + 1);
    cstr.extend(name.bytes());
    cstr.push(0);
    let ptr = super::dl::symbol(lib, &cstr);
    if ptr.is_null() {
        return Err(GpuError::unavailable(
            0,
            llmk_env::text!(
                "{} thiếu {name}",
                "{} is missing {name}",
                super::dl::cuda_lib()
            ),
        ));
    }
    // SAFETY: GetProcAddress/dlsym trả con trỏ hàm cùng kích thước với *mut c_void.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}
