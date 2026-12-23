//! Launch kernel và profiler từng kernel (`LLMK_GPU_KERNEL_PROFILE=1`).

use super::*;
use llmk_consts::decoder::gpu::kernel::K_HOST_COPY;

/// Bật bằng `LLMK_GPU_KERNEL_PROFILE=1`; tắt thì không tốn gì ngoài một lần kiểm `Option`.
pub(super) fn kernel_profile_on() -> bool {
    llmk_env::GPU_KERNEL_PROFILE.on()
}

/// Khoá thống kê: (kernel, rows, cols, số ma trận).
pub(super) type KernelKey = (usize, u32, u32, u32);

#[derive(Default)]
pub(super) struct KernelProfile {
    /// Cặp event (start, end) dùng lại giữa các token.
    pub(super) events: Vec<(usize, usize)>,
    pub(super) used: usize,
    pub(super) keys: Vec<(KernelKey, u64)>,
}

/// Byte trọng số một ma trận `rows × cols` theo loại lượng tử.
pub(super) fn mat_bytes(mat: &DevMat) -> u64 {
    let n = mat.rows as u64 * mat.cols as u64;
    match mat.kind {
        DevKind::Q4 => n / 256 * 144,
        DevKind::Q6 => n / 256 * 210,
        DevKind::F16 => n * 2,
        DevKind::Q8 => n / 32 * 34,
        DevKind::F32 => n * 4,
    }
}

impl Device {
    pub(super) fn enqueue(
        &self,
        func: usize,
        grid: u32,
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        self.enqueue_2d(func, grid, 1, block, args)
    }

    pub(super) fn enqueue_2d(
        &self,
        func: usize,
        grid: u32,
        grid_y: u32,
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        self.enqueue_3d(func, grid, grid_y, 1, block, args)
    }

    pub(super) fn enqueue_3d(
        &self,
        func: usize,
        grid: u32,
        grid_y: u32,
        grid_z: u32,
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        if grid == 0 || grid_y == 0 || grid_z == 0 {
            return Ok(());
        }
        // `host_copy` đọc vòng khối ghim nên địa chỉ đổi mỗi lần: để ngoài băng ghi.
        let plain = func == self.kernels[K_HOST_COPY];
        if !plain && self.tape_kernel(func, [grid, grid_y, grid_z], block, args) {
            return Ok(());
        }
        self.tape_flush()?;
        self.launch_now(func, [grid, grid_y, grid_z], block, args)
    }

    /// Giao một kernel cho driver ngay.
    pub(super) fn launch_now(
        &self,
        func: usize,
        [grid, grid_y, grid_z]: [u32; 3],
        block: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), GpuError> {
        let shape = self.kshape.replace((0, 0, 0, 0));
        let timed = match &self.kprof {
            Some(prof) => Some(self.kprof_begin(prof, func, shape)?),
            None => None,
        };
        let started = std::time::Instant::now();
        // HtoD và memset đã nằm trên stream này, nên kernel thấy bản copy đã xong.
        // SAFETY: context current; driver chép args trước khi trả; stream còn sống.
        let launched = self.check(unsafe {
            (self.api.launch)(
                func as *mut c_void,
                grid,
                grid_y,
                grid_z,
                block,
                1,
                1,
                0,
                self.stream as *mut c_void,
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        });
        super::call_note(0, started);
        if let Some(end) = timed {
            // SAFETY: event do kprof_begin tạo, stream còn sống.
            self.check(unsafe {
                (self.api.event_record)(end as *mut c_void, self.stream as *mut c_void)
            })?;
        }
        launched
    }

    /// Ghi event bắt đầu cho kernel `func`, trả event kết thúc.
    pub(super) fn kprof_begin(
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
        let (Some(prof), Some(elapsed)) = (&self.kprof, self.api.event_elapsed) else {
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
            self.check(unsafe { elapsed(&mut ms, start as *mut c_void, end as *mut c_void) })?;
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
            self.check(unsafe { elapsed(&mut span, first as *mut c_void, last as *mut c_void) })?;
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
}
