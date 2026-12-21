use super::*;

/// Mỗi device giữ một bộ event có timing riêng, không dùng lại copy_done để tính giờ.
pub(in crate::gpu::drv) struct CopyProfile {
    query: EventQuery,
    elapsed: EventElapsed,
    events: Vec<[usize; 2]>,
    waits: Cell<usize>,
    pending: Cell<usize>,
    failed: Cell<bool>,
}

impl CopyProfile {
    pub(in crate::gpu::drv) fn new(api: &Api) -> Option<Self> {
        if !llmk_env::PROFILE.on() {
            return None;
        }
        let mut prof = Self {
            query: api.event_query?,
            elapsed: api.event_elapsed?,
            events: vec![[0; 2]; 64],
            waits: Cell::new(0),
            pending: Cell::new(0),
            failed: Cell::new(false),
        };
        for slot in prof.events.iter_mut().flatten() {
            let mut event = std::ptr::null_mut();
            // SAFETY: context của device đang current, cờ 0 bật timing.
            if unsafe { (api.event_create)(&mut event, 0) } != 0 {
                prof.destroy(api);
                return None;
            }
            *slot = event as usize;
        }
        Some(prof)
    }

    pub(in crate::gpu::drv) fn destroy(self, api: &Api) {
        for event in self.events.into_iter().flatten().filter(|&e| e != 0) {
            // SAFETY: chỉ huỷ handle đã tạo thành công, trước khi nhả context.
            unsafe { (api.event_destroy)(event as *mut c_void) };
        }
    }

    /// Hết cặp vẫn đếm tất cả lần chờ. Lỗi đo không thay đổi hàng rào DMA.
    pub(super) fn begin(&self, dev: &Device) -> Option<(&Self, usize)> {
        const CUDA_ERROR_NOT_READY: i32 = 600;
        self.waits.set(self.waits.get() + 1);
        // SAFETY: copies_pending chỉ bật sau khi ghi copy_done trên stream chép.
        match unsafe { (self.query)(dev.copy_done as *mut c_void) } {
            0 => return None,
            CUDA_ERROR_NOT_READY => {}
            _ => {
                self.failed.set(true);
                return None;
            }
        }
        let i = self.pending.get();
        self.pending.set(i + 1);
        let &[start, end] = self.events.get(i)?;
        self.record(dev, start);
        Some((self, end))
    }

    pub(super) fn record(&self, dev: &Device, event: usize) {
        // SAFETY: event và stream tính thuộc cùng device, còn sống tới cuối lượt.
        if unsafe { (dev.api.event_record)(event as *mut c_void, dev.stream as *mut c_void) } != 0 {
            self.failed.set(true);
        }
    }

    pub(super) fn take(&self) -> String {
        let waits = self.waits.replace(0);
        let pending = self.pending.replace(0);
        if self.failed.replace(false) {
            return String::new();
        }
        let mut stall = 0.0;
        for &[start, end] in self.events.iter().take(pending) {
            let mut ms = 0.0;
            // SAFETY: cả hai mốc đã ghi trước lần đọc đầu ra. Không đợi thêm tại đây.
            if unsafe { (self.elapsed)(&mut ms, start as *mut c_void, end as *mut c_void) } != 0 {
                return String::new();
            }
            stall += f64::from(ms);
        }
        format!(" copy_wait_n={waits} copy_wait_pending_n={pending} copy_stall_ms={stall:.3}")
    }
}
