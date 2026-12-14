//! Bộ nhớ device và host ghim: cấp phát, chép lên/xuống, stream copy riêng cho expert.

use super::*;

/// Buffer ghim chia cho các luồng pool; mỗi luồng ghi một khúc riêng.
pub(super) struct StagePtr(*mut u8);

// SAFETY: `upload_queued` chỉ cho mỗi luồng ghi một khúc không chồng, join trước khi đọc.
unsafe impl Sync for StagePtr {}

impl StagePtr {
    fn get(&self) -> *mut u8 {
        self.0
    }
}

/// D3: sổ cấp phát device. Mọi `cuMemAlloc`/`cuMemFree` của llmk đi qua `Device::alloc` và
/// `Device::free_ptr`, nên `bytes` là tổng đang giữ và `peak` là đỉnh từ lần `take_peak` trước.
#[derive(Default)]
pub(crate) struct Ledger {
    live: std::collections::HashMap<u64, usize>,
    pub(crate) bytes: usize,
    pub(crate) peak: usize,
    pub(crate) allocs: u64,
    pub(crate) frees: u64,
    /// `LLMK_GPU_VRAM_LIMIT` tính theo byte. 0 là không giới hạn.
    pub(crate) limit: usize,
}

impl Ledger {
    pub(crate) fn size_of(&self, ptr: u64) -> usize {
        self.live.get(&ptr).copied().unwrap_or(0)
    }

    /// Trả đỉnh từ lần gọi trước rồi đặt lại về mức đang giữ.
    pub(crate) fn take_peak(&mut self) -> usize {
        std::mem::replace(&mut self.peak, self.bytes)
    }
}

/// D3: ảnh chụp bộ nhớ phía driver, chưa phân loại trọng số và expert.
#[derive(Clone, Copy, Default)]
pub(crate) struct DeviceMem {
    pub live: usize,
    pub peak: usize,
    pub allocs: u64,
    pub frees: u64,
    /// KV attention và residual trên card.
    pub sequence: usize,
    /// `x`, `y`, scratch, HC, combine, MMA.
    pub scratch: usize,
    /// Host ghim: stage, cụm copy expert, đọc sớm.
    pub pinned_host: usize,
    pub graphs: usize,
}

impl Device {
    pub(crate) fn alloc(&mut self, bytes: usize) -> Result<u64, GpuError> {
        self.bind()?;
        if bytes == 0 {
            return Err(GpuError::msg("cấp phát 0 byte"));
        }
        let m = &self.mem;
        if m.limit != 0 && m.bytes.saturating_add(bytes) > m.limit {
            // Cùng mã lỗi với driver để mọi đường thiếu VRAM xử lý như thật.
            return Err(GpuError::cuda(
                CUDA_OOM,
                format!("vượt LLMK_GPU_VRAM_LIMIT ({} MiB)", m.limit >> 20),
            ));
        }
        let mut ptr = 0u64;
        // SAFETY: context current, bytes > 0.
        self.check(unsafe { (self.api.alloc)(&mut ptr, bytes) })?;
        let m = &mut self.mem;
        m.live.insert(ptr, bytes);
        m.bytes += bytes;
        m.peak = m.peak.max(m.bytes);
        m.allocs += 1;
        Ok(ptr)
    }

    pub(crate) fn free_ptr(&mut self, ptr: u64) {
        if ptr == 0 {
            return;
        }
        if let Some(bytes) = self.mem.live.remove(&ptr) {
            self.mem.bytes -= bytes;
            self.mem.frees += 1;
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
        let index = self.copy_at.get() % COPY_SLOTS;
        if self.copy_at.get() >= COPY_SLOTS {
            // M3: chỉ đợi DMA lần trước của chính slot này; các slot khác vẫn chạy, nên memcpy
            // vào buffer ghim gối lên DMA thay vì xả cả cụm 8 slot một lần.
            // SAFETY: event do ensure_copy_stream tạo và đã ghi trên cstream ở lần dùng slot trước.
            self.check(unsafe { (self.api.event_sync)(self.slot_done[index] as *mut c_void) })?;
        }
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
        if !self.fence_frozen.get() {
            // SAFETY: event và stream do context này tạo.
            self.check(unsafe {
                (self.api.event_record)(
                    self.compute_done as *mut c_void,
                    self.stream as *mut c_void,
                )
            })?;
            // SAFETY: cstream và event compute_done do ensure_copy_stream tạo trong context hiện tại.
            self.check(unsafe {
                (self.api.stream_wait_event)(cstream, self.compute_done as *mut c_void, 0)
            })?;
        }
        // SAFETY: stage ghim; dst thuộc context hiện tại.
        self.check(unsafe {
            (self.api.htod_async)(dst, stage_bytes.as_ptr().cast(), stage_bytes.len(), cstream)
        })?;
        // SAFETY: event copy_done và cstream do ensure_copy_stream tạo trong context hiện tại.
        self.check(unsafe { (self.api.event_record)(self.copy_done as *mut c_void, cstream) })?;
        // SAFETY: event của slot do ensure_copy_stream tạo; cstream thuộc context hiện tại.
        self.check(unsafe {
            (self.api.event_record)(self.slot_done[index] as *mut c_void, cstream)
        })?;
        self.copies_pending.set(true);
        self.copy_at.set(self.copy_at.get() + 1);
        self.copy_inflight.set(self.copy_inflight.get() + 1);
        Ok(())
    }

    pub(super) fn ensure_copy_stream(&mut self) -> Result<(), GpuError> {
        if self.cstream != 0 {
            return Ok(());
        }
        let mut stream: *mut c_void = std::ptr::null_mut();
        // SAFETY: context current; 1 = CU_STREAM_NON_BLOCKING.
        self.check(unsafe { (self.api.stream_create)(&mut stream, 1) })?;
        self.cstream = stream as usize;
        let [copy_done, compute_done] = [&mut self.copy_done, &mut self.compute_done];
        for slot in [copy_done, compute_done]
            .into_iter()
            .chain(self.slot_done.iter_mut())
        {
            let mut event: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
            let code = unsafe { (self.api.event_create)(&mut event, 2) };
            if code != 0 {
                return Err(GpuError::cuda(code, format!("cuEventCreate {code}")));
            }
            *slot = event as usize;
        }
        Ok(())
    }

    /// M3: `freeze == true`: copy expert từ giờ chỉ đợi các kernel đã xếp tới lúc này, không đợi
    /// kernel xếp sau. Chỉ đúng khi kernel xếp sau chỉ đọc expert đang được giữ (không bị
    /// thay slot), như GEMM theo expert của prefill theo lô. `false`: về lại mốc mỗi lần copy.
    pub(crate) fn copy_fence(&mut self, freeze: bool) -> Result<(), GpuError> {
        self.bind()?;
        if freeze {
            self.ensure_copy_stream()?;
            // SAFETY: event và hai stream do context này tạo.
            self.check(unsafe {
                (self.api.event_record)(
                    self.compute_done as *mut c_void,
                    self.stream as *mut c_void,
                )
            })?;
            // SAFETY: cstream và event compute_done do ensure_copy_stream tạo.
            self.check(unsafe {
                (self.api.stream_wait_event)(
                    self.cstream as *mut c_void,
                    self.compute_done as *mut c_void,
                    0,
                )
            })?;
        }
        self.fence_frozen.set(freeze);
        Ok(())
    }

    /// Stream tính đợi mọi copy expert đã xếp. Không chặn host.
    pub(super) fn wait_copies(&self) -> Result<(), GpuError> {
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

    pub(super) fn copy_sync(&self) -> Result<(), GpuError> {
        if self.cstream != 0 {
            // SAFETY: stream do ensure_copy_stream tạo.
            self.check(unsafe { (self.api.stream_sync)(self.cstream as *mut c_void) })?;
        }
        self.copy_inflight.set(0);
        Ok(())
    }

    pub(super) fn grow_copy_slot(&mut self, index: usize, bytes: usize) -> Result<(), GpuError> {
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

    pub(super) fn upload_staged(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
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

    /// Đợi stream rồi đọc `dst.len()` byte từ `src` qua buffer ghim (bản pageable trên WDDM chậm).
    pub(super) fn download_staged(&mut self, src: u64, dst: &mut [u8]) -> Result<(), GpuError> {
        const CHUNK: usize = 8 * 1024 * 1024;
        self.bind()?;
        self.stream_sync()?;
        if dst.is_empty() {
            return Ok(());
        }
        self.grow_stage(dst.len().min(CHUNK))?;
        let mut off = 0;
        while off < dst.len() {
            let n = (dst.len() - off).min(self.stage_cap);
            let stage = self.stage as *mut u8;
            // SAFETY: stage ghim đủ `n` byte; src + off .. + n nằm trong vùng device của caller.
            self.check(unsafe {
                (self.api.dtoh_async)(
                    stage.cast(),
                    src + off as u64,
                    n,
                    self.stream as *mut c_void,
                )
            })?;
            self.stream_sync()?;
            // SAFETY: bản copy vào stage đã xong (stream_sync); dst đủ chỗ cho `off + n`.
            unsafe { std::ptr::copy_nonoverlapping(stage, dst.as_mut_ptr().add(off), n) };
            off += n;
        }
        Ok(())
    }

    pub(super) fn grow_stage(&mut self, bytes: usize) -> Result<(), GpuError> {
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

    #[cfg(test)]
    pub(super) fn read_device(&mut self, src: u64, dst: &mut [u8]) -> Result<(), GpuError> {
        self.bind()?;
        // SAFETY: dst đủ dài; src là bộ nhớ device của context này.
        self.check(unsafe { (self.api.dtoh)(dst.as_mut_ptr().cast(), src, dst.len()) })
    }

    /// Đợi stream rồi đọc `y.len()` f32 từ `src` về host.
    pub(crate) fn finish_into(&mut self, src: u64, y: &mut [f32]) -> Result<(), GpuError> {
        self.bind()?;
        self.stream_sync()?;
        self.dtoh_bytes(f32_bytes_mut(y), src)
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
            self.res_own = self.res;
        }
        self.htod_bytes(self.res, f32_bytes(data))
    }

    /// Prefill theo lô: đổi buffer residual đang dùng sang `ptr` (`cap` byte), trả buffer cũ.
    /// Combine đang treo chạy trên buffer cũ trước khi đổi.
    pub(crate) fn res_swap(&mut self, ptr: u64, cap: usize) -> Result<(u64, usize), GpuError> {
        self.bind()?;
        let old = (self.res, self.res_cap);
        self.res = ptr;
        self.res_cap = cap;
        Ok(old)
    }

    /// Chép `bytes` byte giữa hai vùng device trên stream tính. Không đợi.
    pub(crate) fn dtod(&mut self, dst: u64, src: u64, bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        if bytes == 0 {
            return Ok(());
        }
        let started = std::time::Instant::now();
        // SAFETY: dst và src là bộ nhớ device của context này, mỗi vùng dài ít nhất `bytes`;
        // lệnh xếp sau kernel ghi src trên cùng stream nên đọc đúng giá trị đã tính.
        let run = self
            .check(unsafe { (self.api.dtod_async)(dst, src, bytes, self.stream as *mut c_void) });
        super::call_note(2, started);
        run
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

    /// Buffer ghim `bytes` byte và event cho lần đọc sớm của DeltaNet.
    pub(super) fn ensure_readback(&mut self, bytes: usize) -> Result<(), GpuError> {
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

    /// D3: residual đang dùng là vùng của device, không phải lát mượn của lô prefill.
    /// CUDA Graph của HC chỉ ghi lại trên vùng này vì lát prefill đổi địa chỉ theo token.
    pub(super) fn res_owned(&self) -> bool {
        self.res != 0 && self.res == self.res_own
    }

    pub(crate) fn mem_snapshot(&mut self) -> DeviceMem {
        let size = |ptr: u64| self.mem.size_of(ptr);
        let sequence = self
            .attn_kv
            .iter()
            .map(|&(ptr, _, _)| size(ptr))
            .sum::<usize>()
            + size(self.res_own);
        let scratch = [self.x, self.y, self.scratch, self.hcb, self.comb, self.mma]
            .into_iter()
            .map(size)
            .sum();
        DeviceMem {
            live: self.mem.bytes,
            peak: self.mem.take_peak(),
            allocs: self.mem.allocs,
            frees: self.mem.frees,
            sequence,
            scratch,
            pinned_host: self.stage_cap + self.copy_cap.iter().sum::<usize>() + self.rb_cap,
            graphs: self.graph_stats().0,
        }
    }

    pub(crate) fn alloc_zero(&mut self, bytes: usize) -> Result<u64, GpuError> {
        let ptr = self.alloc(bytes)?;
        if let Err(err) = self.memset_zero(ptr, bytes) {
            self.free_ptr(ptr);
            return Err(err);
        }
        Ok(ptr)
    }

    pub(super) fn at(&self, floats: usize) -> u64 {
        self.scratch + (floats.saturating_mul(4) as u64)
    }

    pub(super) fn htod_async(&self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        if src.is_empty() {
            return Ok(());
        }
        let started = std::time::Instant::now();
        // SAFETY: src sống đến lần stream_sync của caller; dst thuộc context hiện tại.
        let run = self.check(unsafe {
            (self.api.htod_async)(
                dst,
                src.as_ptr().cast(),
                src.len(),
                self.stream as *mut c_void,
            )
        });
        super::call_note(1, started);
        run
    }

    pub(super) fn htod_bytes(&self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        // Caller giữ `src` đến lần stream_sync kế, trước khi đọc kết quả về host.
        self.htod_async(dst, src)
    }

    pub(super) fn dtoh_bytes(&self, dst: &mut [u8], src: u64) -> Result<(), GpuError> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: dst đủ dài; src là bộ nhớ device, kernel trên stream đã sync.
        self.check(unsafe { (self.api.dtoh)(dst.as_mut_ptr().cast(), src, dst.len()) })
    }

    pub(super) fn memset_zero(&self, ptr: u64, bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        // SAFETY: ptr vừa alloc trong context này. Lệnh nằm trên stream tính,
        // trước kernel đọc cùng vùng nhớ.
        self.check(unsafe { (self.api.memset_async)(ptr, 0, bytes, self.stream as *mut c_void) })
    }

    pub(super) fn grow_x(&mut self, need: usize) -> Result<(), GpuError> {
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

    pub(super) fn grow_y(&mut self, need: usize) -> Result<(), GpuError> {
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
    pub(super) fn grow_w(&mut self, need: usize) -> Result<(), GpuError> {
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

    pub(super) fn grow_scratch(&mut self, need: usize) -> Result<(), GpuError> {
        if need <= self.scratch_cap {
            return Ok(());
        }
        // Mọi graph HC đều đọc scratch, không thể tái sử dụng sau khi cấp lại.
        if self.scratch != 0 {
            self.release_graphs();
        }
        let old = self.scratch;
        self.scratch = 0;
        self.scratch_cap = 0;
        self.free_ptr(old);
        self.scratch = self.alloc(need)?;
        self.scratch_cap = need;
        Ok(())
    }
}
