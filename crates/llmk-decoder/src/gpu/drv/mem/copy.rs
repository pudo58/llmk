//! Chép host ↔ device: stream chép riêng, slot ghim, vùng RAM đã đăng ký, arena upload, đọc sớm.

use super::*;

/// Chép host/device, stream chép và sự kiện.
pub(crate) trait CopyOps {
    fn upload(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError>;

    /// Vector resident vừa cấp, giữ nguyên đến khi huỷ runtime.
    fn upload_vector(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError>;

    /// Xếp bản copy expert lên stream, không đợi từng expert.
    /// Tám buffer ghim, đủ một lớp. `stream_sync` của MoE đợi cả cụm.
    /// Chép `src` lên `dst` qua buffer ghim, trên stream copy riêng. Kernel trên stream tính
    /// chỉ thấy bản copy sau `wait_copies` (MoE gọi trước khi đọc expert). Copy chỉ chạy
    /// sau mọi kernel đã xếp trên stream tính, nên ghi đè slot cũ an toàn.
    fn upload_queued(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError>;

    /// `src` nằm trong vùng đã ghim bằng `pin_hosts`: DMA đọc thẳng, không memcpy. Cùng phụ
    /// thuộc stream và event `copy_done` như đường qua buffer ghim; không dùng slot trung gian.
    fn upload_pinned(&self, dst: u64, src: &[u8]) -> Result<(), GpuError>;

    /// Đăng ký các vùng RAM `blobs` với CUDA (`cuMemHostRegister`), tối đa `limit` byte, theo
    /// thứ tự. Trả `(số vùng, số byte)` đã ghim. Vùng đầu tiên bị từ chối thì dừng, phần còn
    /// lại đi đường buffer ghim trung gian như cũ.
    ///
    /// Driver giới hạn tổng bộ nhớ ghim của tiến trình (trên máy 32 GB đo được khoảng 15 GiB),
    /// và các buffer ghim cấp sau này (slot chép, readback) dùng chung giới hạn đó. Vì vậy sau
    /// khi đăng ký, hàm thử cấp `PIN_HEADROOM` byte ghim; không được thì huỷ bớt các vùng cuối
    /// cho tới khi được.
    ///
    /// # Safety
    /// Mỗi vùng phải giữ nguyên địa chỉ và nội dung, và còn sống, tới khi `unpin_hosts` chạy
    /// (muộn nhất là lúc `Device` bị huỷ).
    unsafe fn pin_hosts(
        &mut self,
        blobs: &[&[u8]],
        limit: usize,
    ) -> Result<(usize, usize), GpuError>;

    /// Huỷ mọi đăng ký của `pin_hosts`, sau khi stream chép đã xong.
    fn unpin_hosts(&mut self);

    fn ensure_copy_stream(&mut self) -> Result<(), GpuError>;

    /// M3: `freeze == true`: copy expert từ giờ chỉ đợi các kernel đã xếp tới lúc này, không đợi
    /// kernel xếp sau. Chỉ đúng khi kernel xếp sau chỉ đọc expert đang được giữ (không bị
    /// thay slot), như GEMM theo expert của prefill theo lô. `false`: về lại mốc mỗi lần copy.
    fn copy_fence(&mut self, freeze: bool) -> Result<(), GpuError>;

    /// Stream tính đợi mọi copy expert đã xếp. Không chặn host.
    fn wait_copies(&self) -> Result<(), GpuError>;

    /// Đọc thời gian sau điểm đồng bộ cuối token hoặc cuối lô, rồi đặt lại bộ đếm.
    fn copy_wait_note(&self) -> String;

    fn copy_sync(&self) -> Result<(), GpuError>;

    fn grow_copy_slot(&mut self, index: usize, bytes: usize) -> Result<(), GpuError>;

    fn upload_staged(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError>;

    /// Đợi stream rồi đọc `dst.len()` byte từ `src` qua buffer ghim (bản pageable trên WDDM chậm).
    fn download_staged(&mut self, src: u64, dst: &mut [u8]) -> Result<(), GpuError>;

    fn grow_stage(&mut self, bytes: usize) -> Result<(), GpuError>;

    /// Buffer ghim `bytes` byte và event cho lần đọc sớm của DeltaNet.
    fn ensure_readback(&mut self, bytes: usize) -> Result<(), GpuError>;

    /// Lệnh chép thô. Nguồn phải sống tới khi lệnh chép xong: dùng cho bộ nhớ ghim do `Device`
    /// quản lý, hoặc khi caller `stream_sync` ngay sau. Mọi chỗ khác dùng `htod_bytes`.
    fn htod_async(&self, dst: u64, src: &[u8]) -> Result<(), GpuError>;

    /// Xếp lệnh chép `src` lên `dst` trên stream tính. Caller được thả hoặc sửa `src` ngay khi
    /// hàm trả về: CUDA không bảo đảm `cuMemcpyHtoDAsync` đã đọc xong nguồn pageable lúc trả về
    /// (Driver API, "API synchronization behavior"), nên nguồn được chép vào vùng đệm do
    /// `Device` giữ tới lần `stream_sync` kế. Nguồn lớn hơn phần còn trống thì đợi stream rồi dùng
    /// lại vùng từ đầu, lớn hơn cả vùng thì chia khúc. Thứ tự các lệnh chép trên cùng stream không
    /// đổi.
    ///
    /// Vùng đệm là bộ nhớ thường, không ghim: bản dùng vùng ghim (`cuMemAllocHost`) cho cùng
    /// logits nhưng decode chậm khoảng 18% trên RTX 4060 (khoảng 140 lần chép nhỏ mỗi token), còn
    /// bộ nhớ thường thì ngang bản cũ (docs/PLAN_V3.md, mục 4).
    fn htod_bytes(&self, dst: u64, src: &[u8]) -> Result<(), GpuError>;

    /// `(địa chỉ, dung lượng)` của vùng đệm `htod_bytes`, cấp lần đầu cần dùng.
    fn upload_arena(&self) -> Result<(usize, usize), GpuError>;

    /// Trả vùng đệm `htod_bytes`. Caller bảo đảm không còn lệnh chép nào đọc nó (stream đã sync).
    fn upload_arena_free(&self);

    /// Test: đổi dung lượng vùng đệm của `htod_bytes` (cấp lại ở lần dùng kế).
    #[cfg(test)]
    fn set_upload_arena(&self, bytes: usize) -> Result<(), GpuError>;

    fn dtoh_bytes(&self, dst: &mut [u8], src: u64) -> Result<(), GpuError>;
}

impl CopyOps for Device {
    fn upload(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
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

    fn upload_vector(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        if self.batch_tmp != 0 && src.len() < 256 * 1024 {
            self.bind()?;
            // htod_bytes giữ bản sao tới stream_sync. Mọi lần đọc vector
            // trên stream tính đã xếp sau lệnh này, kể cả khi sang decode.
            return self.htod_bytes(dst, src);
        }
        self.upload(dst, src)
    }

    fn upload_queued(&mut self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        self.bind()?;
        if src.is_empty() {
            return Ok(());
        }
        self.ensure_copy_stream()?;
        if self
            .host_pins
            .get(&(src.as_ptr() as usize))
            .is_some_and(|&len| len >= src.len())
        {
            return self.upload_pinned(dst, src);
        }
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
        let fill = |start: usize, end: usize| {
            let from = start * CHUNK;
            let to = (end * CHUNK).min(src.len());
            // SAFETY: slot ghim đủ `src.len()`, DMA cũ của slot đã xong; các khúc không chồng.
            unsafe {
                let (s, d) = (src.as_ptr().add(from), stage.get().add(from));
                llmk_cpu::copy_stream(s, d, to - from);
            }
        };
        // Chỉ chờ nhóm chép nhỏ, tránh đánh thức cả pool GEMV cho mỗi expert.
        let pool = self.fence_frozen.get().then(|| {
            self.stage_pool.get_or_init(|| {
                let n = llmk_env::GPU_STAGE_THREADS.parse::<usize>().unwrap_or(4);
                (2..=8).contains(&n).then(|| llmk_cpu::WorkerPool::new(n))
            })
        });
        if let Some(Some(pool)) = pool {
            pool.install(|| llmk_cpu::parallel_for(chunks, &fill));
        } else {
            llmk_cpu::parallel_for(chunks, &fill);
        }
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

    fn upload_pinned(&self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        let cstream = self.cstream as *mut c_void;
        if !self.fence_frozen.get() {
            // SAFETY: event và hai stream do context này tạo.
            self.check(unsafe {
                (self.api.event_record)(
                    self.compute_done as *mut c_void,
                    self.stream as *mut c_void,
                )
            })?;
            // SAFETY: cstream và event compute_done do ensure_copy_stream tạo.
            self.check(unsafe {
                (self.api.stream_wait_event)(cstream, self.compute_done as *mut c_void, 0)
            })?;
        }
        // SAFETY: `src` đã đăng ký với CUDA và, theo hợp đồng của `pin_hosts`, giữ nguyên địa
        // chỉ lẫn nội dung tới khi `unpin_hosts`; dst thuộc context hiện tại.
        self.check(unsafe { (self.api.htod_async)(dst, src.as_ptr().cast(), src.len(), cstream) })?;
        // SAFETY: event copy_done và cstream do ensure_copy_stream tạo.
        self.check(unsafe { (self.api.event_record)(self.copy_done as *mut c_void, cstream) })?;
        self.copies_pending.set(true);
        self.copy_inflight.set(self.copy_inflight.get() + 1);
        super::super::PIN_UP.fetch_add(1, Relaxed);
        Ok(())
    }

    unsafe fn pin_hosts(
        &mut self,
        blobs: &[&[u8]],
        limit: usize,
    ) -> Result<(usize, usize), GpuError> {
        const PIN_HEADROOM: usize = 1 << 30;
        const PIN_BACKOFF: usize = 256 << 20;
        self.bind()?;
        let mut bytes = 0usize;
        let mut done: Vec<(usize, usize)> = Vec::new();
        for blob in blobs {
            let at = blob.as_ptr() as usize;
            if blob.is_empty() || self.host_pins.contains_key(&at) {
                continue;
            }
            if bytes + blob.len() > limit {
                break;
            }
            // SAFETY: caller bảo đảm vùng nhớ sống và không đổi tới khi huỷ đăng ký.
            let code = unsafe { (self.api.host_register)(at as *mut c_void, blob.len(), 0) };
            if code != 0 {
                eprintln!(
                    "llmk: cuMemHostRegister từ chối ở {:.2} GiB (mã {code}), phần còn lại chép như cũ",
                    bytes as f64 / (1u64 << 30) as f64
                );
                break;
            }
            self.host_pins.insert(at, blob.len());
            done.push((at, blob.len()));
            bytes += blob.len();
        }
        while !done.is_empty() {
            let mut probe: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; chỉ thử cấp rồi trả ngay.
            if unsafe { (self.api.host_alloc)(&mut probe, PIN_HEADROOM) } == 0 {
                // SAFETY: probe vừa do host_alloc trả, chưa ai dùng.
                unsafe { (self.api.host_free)(probe) };
                break;
            }
            let mut back = 0usize;
            while back < PIN_BACKOFF {
                let Some((at, len)) = done.pop() else { break };
                // SAFETY: địa chỉ vừa đăng ký ở trên, chưa lệnh chép nào dùng.
                unsafe { (self.api.host_unregister)(at as *mut c_void) };
                self.host_pins.remove(&at);
                bytes -= len;
                back += len;
            }
        }
        Ok((done.len(), bytes))
    }

    fn unpin_hosts(&mut self) {
        if self.host_pins.is_empty() {
            return;
        }
        let _ = self.bind();
        let _ = self.copy_sync();
        for (at, _) in self.host_pins.drain() {
            // SAFETY: địa chỉ do `pin_hosts` đăng ký; không lệnh chép nào còn đọc nó.
            unsafe { (self.api.host_unregister)(at as *mut c_void) };
        }
    }

    fn ensure_copy_stream(&mut self) -> Result<(), GpuError> {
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

    fn copy_fence(&mut self, freeze: bool) -> Result<(), GpuError> {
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

    fn wait_copies(&self) -> Result<(), GpuError> {
        if !self.copies_pending.get() {
            return Ok(());
        }
        let end = self.copy_profile.as_ref().and_then(|p| p.begin(self));
        // SAFETY: event và stream do context này tạo.
        self.check(unsafe {
            (self.api.stream_wait_event)(
                self.stream as *mut c_void,
                self.copy_done as *mut c_void,
                0,
            )
        })?;
        if let Some((prof, event)) = end {
            prof.record(self, event);
        }
        self.copies_pending.set(false);
        Ok(())
    }

    fn copy_wait_note(&self) -> String {
        self.copy_profile
            .as_ref()
            .map_or_else(String::new, CopyProfile::take)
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
        // P1: expert Q4_K (1,77 MB) và Q6_K (2,04 MB) đi chung slot. Làm tròn lên bội 2 MiB để slot
        // đã cấp cho Q4_K không phải cấp lại (kèm `copy_sync`) khi gặp Q6_K.
        let bytes = bytes.next_multiple_of(2 << 20);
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

    fn download_staged(&mut self, src: u64, dst: &mut [u8]) -> Result<(), GpuError> {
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

    fn htod_async(&self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        if src.is_empty() {
            return Ok(());
        }
        let started = std::time::Instant::now();
        // SAFETY: caller giữ src tới khi lệnh chép xong (xem trên); dst thuộc context hiện tại.
        let run = self.check(unsafe {
            (self.api.htod_async)(
                dst,
                src.as_ptr().cast(),
                src.len(),
                self.stream as *mut c_void,
            )
        });
        super::super::call_note(1, started);
        run
    }

    fn htod_bytes(&self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        let mut off = 0;
        while off < src.len() {
            let (base, cap) = self.upload_arena()?;
            let left = src.len() - off;
            let mut used = self.up_used.get();
            if used > 0 && left > cap - used {
                self.stream_sync()?;
                super::super::UP_FULL.fetch_add(1, Relaxed);
                used = 0;
            }
            let n = left.min(cap - used);
            let started = std::time::Instant::now();
            // SAFETY: vùng đệm đủ `cap` byte, `used + n <= cap`; phần [used, cap) không còn
            // lệnh chép nào đang đọc (chỉ được dùng lại sau `stream_sync`).
            let stage = unsafe {
                let at = (base + used) as *mut u8;
                std::ptr::copy_nonoverlapping(src.as_ptr().add(off), at, n);
                std::slice::from_raw_parts(at, n)
            };
            super::super::UP_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            self.htod_async(dst + off as u64, stage)?;
            self.up_used
                .set((used + n).next_multiple_of(UPLOAD_ALIGN).min(cap));
            super::super::UP_BYTES.fetch_add(n as u64, Relaxed);
            off += n;
        }
        Ok(())
    }

    fn upload_arena(&self) -> Result<(usize, usize), GpuError> {
        if self.up_buf.get() == 0 {
            let bytes = self.up_want.get().max(UPLOAD_ALIGN);
            let ptr = Box::into_raw(vec![0u8; bytes].into_boxed_slice()) as *mut u8;
            self.up_buf.set(ptr as usize);
            self.up_cap.set(bytes);
            self.up_used.set(0);
        }
        Ok((self.up_buf.get(), self.up_cap.get()))
    }

    fn upload_arena_free(&self) {
        let (ptr, cap) = (self.up_buf.replace(0), self.up_cap.replace(0));
        self.up_used.set(0);
        if ptr != 0 {
            // SAFETY: `ptr`, `cap` do `Box::into_raw` trong `upload_arena` tạo và chưa trả.
            unsafe {
                drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                    ptr as *mut u8,
                    cap,
                )))
            };
        }
    }

    #[cfg(test)]
    fn set_upload_arena(&self, bytes: usize) -> Result<(), GpuError> {
        self.stream_sync()?;
        self.upload_arena_free();
        self.up_want.set(bytes);
        Ok(())
    }

    fn dtoh_bytes(&self, dst: &mut [u8], src: u64) -> Result<(), GpuError> {
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: dst đủ dài; src là bộ nhớ device, kernel trên stream đã sync.
        self.check(unsafe { (self.api.dtoh)(dst.as_mut_ptr().cast(), src, dst.len()) })
    }
}
