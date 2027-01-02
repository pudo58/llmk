//! Bộ nhớ device và host ghim: cấp phát, chép lên/xuống, stream copy riêng cho expert.

use super::*;

mod budget;
pub(super) use budget::fix_budget;
mod copy_profile;
pub(super) use copy_profile::CopyProfile;
mod copy;
pub(crate) use copy::CopyOps;
mod bulk;
pub(crate) use bulk::{Bulk, BulkOps};
mod pins;
pub(crate) use pins::{HostPins, PinOps};
mod prefetch;
pub(crate) use prefetch::{PrefetchOps, Prefetcher, PrewarmOps};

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
    /// Tổng `charge` của các vùng đang giữ. Bằng `bytes` khi ngân sách không cố định.
    pub(crate) charged: usize,
    pub(crate) peak: usize,
    pub(crate) allocs: u64,
    pub(crate) frees: u64,
    /// `LLMK_GPU_VRAM_LIMIT` tính theo byte. 0 là không giới hạn.
    pub(crate) limit: usize,
    /// Đang nhường VRAM: llmk chỉ nên giữ chừng này byte. Chỉ làm `mem_info` báo hết chỗ sớm, để cache
    /// expert không lớn lại; vùng tạm bắt buộc phải có vẫn cấp được. 0 là không nhường.
    pub(crate) share: usize,
    /// Tổng VRAM của card khi `LLMK_DETERMINISTIC` giữ `limit` làm ngân sách cố định. 0 là tắt.
    pub(crate) fixed: u64,
}

impl Ledger {
    /// Địa chỉ gốc của mọi vùng chưa trả.
    pub(crate) fn bases(&self) -> Vec<u64> {
        self.live.keys().copied().collect()
    }

    pub(crate) fn size_of(&self, ptr: u64) -> usize {
        self.live.get(&ptr).copied().unwrap_or(0)
    }

    fn take(&mut self, ptr: u64, bytes: usize) {
        self.live.insert(ptr, bytes);
        self.bytes += bytes;
        self.charged += self.charge(bytes);
        self.peak = self.peak.max(self.bytes);
        self.allocs += 1;
    }

    fn give(&mut self, ptr: u64) {
        if let Some(bytes) = self.live.remove(&ptr) {
            self.bytes -= bytes;
            self.charged -= self.charge(bytes);
            self.frees += 1;
        }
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

/// Cấp phát, arena và vùng tạm trên card.
pub(crate) trait MemOps {
    fn alloc(&mut self, bytes: usize) -> Result<u64, GpuError>;

    fn free_ptr(&mut self, ptr: u64);

    /// R8: như `free_ptr` nhưng báo lỗi driver, và Ledger chỉ trừ sau khi driver đã trả. Dùng ở
    /// đường thu hồi VRAM, nơi caller dựa vào kết quả để quyết định thử cấp lại.
    fn try_free_ptr(&mut self, ptr: u64) -> Result<(), GpuError>;

    fn reserve(&mut self, x_bytes: usize, y_bytes: usize) -> Result<(), GpuError>;

    #[cfg(test)]
    fn read_device(&mut self, src: u64, dst: &mut [u8]) -> Result<(), GpuError>;

    /// Đợi stream rồi đọc `y.len()` f32 từ `src` về host.
    fn finish_into(&mut self, src: u64, y: &mut [f32]) -> Result<(), GpuError>;

    /// Ghi residual HC lên card (đầu token, hoặc sau PLE trên host). Không đợi.
    fn res_write(&mut self, data: &[f32]) -> Result<(), GpuError>;

    /// Prefill theo lô: đổi buffer residual đang dùng sang `ptr` (`cap` byte), trả buffer cũ.
    /// Combine đang treo chạy trên buffer cũ trước khi đổi.
    fn res_swap(&mut self, ptr: u64, cap: usize) -> Result<(u64, usize), GpuError>;

    /// Chép `bytes` byte giữa hai vùng device trên stream tính. Không đợi.
    fn dtod(&mut self, dst: u64, src: u64, bytes: usize) -> Result<(), GpuError>;

    /// Đợi stream rồi đọc residual HC về host.
    fn res_read(&mut self, out: &mut [f32]) -> Result<(), GpuError>;

    fn mem_snapshot(&mut self) -> DeviceMem;

    fn alloc_zero(&mut self, bytes: usize) -> Result<u64, GpuError>;

    fn at(&self, floats: usize) -> u64;

    fn memset_zero(&self, ptr: u64, bytes: usize) -> Result<(), GpuError>;

    fn grow_x(&mut self, need: usize) -> Result<(), GpuError>;

    fn grow_y(&mut self, need: usize) -> Result<(), GpuError>;

    #[cfg(test)]
    fn grow_w(&mut self, need: usize) -> Result<(), GpuError>;

    fn grow_scratch(&mut self, need: usize) -> Result<(), GpuError>;
}

impl MemOps for Device {
    fn alloc(&mut self, bytes: usize) -> Result<u64, GpuError> {
        self.bind()?;
        if bytes == 0 {
            return Err(GpuError::msg(llmk_env::tr!(
                "cấp phát 0 byte",
                "allocation of 0 bytes"
            )));
        }
        let m = &self.mem;
        if m.limit != 0 && m.charge(bytes) > m.room() {
            // Cùng mã lỗi với driver để mọi đường thiếu VRAM xử lý như thật.
            return Err(GpuError::cuda(
                CUDA_OOM,
                llmk_env::text!(
                    "vượt LLMK_GPU_VRAM_LIMIT ({} MiB)",
                    "exceeds LLMK_GPU_VRAM_LIMIT ({} MiB)",
                    m.limit >> 20
                ),
            ));
        }
        let mut ptr = 0u64;
        // SAFETY: context current, bytes > 0.
        self.check(unsafe { (self.api.alloc)(&mut ptr, bytes) })
            .map_err(|err| self.mem.alloc_error(err, bytes))?;
        self.mem.take(ptr, bytes);
        Ok(ptr)
    }

    fn free_ptr(&mut self, ptr: u64) {
        if ptr == 0 {
            return;
        }
        self.mem.give(ptr);
        let _ = self.bind();
        let _ = self.tape_flush();
        // SAFETY: ptr do cuMemAlloc của context này trả, hoặc 0 đã loại.
        unsafe { (self.api.free)(ptr) };
    }

    fn try_free_ptr(&mut self, ptr: u64) -> Result<(), GpuError> {
        if ptr == 0 {
            return Ok(());
        }
        self.bind()?;
        self.tape_flush()?;
        // SAFETY: ptr do cuMemAlloc của context này trả, hoặc 0 đã loại.
        self.check(unsafe { (self.api.free)(ptr) })?;
        self.mem.give(ptr);
        Ok(())
    }

    fn reserve(&mut self, x_bytes: usize, y_bytes: usize) -> Result<(), GpuError> {
        if x_bytes > 0 {
            self.grow_x(x_bytes)?;
        }
        if y_bytes > 0 {
            self.grow_y(y_bytes)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn read_device(&mut self, src: u64, dst: &mut [u8]) -> Result<(), GpuError> {
        self.bind()?;
        // SAFETY: dst đủ dài; src là bộ nhớ device của context này.
        self.check(unsafe { (self.api.dtoh)(dst.as_mut_ptr().cast(), src, dst.len()) })
    }

    fn finish_into(&mut self, src: u64, y: &mut [f32]) -> Result<(), GpuError> {
        self.bind()?;
        self.stream_sync()?;
        self.dtoh_bytes(f32_bytes_mut(y), src)
    }

    fn res_write(&mut self, data: &[f32]) -> Result<(), GpuError> {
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

    fn res_swap(&mut self, ptr: u64, cap: usize) -> Result<(u64, usize), GpuError> {
        self.bind()?;
        let old = (self.res, self.res_cap);
        self.res = ptr;
        self.res_cap = cap;
        Ok(old)
    }

    fn dtod(&mut self, dst: u64, src: u64, bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        if bytes == 0 || self.tape_copy(dst, src, bytes) {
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

    fn res_read(&mut self, out: &mut [f32]) -> Result<(), GpuError> {
        if out.len().saturating_mul(4) > self.res_cap {
            return Err(GpuError::msg(llmk_env::tr!(
                "residual trên card chưa có",
                "residual on the card is not available yet"
            )));
        }
        self.bind()?;
        self.stream_sync()?;
        self.dtoh_bytes(f32_bytes_mut(out), self.res)
    }

    fn mem_snapshot(&mut self) -> DeviceMem {
        let size = |ptr: u64| self.mem.size_of(ptr);
        let sequence = self
            .attn_kv
            .iter()
            .map(|&(ptr, _, _)| size(ptr))
            .sum::<usize>()
            + size(self.res_own)
            + self.long_ptrs().map(size).sum::<usize>();
        let scratch = [
            self.x,
            self.y,
            self.scratch,
            self.hcb,
            self.comb,
            self.batch_tmp,
            self.rows_tmp.0,
            self.mma,
            self.flow.rows,
            self.flow_one(),
            self.rope.0,
            self.relay.cell,
        ]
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
            graphs: self.tape_stats().0,
        }
    }

    fn alloc_zero(&mut self, bytes: usize) -> Result<u64, GpuError> {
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

    fn memset_zero(&self, ptr: u64, bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        self.tape_flush()?;
        // SAFETY: ptr vừa alloc trong context này. Lệnh nằm trên stream tính,
        // trước kernel đọc cùng vùng nhớ.
        self.check(unsafe { (self.api.memset_async)(ptr, 0, bytes, self.stream as *mut c_void) })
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
}
