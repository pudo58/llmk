//! Vùng đệm ghim cho các lệnh chép lên cỡ trăm KB tới vài MB trong lô prefill (cổng DeltaNet, danh
//! sách vị trí attention, cặp expert nguội).
//!
//! `cuMemcpyHtoDAsync` từ RAM thường giữ host tới khi DMA chạy xong, tức là tới khi stream tính
//! tới lượt lệnh đó và bộ chép PCIe rảnh. Từ RAM ghim thì host xếp lệnh rồi đi tiếp, và kernel
//! `host_copy` đọc thẳng vùng đó nên card cũng không đợi hàng chép expert.

use super::*;
use llmk_consts::decoder::gpu::drv::mem::{BULK_BLOCK, BULK_BLOCKS};
use llmk_consts::decoder::gpu::kernel::K_HOST_COPY;
use std::cell::RefCell;

struct Block {
    host: usize,
    event: usize,
    /// Event đã ghi sau lệnh chép cuối của khối.
    pending: bool,
}

/// Vòng khối ghim. Khối đầy thì ghi event rồi sang khối kế; quay lại khối nào thì chỉ đợi event của
/// khối đó.
#[derive(Default)]
pub(crate) struct Bulk {
    blocks: RefCell<Vec<Block>>,
    at: Cell<usize>,
    used: Cell<usize>,
}

pub(crate) trait BulkOps {
    /// Như `htod_bytes`: caller được sửa `src` ngay khi hàm trả về, thứ tự trên stream tính giữ
    /// nguyên. Không đợi stream trừ khi mọi khối còn đang chờ DMA.
    fn htod_bulk(&self, dst: u64, src: &[u8]) -> Result<(), GpuError>;

    /// Kernel chép `bytes` byte (bội 4) từ `src` sang `dst`, một bên là RAM ghim; hai địa chỉ căn
    /// 16 byte. Khác `htod_async`, `dtoh_async`: không xếp hàng ở bộ chép PCIe, nơi các lệnh chép
    /// expert đang chờ. RAM ghim phải sống tới khi stream tính qua lệnh này.
    fn host_copy(&self, dst: u64, src: u64, bytes: usize) -> Result<(), GpuError>;

    /// Xếp lệnh đọc `bytes` byte từ `src` trên card về RAM ghim `host`: trong lô prefill bằng
    /// `host_copy` nếu căn đủ, ngoài ra bằng `dtoh_async`. Không đợi.
    fn read_back(&self, host: usize, src: u64, bytes: usize) -> Result<(), GpuError>;

    /// Đợi stream tính rồi đọc `dst.len()` byte từ `src` qua khối ghim.
    fn dtoh_bulk(&self, dst: &mut [u8], src: u64) -> Result<(), GpuError>;

    /// `n <= BULK_BLOCK` byte trống liền nhau, không DMA nào còn đọc.
    fn bulk_room(&self, n: usize) -> Result<usize, GpuError>;

    /// Trả mọi khối. Caller bảo đảm stream tính đã xong.
    fn bulk_free(&self);
}

impl BulkOps for Device {
    fn htod_bulk(&self, dst: u64, src: &[u8]) -> Result<(), GpuError> {
        for (i, part) in src.chunks(BULK_BLOCK).enumerate() {
            let stage = self.bulk_room(part.len())? as *mut u8;
            // SAFETY: `bulk_room` trả chừng ấy byte ghim không DMA nào đọc; hai vùng không chồng.
            let ready = unsafe {
                std::ptr::copy_nonoverlapping(part.as_ptr(), stage, part.len());
                std::slice::from_raw_parts(stage, part.len())
            };
            let dst = dst + (i * BULK_BLOCK) as u64;
            if dst.is_multiple_of(16) && part.len().is_multiple_of(4) {
                // `cuMemAllocHost` trả địa chỉ dùng chung cho host và card.
                self.host_copy(dst, ready.as_ptr() as u64, ready.len())?;
            } else {
                self.htod_async(dst, ready)?;
            }
        }
        Ok(())
    }

    fn read_back(&self, host: usize, src: u64, bytes: usize) -> Result<(), GpuError> {
        let direct = self.batch_tmp != 0 || self.relay_on();
        if direct && (host as u64 | src).is_multiple_of(16) && bytes.is_multiple_of(4) {
            return self.host_copy(host as u64, src, bytes);
        }
        self.tape_flush()?;
        // SAFETY: caller giữ `host` là RAM ghim đủ `bytes` byte tới khi lệnh chép xong.
        self.check(unsafe {
            (self.api.dtoh_async)(host as *mut c_void, src, bytes, self.stream as *mut c_void)
        })
    }

    fn dtoh_bulk(&self, dst: &mut [u8], src: u64) -> Result<(), GpuError> {
        for (i, part) in dst.chunks_mut(BULK_BLOCK).enumerate() {
            let stage = self.bulk_room(part.len())?;
            self.read_back(stage, src + (i * BULK_BLOCK) as u64, part.len())?;
            self.stream_sync()?;
            // SAFETY: lệnh đọc vừa xong; `bulk_room` trả chừng ấy byte ghim.
            unsafe {
                std::ptr::copy_nonoverlapping(stage as *const u8, part.as_mut_ptr(), part.len());
            }
        }
        Ok(())
    }

    fn host_copy(&self, dst: u64, src: u64, bytes: usize) -> Result<(), GpuError> {
        const BLOCK: u32 = 256;
        let mut from = src;
        let mut to = dst;
        let mut words = (bytes / 4) as u32;
        let mut args = [
            std::ptr::addr_of_mut!(from).cast::<c_void>(),
            std::ptr::addr_of_mut!(to).cast::<c_void>(),
            std::ptr::addr_of_mut!(words).cast::<c_void>(),
        ];
        let grid = words.div_ceil(4 * BLOCK);
        self.enqueue(self.kernels[K_HOST_COPY], grid, BLOCK, &mut args)
    }

    fn bulk_room(&self, n: usize) -> Result<usize, GpuError> {
        let bulk = &self.bulk;
        let mut blocks = bulk.blocks.borrow_mut();
        let mut used = bulk.used.get();
        if blocks.is_empty() || used + n > BULK_BLOCK {
            self.tape_flush()?;
            if let Some(full) = blocks.get_mut(bulk.at.get()) {
                // SAFETY: event và stream do context này tạo.
                self.check(unsafe {
                    (self.api.event_record)(full.event as *mut c_void, self.stream as *mut c_void)
                })?;
                full.pending = true;
                bulk.at.set((bulk.at.get() + 1) % BULK_BLOCKS);
            }
            used = 0;
            if let Some(next) = blocks.get_mut(bulk.at.get()) {
                if std::mem::take(&mut next.pending) {
                    // SAFETY: event đã ghi khi khối này đầy ở vòng trước.
                    self.check(unsafe { (self.api.event_sync)(next.event as *mut c_void) })?;
                }
            } else {
                let mut event: *mut c_void = std::ptr::null_mut();
                // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
                self.check(unsafe { (self.api.event_create)(&mut event, 2) })?;
                let mut host: *mut c_void = std::ptr::null_mut();
                // SAFETY: context current; cỡ khác 0.
                let code = unsafe { (self.api.host_alloc)(&mut host, BULK_BLOCK) };
                if code != 0 {
                    // SAFETY: event vừa tạo, chưa dùng.
                    unsafe { (self.api.event_destroy)(event) };
                    return Err(self.check(code).expect_err("mã khác 0"));
                }
                blocks.push(Block {
                    host: host as usize,
                    event: event as usize,
                    pending: false,
                });
            }
        }
        let host = blocks[bulk.at.get()].host + used;
        bulk.used.set((used + n).next_multiple_of(UPLOAD_ALIGN));
        Ok(host)
    }

    fn bulk_free(&self) {
        self.bulk.at.set(0);
        self.bulk.used.set(0);
        for block in self.bulk.blocks.take() {
            // SAFETY: khối và event do `bulk_room` tạo; không DMA nào còn đọc.
            unsafe {
                (self.api.host_free)(block.host as *mut c_void);
                (self.api.event_destroy)(block.event as *mut c_void);
            }
        }
    }
}
