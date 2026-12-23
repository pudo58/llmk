//! Tiếp sức giữa card và CPU trong một token decode (`relay_out`, `relay_in` của `host.ptx`).
//!
//! Mọi lệnh của token được xếp trước. Sau router, card ghi kết quả router và `x` của lớp vào hộp
//! thư trong RAM ghim rồi tính phần expert trúng. Luồng CPU đọc hộp thư, tính expert trượt, ghi trả
//! và dựng cờ. Cuối MoE, card tự đợi cờ đó. Host không phải đợi rồi đánh thức card ở từng lớp.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering, fence};

use super::ops::*;
use super::{Cell, Device, GpuError};
use llmk_consts::decoder::gpu::drv::relay::{
    IN, IN_LATE, IN_Y, OUT_ROW, OUT_X, RELAY_HIDDEN, RELAY_SPINS, STRIDE,
};
use llmk_consts::decoder::gpu::kernel::{K_RELAY_IN, K_RELAY_OUT};

/// Hộp thư của `Device`.
#[derive(Default)]
pub(crate) struct Relay {
    host: usize,
    layers: usize,
    /// Số hiệu token, cũng là giá trị cờ. 0 là chưa dùng.
    seq: u32,
    /// `[seq, lần trễ gần nhất]` trên card. Kernel đọc `seq` ở đây thay vì qua tham số, để lệnh của
    /// mọi token giống nhau (xem `tape.rs`).
    cell: u64,
    /// Token đang chạy có tiếp sức.
    on: Cell<bool>,
}

/// Đầu host của hộp thư trong một token. Chỉ dùng tới hết token đó.
#[derive(Clone, Copy)]
pub(crate) struct RelayPort {
    host: usize,
    layers: usize,
    seq: u32,
}

impl RelayPort {
    fn slot(&self, layer: usize) -> usize {
        assert!(layer < self.layers, "lớp ngoài hộp thư");
        self.host + layer * STRIDE
    }

    /// Đợi card ghi `layer`: 25 từ router và `x`. `None` khi `stop` được đặt trước.
    pub(crate) fn wait(&self, layer: usize, stop: &AtomicBool) -> Option<([u32; 25], &[f32])> {
        let at = self.slot(layer);
        // SAFETY: ô nằm trong buffer ghim của `Device`, căn 4 byte; card là bên ghi duy nhất.
        while unsafe { std::ptr::read_volatile(at as *const u32) } != self.seq {
            if stop.load(Ordering::Relaxed) {
                return None;
            }
            std::hint::spin_loop();
        }
        fence(Ordering::Acquire);
        // SAFETY: card ghi xong hai đoạn này trước khi dựng cờ, và không ghi lại trong token này.
        Some(unsafe {
            (
                std::ptr::read_volatile((at + OUT_ROW) as *const [u32; 25]),
                std::slice::from_raw_parts((at + OUT_X) as *const f32, RELAY_HIDDEN),
            )
        })
    }

    /// Trả phần CPU của `layer` cho card.
    pub(crate) fn reply(&self, layer: usize, y: &[f32]) {
        let at = self.slot(layer);
        assert_eq!(y.len(), RELAY_HIDDEN);
        // SAFETY: ô nằm trong buffer ghim; card chỉ đọc `y` sau khi thấy cờ.
        unsafe {
            std::ptr::copy_nonoverlapping(y.as_ptr(), (at + IN_Y) as *mut f32, y.len());
            fence(Ordering::Release);
            std::ptr::write_volatile((at + IN) as *mut u32, self.seq);
        }
    }

    /// Card đã bỏ cuộc ở lớp nào đó vì host trả lời quá chậm. Đọc sau lần đợi cuối token.
    pub(crate) fn late(&self) -> bool {
        (0..self.layers).any(|layer| {
            // SAFETY: như `wait`; stream đã đợi xong.
            let late =
                unsafe { std::ptr::read_volatile((self.slot(layer) + IN_LATE) as *const u32) };
            late == self.seq
        })
    }
}

pub(crate) trait RelayOps {
    /// Đầu token: đủ hộp thư cho `layers` lớp, bật tiếp sức cho các lần `moe_gpu` có hàng router.
    fn relay_open(&mut self, layers: usize) -> Result<RelayPort, GpuError>;

    fn relay_close(&self);

    fn relay_on(&self) -> bool;

    /// Sau `moe_route`: ghi hàng router `row` và `x` vào hộp thư của lớp có hàng đó.
    fn relay_out(&self, row: u64, x: u64) -> Result<(), GpuError>;

    /// Sau khi trộn: đợi phần CPU của lớp (nếu có expert trượt) rồi cộng vào `y`.
    fn relay_in(&self, row: u64, y: u64) -> Result<(), GpuError>;

    /// Trả buffer. Caller đã đợi stream.
    fn relay_free(&mut self);
}

impl Device {
    fn relay_slot(&self, row: u64) -> Result<u64, GpuError> {
        let layer = self
            .flow_index(row)
            .filter(|&layer| layer < self.relay.layers)
            .ok_or_else(|| GpuError::msg("lớp ngoài hộp thư"))?;
        Ok((self.relay.host + layer * STRIDE) as u64)
    }
}

impl RelayOps for Device {
    fn relay_open(&mut self, layers: usize) -> Result<RelayPort, GpuError> {
        if layers > self.relay.layers {
            self.bind()?;
            self.stream_sync()?;
            self.relay_free();
            self.relay.cell = self.alloc(16)?;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; cỡ khác 0.
            self.check(unsafe { (self.api.host_alloc)(&mut ptr, layers * STRIDE) })?;
            // SAFETY: vừa cấp đủ `layers * STRIDE` byte. Cờ 0 không trùng số hiệu token nào.
            unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, layers * STRIDE) };
            self.relay.host = ptr as usize;
            self.relay.layers = layers;
        }
        self.relay.seq = self.relay.seq.wrapping_add(1).max(1);
        let mut cell = [0u8; 16];
        cell[..4].copy_from_slice(&self.relay.seq.to_le_bytes());
        self.bind()?;
        self.htod_bytes(self.relay.cell, &cell)?;
        self.relay.on.set(true);
        self.tape_run(true)?;
        Ok(RelayPort {
            host: self.relay.host,
            layers,
            seq: self.relay.seq,
        })
    }

    fn relay_close(&self) {
        // Lỗi khi giao nốt đoạn cuối lộ ra ở lần đợi kế.
        let _ = self.tape_run(false);
        self.relay.on.set(false);
    }

    fn relay_on(&self) -> bool {
        self.relay.on.get()
    }

    fn relay_out(&self, mut row: u64, mut x: u64) -> Result<(), GpuError> {
        let mut slot = self.relay_slot(row)?;
        let mut cell = self.relay.cell;
        let mut args = [
            std::ptr::addr_of_mut!(slot).cast::<c_void>(),
            std::ptr::addr_of_mut!(row).cast::<c_void>(),
            std::ptr::addr_of_mut!(x).cast::<c_void>(),
            std::ptr::addr_of_mut!(cell).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_RELAY_OUT], 1, 512, &mut args)
    }

    fn relay_in(&self, mut row: u64, mut y: u64) -> Result<(), GpuError> {
        let mut slot = self.relay_slot(row)? + IN as u64;
        let mut cell = self.relay.cell;
        let mut limit = RELAY_SPINS;
        let mut args = [
            std::ptr::addr_of_mut!(slot).cast::<c_void>(),
            std::ptr::addr_of_mut!(row).cast::<c_void>(),
            std::ptr::addr_of_mut!(y).cast::<c_void>(),
            std::ptr::addr_of_mut!(cell).cast::<c_void>(),
            std::ptr::addr_of_mut!(limit).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_RELAY_IN], 1, 512, &mut args)?;
        self.submit()
    }

    fn relay_free(&mut self) {
        let old = std::mem::take(&mut self.relay);
        self.relay.seq = old.seq;
        self.free_ptr(old.cell);
        if old.host != 0 {
            // SAFETY: buffer do `relay_open` cấp; caller đã đợi stream.
            unsafe { (self.api.host_free)(old.host as *mut c_void) };
        }
    }
}
