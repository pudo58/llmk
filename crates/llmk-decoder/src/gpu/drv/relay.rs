//! Tiếp sức giữa card và CPU trong một token decode (`relay_out`, `relay_in` của `host.ptx`).
//!
//! Mọi lệnh của token được xếp trước. Sau router, card ghi kết quả router và `x` của lớp vào hộp
//! thư trong RAM ghim rồi tính phần expert trúng. Luồng CPU đọc hộp thư, tính expert trượt, ghi trả
//! và dựng cờ. Cuối MoE, card tự đợi cờ đó. Host không phải đợi rồi đánh thức card ở từng lớp.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering, fence};

use super::dense::attention_metadata;
use super::ops::*;
use super::{AttnRelay, Cell, Device, GpuError, f32_bytes};
use llmk_consts::decoder::gpu::drv::attn::DENSE_MAX;
use llmk_consts::decoder::gpu::drv::relay::{
    CELL_HEAD, CELL_ROW, CELL_ROWS, IN, IN_LATE, IN_Y, OUT_ROW, OUT_X, PICK_IN, PICK_IN_META,
    PICK_META, PICK_OUT, PICK_STRIDE, PICK_WORDS, RELAY_HIDDEN, RELAY_SPINS, STRIDE,
};
use llmk_consts::decoder::gpu::kernel::{K_RELAY_IN, K_RELAY_OUT};

/// Hộp thư của `Device`.
#[derive(Default)]
pub(crate) struct Relay {
    host: usize,
    layers: usize,
    /// Số hiệu token, cũng là giá trị cờ. 0 là chưa dùng.
    seq: u32,
    /// `[seq, lần trễ gần nhất]`, rồi phần của `relay_token`, trên card. Kernel đọc `seq` ở đây thay vì qua tham số, để lệnh của
    /// mọi token giống nhau (xem `tape.rs`).
    pub(super) cell: u64,
    /// Vị trí mà `relay_token` đã ghi cho từng token của lượt này.
    pos: Cell<[Option<usize>; CELL_ROWS]>,
    /// Token đang chạy có tiếp sức.
    on: Cell<bool>,
}

/// Các phần của ô trên card mà lệnh attention đọc.
#[derive(Clone, Copy)]
pub(crate) struct TokenCell {
    pub seq: u64,
    pub pos: u64,
    pub head: u64,
    pub table: u64,
}

/// Đầu host của hộp thư trong một token. Chỉ dùng tới hết token đó.
#[derive(Clone, Copy)]
pub(crate) struct RelayPort {
    host: usize,
    layers: usize,
    seq: u32,
    /// Hộp chép K/V của chuỗi dài, theo slot. Chỉ có `boxes` hộp đầu.
    fill: Option<super::FillBox>,
    boxes: usize,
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

    /// Hộp chép thêm K/V của slot, ghi trước `reply_pick`.
    pub(crate) fn fill_box(&self, slot: usize) -> Option<super::FillBox> {
        self.fill
            .filter(|_| slot < self.boxes)
            .map(|first| first.nth(slot))
    }

    /// Ô chọn khối của slot K/V `slot`, nằm sau các ô MoE.
    fn pick_slot(&self, slot: usize) -> usize {
        assert!(slot < self.layers, "slot ngoài hộp thư");
        self.host + self.layers * STRIDE + slot * PICK_STRIDE
    }

    /// Đợi card gửi `[khoá mới | query]` của indexer. `None` khi `stop` được đặt trước.
    pub(crate) fn wait_pick(&self, slot: usize, stop: &AtomicBool) -> Option<&[f32]> {
        let at = self.pick_slot(slot);
        // SAFETY: như `wait`.
        while unsafe { std::ptr::read_volatile(at as *const u32) } != self.seq {
            if stop.load(Ordering::Relaxed) {
                return None;
            }
            std::hint::spin_loop();
        }
        fence(Ordering::Acquire);
        // SAFETY: như `wait`: card ghi xong đoạn này trước khi dựng cờ.
        Some(unsafe { std::slice::from_raw_parts((at + PICK_OUT) as *const f32, PICK_WORDS) })
    }

    /// Trả các vị trí được chọn cho token đứng sau `have` vị trí. Danh sách không hợp lệ thì trả
    /// header rỗng để card không đợi, và báo lỗi.
    pub(crate) fn reply_pick(
        &self,
        slot: usize,
        have: usize,
        positions: Vec<u32>,
    ) -> Result<(), String> {
        let at = self.pick_slot(slot);
        let mut meta = Vec::with_capacity(PICK_META);
        let mut run = if positions.is_empty() {
            Err(llmk_env::tr!(
                "thiếu vị trí attention sparse",
                "missing sparse attention positions"
            )
            .to_string())
        } else {
            let made = attention_metadata(&mut meta, have, &[positions]);
            made.map(|_| ()).map_err(|err| err.msg)
        };
        if run.is_ok() && meta.len() > PICK_META {
            run = Err(llmk_env::tr!(
                "quá nhiều vị trí attention sparse",
                "too many sparse attention positions"
            )
            .into());
        }
        if run.is_err() {
            meta.clear();
            meta.resize(4, 0.);
        }
        // SAFETY: ô nằm trong buffer ghim đủ `PICK_META` từ; card chỉ đọc sau khi thấy cờ.
        unsafe {
            std::ptr::copy_nonoverlapping(
                meta.as_ptr(),
                (at + PICK_IN_META) as *mut f32,
                meta.len(),
            );
            fence(Ordering::Release);
            std::ptr::write_volatile((at + PICK_IN) as *mut u32, self.seq);
        }
        run
    }

    /// Card đã bỏ cuộc ở lớp nào đó vì host trả lời quá chậm. Đọc sau lần đợi cuối token.
    pub(crate) fn late(&self) -> bool {
        // SAFETY: như `wait`; stream đã đợi xong.
        let late = |at: usize| unsafe { std::ptr::read_volatile(at as *const u32) } == self.seq;
        (0..self.layers)
            .any(|i| late(self.slot(i) + IN_LATE) || late(self.pick_slot(i) + PICK_IN + 4))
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

    /// Ghi vị trí và bảng RoPE của token thứ `t` trong lượt lên card, một lần mỗi lượt. `have`: số
    /// vị trí đứng trước token đó.
    fn relay_token(&self, t: usize, have: usize, table: &[f32]) -> Result<TokenCell, GpuError>;

    /// Ô chọn khối của slot K/V: chiều card ghi (`out`) hoặc chiều host ghi.
    fn relay_pick(&self, slot: usize, out: bool) -> Result<u64, GpuError>;

    /// Trả buffer. Caller đã đợi stream.
    fn relay_free(&mut self);
}

impl Device {
    fn relay_slot(&self, row: u64) -> Result<u64, GpuError> {
        let layer = self
            .flow_index(row)
            .filter(|&layer| layer < self.relay.layers)
            .ok_or_else(|| {
                GpuError::msg(llmk_env::tr!(
                    "lớp ngoài hộp thư",
                    "layer outside the mailbox"
                ))
            })?;
        Ok((self.relay.host + layer * STRIDE) as u64)
    }
}

impl RelayOps for Device {
    fn relay_open(&mut self, layers: usize) -> Result<RelayPort, GpuError> {
        if layers > self.relay.layers {
            self.bind()?;
            self.stream_sync()?;
            self.relay_free();
            self.relay.cell = self.alloc(CELL_HEAD + CELL_ROWS * CELL_ROW)?;
            let bytes = layers * (STRIDE + PICK_STRIDE);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; cỡ khác 0.
            self.check(unsafe { (self.api.host_alloc)(&mut ptr, bytes) })?;
            // SAFETY: vừa cấp đủ `bytes` byte. Cờ 0 không trùng số hiệu token nào.
            unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes) };
            self.relay.host = ptr as usize;
            self.relay.layers = layers;
        }
        self.relay.seq = self.relay.seq.wrapping_add(1).max(1);
        let mut cell = [0u8; 16];
        cell[..4].copy_from_slice(&self.relay.seq.to_le_bytes());
        self.bind()?;
        self.htod_bytes(self.relay.cell, &cell)?;
        self.relay.on.set(true);
        self.relay.pos.set([None; CELL_ROWS]);
        self.tape_run(true)?;
        Ok(RelayPort {
            host: self.relay.host,
            layers: self.relay.layers,
            seq: self.relay.seq,
            fill: self.long_box(0),
            boxes: self.long_ptrs().count() - 1,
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
        let mut args = args![slot, row, x, cell];
        self.enqueue(self.kernels[K_RELAY_OUT], 1, 512, &mut args)
    }

    fn relay_in(&self, mut row: u64, mut y: u64) -> Result<(), GpuError> {
        let mut slot = self.relay_slot(row)? + IN as u64;
        let mut cell = self.relay.cell;
        let mut limit = RELAY_SPINS;
        let mut args = args![slot, row, y, cell, limit];
        self.enqueue(self.kernels[K_RELAY_IN], 1, 512, &mut args)?;
        self.submit()
    }

    fn relay_token(&self, t: usize, have: usize, table: &[f32]) -> Result<TokenCell, GpuError> {
        let at = self.relay.cell + (CELL_HEAD + t * CELL_ROW) as u64;
        let cell = TokenCell {
            seq: self.relay.cell,
            pos: at,
            head: at + 16,
            table: at + 32,
        };
        if self.relay.cell == 0 || !self.relay_on() || table.len() > 256 || t >= CELL_ROWS {
            return Err(GpuError::msg(llmk_env::tr!(
                "chưa bật tiếp sức",
                "relay is not enabled"
            )));
        }
        let mut written = self.relay.pos.get();
        if written[t] != Some(have) {
            let mut bytes = [0u8; CELL_ROW];
            bytes[..4].copy_from_slice(&(have as u32).to_le_bytes());
            // Chỉ lớp nhìn mọi vị trí mới đọc header. Chuỗi dài hơn mức lõi chịu được thì mọi lớp đều chọn khối.
            if have < DENSE_MAX {
                bytes[16..32].copy_from_slice(&AttnRelay::head(have)?);
            }
            bytes[32..32 + table.len() * 4].copy_from_slice(f32_bytes(table));
            self.htod_bytes(cell.pos, &bytes)?;
            written[t] = Some(have);
            self.relay.pos.set(written);
        }
        Ok(cell)
    }

    fn relay_pick(&self, slot: usize, out: bool) -> Result<u64, GpuError> {
        if slot >= self.relay.layers {
            return Err(GpuError::msg(llmk_env::tr!(
                "slot ngoài hộp thư",
                "slot outside the mailbox"
            )));
        }
        let at = self.relay.host + self.relay.layers * STRIDE + slot * PICK_STRIDE;
        Ok((at + if out { 0 } else { PICK_IN }) as u64)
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
