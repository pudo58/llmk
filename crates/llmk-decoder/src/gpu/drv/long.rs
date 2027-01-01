//! K/V của chuỗi rất dài trên card (`exp/long.rs`): vùng nhỏ của từng lớp khi viết, vùng tạm dùng chung khi
//! đọc theo lô, và kernel bung hàng 8 bit từ RAM ghim (`long.ptx`).

use std::ffi::c_void;

use super::ops::*;
use super::{Device, GpuError};
use llmk_consts::decoder::exp::long::{FILL, KV_HEADS, KV_ROW, POOL};
use llmk_consts::decoder::gpu::drv::long::{KV_BYTES, LOAD_ROWS, STAGE_STEP};
use llmk_consts::decoder::gpu::kernel::K_KV_FILL;

/// Một hàng K/V 8 bit và hệ số của bốn head.
pub(crate) type PackedRow<'a> = (&'a [i8], &'a [f32]);

/// Các hàng `0..count` của một lớp trong RAM.
#[derive(Clone, Copy)]
pub(crate) struct PackedRows<'a> {
    pub count: usize,
    pub row: &'a (dyn Fn(usize) -> PackedRow<'a> + Sync),
}

#[derive(Default)]
pub(crate) struct LongCard {
    /// Vùng `POOL` hàng của từng lớp attention.
    pools: Vec<u64>,
    /// Hộp `FILL` hàng của từng lớp, trong RAM ghim.
    boxes: usize,
    /// Vùng tạm chứa trọn K/V của lớp đang đọc theo lô, và số hàng của nó.
    stage: (u64, usize),
    /// Lớp đang chạy lấy K/V từ đây: `attn_kv` của nó tạm trỏ vào vùng của lớp.
    on: bool,
    era: u64,
}

/// Byte của một hộp `rows` hàng.
const fn box_bytes(rows: usize) -> usize {
    16 + rows * (4 + 4 * KV_HEADS + KV_ROW)
}

/// Đầu host của hộp chép thêm của một lớp. Chỉ ghi khi card không đọc hộp đó.
#[derive(Clone, Copy)]
pub(crate) struct FillBox {
    at: usize,
    cap: usize,
}

impl FillBox {
    /// Hộp thứ `i` kể từ hộp này.
    pub(super) fn nth(&self, i: usize) -> Self {
        Self {
            at: self.at + i * box_bytes(self.cap).next_multiple_of(4096),
            cap: self.cap,
        }
    }

    /// Ghi `rows` (hàng nguồn, ô đích) vào hộp.
    pub(crate) fn write<'a>(
        &self,
        rows: &[(u32, u32)],
        row: impl Fn(usize) -> PackedRow<'a>,
    ) -> Result<(), String> {
        if rows.len() > self.cap {
            return Err(llmk_env::text!(
                "chép {} hàng, hộp chỉ chứa {}",
                "copying {} rows, but the box only holds {}",
                rows.len(),
                self.cap
            ));
        }
        let at = self.at as *mut u8;
        let (scales, data) = (16 + 4 * self.cap, 16 + 20 * self.cap);
        for (i, &(from, to)) in rows.iter().enumerate() {
            let (bytes, scale) = row(from as usize);
            assert_eq!((bytes.len(), scale.len()), (KV_ROW, KV_HEADS));
            // SAFETY: `i < cap` nên ba đích nằm trong hộp `box_bytes(cap)` byte; hộp căn 16 byte, và card không
            // đọc nó trong lúc này (xem `FillBox`).
            unsafe {
                at.add(16 + 4 * i).cast::<u32>().write(to);
                let scale_at = at.add(scales + 16 * i).cast::<f32>();
                std::ptr::copy_nonoverlapping(scale.as_ptr(), scale_at, KV_HEADS);
                let data_at = at.add(data + KV_ROW * i).cast::<i8>();
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), data_at, KV_ROW);
            }
        }
        // SAFETY: đầu hộp. Card chỉ đọc sau khi thấy cờ của hộp thư, hoặc sau lệnh xếp kế.
        unsafe { at.cast::<u32>().write_volatile(rows.len() as u32) };
        Ok(())
    }
}

pub(crate) trait LongOps {
    /// Cấp vùng của `slots` lớp nếu chưa có, và trả K/V dạng thường của chuỗi ngắn chạy trước đó. Lỗi giữa
    /// chừng thì trả hết.
    fn long_open(&mut self, slots: usize) -> Result<(), GpuError>;

    /// Số byte còn phải cấp để có vùng của `slots` lớp và vùng tạm `rows` hàng.
    fn long_short(&self, slots: usize, rows: usize) -> usize;

    /// Lứa dữ liệu trong các vùng: đổi khi chuỗi khác vào card.
    fn long_era(&self) -> u64;

    fn long_forget(&mut self);

    /// Hộp chép thêm của lớp `slot`.
    fn long_box(&self, slot: usize) -> Option<FillBox>;

    /// Lớp `slot` sắp chạy một token: K/V của nó ở vùng nhỏ, hàng mới ghi vào ô `put`.
    fn long_enter(&mut self, slot: usize, put: usize) -> Result<(), GpuError>;

    /// Đủ chỗ cho `rows` hàng của một lớp đọc theo lô.
    fn long_stage(&mut self, rows: usize) -> Result<(), GpuError>;

    fn long_stage_free(&mut self) -> Result<(), GpuError>;

    /// Bung `rows` lên vùng tạm rồi cho lớp `slot` dùng nó.
    fn long_load(&mut self, slot: usize, rows: PackedRows<'_>) -> Result<(), GpuError>;

    /// Lớp `slot` xong: `attn_kv` không trỏ vào vùng dùng chung nữa.
    fn long_leave(&mut self, slot: usize);

    /// Đang chạy một lớp lấy K/V từ vùng nhỏ.
    fn long_on(&self) -> bool;

    /// Xếp kernel chép thêm từ hộp của lớp `slot` vào `k`, `v`.
    fn long_fill(&self, slot: usize, k: u64, v: u64) -> Result<(), GpuError>;

    fn long_ptrs(&self) -> impl Iterator<Item = u64>;

    /// Trả mọi vùng. Caller đã đợi stream.
    fn long_free(&mut self);
}

impl Device {
    fn fill(&self, from: usize, k: u64, v: u64, cap: usize, rows: usize) -> Result<(), GpuError> {
        let (mut from, mut k, mut v, mut cap) = (from as u64, k, v, cap as u32);
        let mut args = args![from, k, v, cap];
        self.enqueue(self.kernels[K_KV_FILL], rows as u32, 256, &mut args)
    }
}

impl LongOps for Device {
    fn long_open(&mut self, slots: usize) -> Result<(), GpuError> {
        self.unpoint();
        let open = self.long.pools.len() == slots;
        if open && self.attn_kv.iter().all(|kv| kv.0 == 0) {
            return Ok(());
        }
        self.bind()?;
        self.stream_sync()?;
        while let Some(&(ptr, _, _)) = self.attn_kv.last() {
            self.try_free_ptr(ptr)?;
            self.attn_kv.pop();
        }
        if open {
            return Ok(());
        }
        self.long_free();
        for _ in 0..slots {
            match self.alloc(POOL * KV_BYTES) {
                Ok(ptr) => self.long.pools.push(ptr),
                Err(err) => {
                    self.long_free();
                    return Err(err);
                }
            }
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let bytes = slots * box_bytes(FILL).next_multiple_of(4096);
        // SAFETY: context current; cỡ khác 0.
        let run = self.check(unsafe { (self.api.host_alloc)(&mut ptr, bytes) });
        if let Err(err) = run {
            self.long_free();
            return Err(err);
        }
        // SAFETY: vừa cấp đủ `bytes` byte.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, bytes) };
        self.long.boxes = ptr as usize;
        Ok(())
    }

    fn long_short(&self, slots: usize, rows: usize) -> usize {
        let pools = slots.saturating_sub(self.long.pools.len()) * POOL;
        let stage = if self.long.stage.1 < rows {
            rows.next_multiple_of(STAGE_STEP)
        } else {
            0
        };
        (pools + stage) * KV_BYTES
    }

    fn long_era(&self) -> u64 {
        self.long.era
    }

    fn long_forget(&mut self) {
        self.unpoint();
        self.long.era += 1;
    }

    fn long_box(&self, slot: usize) -> Option<FillBox> {
        (slot < self.long.pools.len()).then(|| FillBox {
            at: self.long.boxes + slot * box_bytes(FILL).next_multiple_of(4096),
            cap: FILL,
        })
    }

    fn long_enter(&mut self, slot: usize, put: usize) -> Result<(), GpuError> {
        let Some(&pool) = self.long.pools.get(slot) else {
            return Err(GpuError::msg(llmk_env::tr!(
                "chưa cấp vùng K/V của chuỗi dài",
                "long-sequence K/V region is not allocated"
            )));
        };
        self.point(slot, (pool, POOL, put));
        self.long.on = true;
        Ok(())
    }

    fn long_stage(&mut self, rows: usize) -> Result<(), GpuError> {
        if self.long.stage.1 >= rows {
            return Ok(());
        }
        self.long_stage_free()?;
        let cap = rows.next_multiple_of(STAGE_STEP);
        self.long.stage = (self.alloc(cap * KV_BYTES)?, cap);
        Ok(())
    }

    fn long_stage_free(&mut self) -> Result<(), GpuError> {
        if self.long.stage.0 != 0 {
            self.unpoint();
            self.bind()?;
            self.stream_sync()?;
            self.try_free_ptr(self.long.stage.0)?;
            self.long.stage = (0, 0);
            self.scan_free();
        }
        Ok(())
    }

    fn long_load(&mut self, slot: usize, rows: PackedRows<'_>) -> Result<(), GpuError> {
        let (k, cap) = self.long.stage;
        if rows.count > cap {
            return Err(GpuError::msg(llmk_env::tr!(
                "vùng tạm K/V quá nhỏ",
                "K/V temporary buffer is too small"
            )));
        }
        self.bind()?;
        let v = k + (cap * KV_BYTES / 2) as u64;
        for start in (0..rows.count).step_by(LOAD_ROWS) {
            let n = LOAD_ROWS.min(rows.count - start);
            let at = self.bulk_room(box_bytes(LOAD_ROWS))?;
            // SAFETY: `bulk_room` trả chừng ấy byte ghim không DMA nào đọc, căn 16 byte.
            let to = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, box_bytes(LOAD_ROWS)) };
            let (head, rest) = to.split_at_mut(16);
            head[..4].copy_from_slice(&(n as u32).to_le_bytes());
            let (slots, rest) = rest.split_at_mut(4 * LOAD_ROWS);
            for (i, slot) in slots.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *slot = ((start + i) as u32).to_le_bytes();
            }
            let (scales, data) = rest.split_at_mut(4 * KV_HEADS * LOAD_ROWS);
            let (scales, data) = (scales.as_mut_ptr() as usize, data.as_mut_ptr() as usize);
            llmk_cpu::parallel_for(n, &|from, to| {
                for i in from..to {
                    let (bytes, scale) = (rows.row)(start + i);
                    assert_eq!((bytes.len(), scale.len()), (KV_ROW, KV_HEADS));
                    // SAFETY: `i < n <= LOAD_ROWS` nên hai đích nằm trong hộp; mỗi `i` một đoạn riêng.
                    unsafe {
                        let to = (scales + i * 4 * KV_HEADS) as *mut u8;
                        std::ptr::copy_nonoverlapping(scale.as_ptr().cast(), to, 4 * KV_HEADS);
                        let to = (data + i * KV_ROW) as *mut i8;
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), to, KV_ROW);
                    }
                }
            });
            self.fill(at, k, v, LOAD_ROWS, n)?;
        }
        self.point(slot, (k, cap, rows.count));
        Ok(())
    }

    fn long_leave(&mut self, slot: usize) {
        self.long.on = false;
        if let Some(entry) = self.attn_kv.get_mut(slot) {
            *entry = (0, 0, 0);
        }
    }

    fn long_on(&self) -> bool {
        self.long.on
    }

    fn long_fill(&self, slot: usize, k: u64, v: u64) -> Result<(), GpuError> {
        let Some(from) = self.long_box(slot) else {
            return Err(GpuError::msg(llmk_env::tr!(
                "chưa cấp hộp K/V của chuỗi dài",
                "long-sequence K/V box is not allocated"
            )));
        };
        self.fill(from.at, k, v, FILL, FILL)
    }

    fn long_ptrs(&self) -> impl Iterator<Item = u64> {
        self.long.pools.iter().copied().chain([self.long.stage.0])
    }

    fn long_free(&mut self) {
        self.unpoint();
        let old = std::mem::take(&mut self.long);
        self.long.era = old.era + 1;
        for ptr in old.pools.into_iter().chain([old.stage.0]) {
            self.free_ptr(ptr);
        }
        self.scan_free();
        if old.boxes != 0 {
            // SAFETY: buffer do `long_open` cấp; caller đã đợi stream.
            unsafe { (self.api.host_free)(old.boxes as *mut c_void) };
        }
    }
}

trait Point {
    fn point(&mut self, slot: usize, to: (u64, usize, usize));

    /// Không lớp nào còn trỏ vào vùng dùng chung, kể cả khi lượt trước lỗi giữa chừng.
    fn unpoint(&mut self);
}

impl Point for Device {
    /// Vùng dùng chung chỉ được trỏ tới trong lúc lớp chạy, nên không bị trả hai lần khi đóng card.
    fn point(&mut self, slot: usize, to: (u64, usize, usize)) {
        if self.attn_kv.len() <= slot {
            self.attn_kv.resize(slot + 1, (0, 0, 0));
        }
        self.attn_kv[slot] = to;
    }

    fn unpoint(&mut self) {
        self.long.on = false;
        for entry in &mut self.attn_kv {
            if entry.0 == self.long.stage.0 || self.long.pools.contains(&entry.0) {
                *entry = (0, 0, 0);
            }
        }
    }
}
