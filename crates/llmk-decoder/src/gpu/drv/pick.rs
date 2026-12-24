//! Chấm khối indexer trên card cho chuỗi dài (`pick_scan` trong `long.ptx`): card trả các khối đạt ngưỡng của từng
//! query, CPU chỉ còn chọn trong số đó (`exp/long/index.rs`).

use std::ffi::c_void;

use super::ops::*;
use super::{Device, GpuError, f32_bytes};
use llmk_consts::decoder::exp::long::{LANE, LANE_BYTES};
use llmk_consts::decoder::gpu::drv::long::{
    COUNTS, HITS_BYTES, INFO_BYTES, LOAD_ROWS, QUERY_BYTES, ROW_BYTES, SCAN_LANES, SCAN_PART,
    SCAN_TILE, TILE_HITS, TILES,
};
use llmk_consts::decoder::gpu::kernel::K_PICK_SCAN;

/// Khoá của một nhóm 8 khối và hệ số của chúng.
pub(crate) type KeyLane<'a> = (&'a [u8], &'a [f32]);

/// Các nhóm khoá `0..count` của một lớp.
#[derive(Clone, Copy)]
pub(crate) struct KeyLanes<'a> {
    pub count: usize,
    pub lane: &'a (dyn Fn(usize) -> KeyLane<'a> + Sync),
}

/// Một query ở 8 bit, đúng bố cục `pick_scan` đọc.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ScanRow {
    pub packed: [[i32; 32]; 4],
    pub bias: [i32; 4],
    pub least: f32,
    pub blocks: u32,
}

/// Khối đạt ngưỡng: điểm, rồi `query << 24 | khối` với số thứ tự query trong nhóm `SCAN_TILE`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Hit {
    pub score: f32,
    pub tag: u32,
}

#[derive(Default)]
pub(crate) struct ScanCard {
    /// `[query và info][kết quả]` của hai phần chạy gối nhau.
    ptr: u64,
    /// `[khoá][hệ số]` của lớp đang chọn, và số nhóm nó chứa được.
    keys: (u64, usize),
    lanes: usize,
    /// Kết quả của hai phần trong RAM ghim, và event báo đã về.
    host: usize,
    events: [usize; 2],
}

/// Kết quả một phần trong RAM ghim. Đọc trước khi xếp phần cùng chẵn lẻ kế tiếp.
#[derive(Clone, Copy)]
pub(crate) struct ScanBox(usize);

impl ScanBox {
    /// Các khối đạt ngưỡng của nhóm query `tile`. `None` khi danh sách đã tràn.
    pub(crate) fn tile(&self, tile: usize) -> Option<&[Hit]> {
        assert!(tile < TILES);
        // SAFETY: vùng ghim đủ `HITS_BYTES`; card đã ghi xong (`scan_wait`), và mọi bit đều là `Hit` hợp lệ.
        unsafe {
            let count = *((self.0 + tile * 4) as *const u32) as usize;
            let at = self.0 + COUNTS + tile * TILE_HITS * size_of::<Hit>();
            (count <= TILE_HITS).then(|| std::slice::from_raw_parts(at as *const Hit, count))
        }
    }
}

pub(crate) trait PickOps {
    /// Cấp chỗ cho `lanes` nhóm khoá. Gọi lại khi đủ chỗ thì không làm gì.
    fn scan_open(&mut self, lanes: usize) -> Result<(), GpuError>;

    /// Số byte `scan_open` còn phải cấp.
    fn scan_short(&self, lanes: usize) -> usize;

    /// Đưa khoá của lớp sắp chọn lên card.
    fn scan_keys(&mut self, keys: KeyLanes<'_>) -> Result<(), GpuError>;

    /// Xếp phần thứ `part`: chấm mọi khoá cho `rows` (tối đa `SCAN_PART` query). Không đợi.
    fn scan_part(&mut self, part: usize, rows: &[ScanRow]) -> Result<(), GpuError>;

    /// Đợi kết quả của `scan_part(part)`.
    fn scan_wait(&self, part: usize) -> Result<ScanBox, GpuError>;

    /// Trả mọi vùng. Caller đã đợi stream.
    fn scan_free(&mut self);
}

impl PickOps for Device {
    fn scan_open(&mut self, lanes: usize) -> Result<(), GpuError> {
        self.bind()?;
        if self.scan.ptr == 0 {
            self.scan.ptr = self.alloc(2 * (QUERY_BYTES + HITS_BYTES))?;
        }
        if self.scan.host == 0 {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; cỡ khác 0.
            self.check(unsafe { (self.api.host_alloc)(&mut ptr, 2 * HITS_BYTES) })?;
            self.scan.host = ptr as usize;
        }
        for i in 0..2 {
            if self.scan.events[i] == 0 {
                let mut event: *mut c_void = std::ptr::null_mut();
                // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
                self.check(unsafe { (self.api.event_create)(&mut event, 2) })?;
                self.scan.events[i] = event as usize;
            }
        }
        if self.scan.keys.1 < lanes {
            self.stream_sync()?;
            let old = std::mem::take(&mut self.scan.keys);
            self.try_free_ptr(old.0)?;
            let cap = lanes.next_multiple_of(LOAD_ROWS);
            self.scan.keys = (self.alloc(cap * (LANE_BYTES + 4 * LANE))?, cap);
        }
        Ok(())
    }

    fn scan_short(&self, lanes: usize) -> usize {
        let work = if self.scan.ptr == 0 {
            2 * (QUERY_BYTES + HITS_BYTES)
        } else {
            0
        };
        let keys = if self.scan.keys.1 < lanes {
            lanes.next_multiple_of(LOAD_ROWS) * (LANE_BYTES + 4 * LANE)
        } else {
            0
        };
        work + keys
    }

    fn scan_keys(&mut self, keys: KeyLanes<'_>) -> Result<(), GpuError> {
        let (ptr, cap) = self.scan.keys;
        if keys.count > cap {
            return Err(GpuError::msg("vùng khoá indexer quá nhỏ"));
        }
        self.bind()?;
        self.scan.lanes = keys.count;
        let scales = ptr + (cap * LANE_BYTES) as u64;
        for start in (0..keys.count).step_by(LOAD_ROWS) {
            let n = LOAD_ROWS.min(keys.count - start);
            let (bytes, tail) = (n * LANE_BYTES, n * 4 * LANE);
            let room = self.bulk_room(LOAD_ROWS * (LANE_BYTES + 4 * LANE))?;
            llmk_cpu::parallel_for(n, &|from, to| {
                for i in from..to {
                    let (key, scale) = (keys.lane)(start + i);
                    assert_eq!((key.len(), scale.len()), (LANE_BYTES, LANE));
                    // SAFETY: `bulk_room` trả chừng ấy byte ghim không DMA nào đọc; mỗi `i` một đoạn riêng.
                    unsafe {
                        let to = (room + i * LANE_BYTES) as *mut u8;
                        std::ptr::copy_nonoverlapping(key.as_ptr(), to, LANE_BYTES);
                        let to = (room + bytes + i * 4 * LANE) as *mut f32;
                        std::ptr::copy_nonoverlapping(scale.as_ptr(), to, LANE);
                    }
                }
            });
            self.host_copy(ptr + (start * LANE_BYTES) as u64, room as u64, bytes)?;
            let to = scales + (start * 4 * LANE) as u64;
            self.host_copy(to, (room + bytes) as u64, tail)?;
        }
        Ok(())
    }

    fn scan_part(&mut self, part: usize, rows: &[ScanRow]) -> Result<(), GpuError> {
        if rows.is_empty() || rows.len() > SCAN_PART || self.scan.lanes == 0 {
            return Err(GpuError::msg("phần chọn khối sai cỡ"));
        }
        self.bind()?;
        let side = part % 2;
        let mut q = self.scan.ptr + (side * QUERY_BYTES) as u64;
        let mut info = q + (SCAN_PART * ROW_BYTES) as u64;
        let mut count = self.scan.ptr + (2 * QUERY_BYTES + side * HITS_BYTES) as u64;
        let mut hits = count + COUNTS as u64;
        // Query thừa của nhóm cuối có 0 khối nên không ghi gì.
        let tiles = rows.len().div_ceil(SCAN_TILE);
        let full = tiles * SCAN_TILE;
        let room = self.bulk_room(QUERY_BYTES)?;
        // SAFETY: `bulk_room` trả chừng ấy byte ghim không DMA nào đọc.
        let to = unsafe { std::slice::from_raw_parts_mut(room as *mut u8, QUERY_BYTES) };
        let (packed, infos) = to.split_at_mut(SCAN_PART * ROW_BYTES);
        infos[..full * INFO_BYTES].fill(0);
        for (i, row) in rows.iter().enumerate() {
            let out = packed[i * ROW_BYTES..].as_chunks_mut::<4>().0;
            for (out, word) in out.iter_mut().zip(row.packed.as_flattened()) {
                *out = word.to_le_bytes();
            }
            let out = &mut infos[i * INFO_BYTES..][..INFO_BYTES];
            for (out, bias) in out.as_chunks_mut::<4>().0.iter_mut().zip(row.bias) {
                *out = bias.to_le_bytes();
            }
            out[16..20].copy_from_slice(f32_bytes(&[row.least]));
            out[20..24].copy_from_slice(&row.blocks.to_le_bytes());
        }
        self.host_copy(q, room as u64, full * ROW_BYTES)?;
        let from = (room + SCAN_PART * ROW_BYTES) as u64;
        self.host_copy(info, from, full * INFO_BYTES)?;
        self.zero_dev(count, COUNTS)?;
        let (mut keys, cap) = self.scan.keys;
        let mut scales = keys + (cap * LANE_BYTES) as u64;
        let (mut lanes, mut span) = (self.scan.lanes as u32, SCAN_LANES as u32);
        let mut most = TILE_HITS as u32;
        let mut args = [
            std::ptr::addr_of_mut!(keys).cast::<c_void>(),
            std::ptr::addr_of_mut!(scales).cast::<c_void>(),
            std::ptr::addr_of_mut!(q).cast::<c_void>(),
            std::ptr::addr_of_mut!(info).cast::<c_void>(),
            std::ptr::addr_of_mut!(count).cast::<c_void>(),
            std::ptr::addr_of_mut!(hits).cast::<c_void>(),
            std::ptr::addr_of_mut!(lanes).cast::<c_void>(),
            std::ptr::addr_of_mut!(span).cast::<c_void>(),
            std::ptr::addr_of_mut!(most).cast::<c_void>(),
        ];
        let segments = self.scan.lanes.div_ceil(SCAN_LANES) as u32;
        self.enqueue_2d(
            self.kernels[K_PICK_SCAN],
            tiles as u32,
            segments,
            256,
            &mut args,
        )?;
        let host = self.scan.host + side * HITS_BYTES;
        let bytes = COUNTS + tiles * TILE_HITS * size_of::<Hit>();
        self.host_copy(host as u64, count, bytes)?;
        self.submit()?;
        // SAFETY: event và stream do context này tạo.
        self.check(unsafe {
            (self.api.event_record)(
                self.scan.events[side] as *mut c_void,
                self.stream as *mut c_void,
            )
        })
    }

    fn scan_wait(&self, part: usize) -> Result<ScanBox, GpuError> {
        self.event_wait(self.scan.events[part % 2])?;
        Ok(ScanBox(self.scan.host + part % 2 * HITS_BYTES))
    }

    fn scan_free(&mut self) {
        let old = std::mem::take(&mut self.scan);
        self.free_ptr(old.ptr);
        self.free_ptr(old.keys.0);
        if old.host != 0 {
            // SAFETY: buffer do `scan_open` cấp; caller đã đợi stream.
            unsafe { (self.api.host_free)(old.host as *mut c_void) };
        }
        for event in old.events.into_iter().filter(|event| *event != 0) {
            // SAFETY: event do `scan_open` tạo, không còn ai đợi.
            unsafe { (self.api.event_destroy)(event as *mut c_void) };
        }
    }
}
