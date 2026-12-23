//! Chọn token qua bản phác 2 bit của LM head (`sketch.ptx`): chấm thô mọi hàng, rồi chấm thật các
//! hàng còn cơ hội đứng đầu.

use super::*;
use llmk_consts::decoder::gpu::sketch::{BLOCK, COLS, LIST, LIST_BYTES, SIGMAS};

/// Bản phác trên card của một ma trận Q6_K `rows` × `COLS`.
#[derive(Clone, Copy)]
pub(crate) struct Sketch {
    /// Ma trận gốc trên card mà bản phác này thuộc về.
    pub of: u64,
    pub bits: u64,
    /// `[scale, sai số]` mỗi hàng.
    pub meta: u64,
    /// Vùng làm việc `Sketch::work_bytes`, chỉ lượt chọn token dùng: ô khoá (ở đầu), `x` (từ byte
    /// 256), cận trên mỗi hàng, hàng tốt nhất mỗi khối, điểm thật của các hàng đó, danh sách token.
    pub work: u64,
}

impl Sketch {
    pub(crate) fn work_bytes(rows: usize) -> usize {
        Self::list_at(rows) + LIST_BYTES
    }

    fn scores_at(rows: usize) -> usize {
        256 + COLS * 4 + (rows + rows.div_ceil(BLOCK)) * 4
    }

    fn list_at(rows: usize) -> usize {
        (Self::scores_at(rows) + rows.div_ceil(BLOCK) * 4).next_multiple_of(16)
    }

    fn fits(self, mat: DevMat) -> bool {
        matches!(mat.kind, DevKind::Q6)
            && mat.cols == COLS
            && self.of == mat.ptr
            && mat.rows > 0
            && mat.rows <= i32::MAX as usize
    }
}

/// RAM ghim nhận đầu ra lớp cuối và khoá token, và event đánh dấu lúc đầu ra đã về.
#[derive(Default)]
pub(crate) struct PickPort {
    host: usize,
    event: usize,
}

pub(crate) trait SketchOps {
    /// Token có điểm thật cao nhất của `mat · x`, cùng quy tắc với `greedy` (điểm bằng nhau thì hàng
    /// lớn hơn thắng). `None` khi có NaN hoặc hình dạng không hợp: caller dùng `greedy`.
    fn greedy_sketch(
        &mut self,
        mat: DevMat,
        sketch: Sketch,
        x: &[f32],
    ) -> Result<Option<u32>, GpuError>;

    /// Các token có điểm thật cao nhất của `mat · x`, ít nhất `k`, chưa xếp. `None` khi có NaN, quá
    /// nhiều token bằng điểm, hoặc hình dạng không hợp: caller tải cả logits.
    fn top_sketch(
        &mut self,
        mat: DevMat,
        sketch: Sketch,
        x: &[f32],
        k: usize,
    ) -> Result<Option<Vec<(f32, u32)>>, GpuError>;

    /// Xếp các kernel chọn token cho `x` trên card (căn 16 byte). `top` bằng 0: khoá của token đứng đầu
    /// nằm ở đầu `sketch.work`. Khác 0: danh sách ít nhất `top` token nằm ở `Sketch::list_at`.
    fn sketch_queue(&self, mat: DevMat, sketch: Sketch, x: u64, top: usize)
    -> Result<(), GpuError>;

    /// Nửa sau của `sketch_queue` khi `top` khác 0.
    fn sketch_lead(&self, mat: DevMat, sketch: Sketch, x: u64, top: usize) -> Result<(), GpuError>;

    /// Cuối token: đọc đầu ra HC lớp cuối vào `mixed` như `mix_read`, và để card chọn token từ chính
    /// đầu ra đó trong lúc host làm việc khác. `top` như `sketch_queue`. `false`: không hợp, chưa xếp gì.
    fn mix_and_pick(
        &mut self,
        mat: DevMat,
        sketch: Sketch,
        mixed: &mut [f32],
        top: usize,
    ) -> Result<bool, GpuError>;

    /// Đợi token của `mix_and_pick`. `None` khi có NaN.
    fn pick_wait(&self) -> Result<Option<u32>, GpuError>;

    /// Đợi danh sách của `mix_and_pick` với `top` khác 0. `None` như `top_sketch`.
    fn top_wait(&self) -> Result<Option<Vec<(f32, u32)>>, GpuError>;

    fn pick_free(&mut self);
}

/// Token trong khoá; `None` khi khoá là NaN.
fn token_of(key: [u8; 8]) -> Option<u32> {
    let key = u64::from_le_bytes(key);
    (key >> 32 != u64::from(u32::MAX)).then_some(key as u32)
}

/// Token trong danh sách; `None` khi danh sách tràn hoặc có NaN.
fn listed(raw: &[u8]) -> Option<Vec<(f32, u32)>> {
    let (head, body) = raw.split_at(16);
    let count = u32::from_le_bytes(*head.first_chunk()?) as usize;
    if count > LIST {
        return None;
    }
    let pairs = body.as_chunks::<8>().0[..count].iter().map(|pair| {
        let [a, b, c, d, row @ ..] = *pair;
        (f32::from_le_bytes([a, b, c, d]), u32::from_le_bytes(row))
    });
    let list: Vec<_> = pairs.collect();
    (!list.iter().any(|(score, _)| score.is_nan())).then_some(list)
}

impl SketchOps for Device {
    fn greedy_sketch(
        &mut self,
        mat: DevMat,
        sketch: Sketch,
        x: &[f32],
    ) -> Result<Option<u32>, GpuError> {
        if !sketch.fits(mat) || x.len() != COLS {
            return Ok(None);
        }
        self.bind()?;
        self.htod_bytes(sketch.work + 256, f32_bytes(x))?;
        self.sketch_queue(mat, sketch, sketch.work + 256, 0)?;
        self.stream_sync()?;
        let mut key = [0u8; 8];
        self.dtoh_bytes(&mut key, sketch.work)?;
        Ok(token_of(key))
    }

    fn top_sketch(
        &mut self,
        mat: DevMat,
        sketch: Sketch,
        x: &[f32],
        k: usize,
    ) -> Result<Option<Vec<(f32, u32)>>, GpuError> {
        if !sketch.fits(mat) || x.len() != COLS || k == 0 {
            return Ok(None);
        }
        self.bind()?;
        self.htod_bytes(sketch.work + 256, f32_bytes(x))?;
        self.sketch_queue(mat, sketch, sketch.work + 256, k)?;
        self.stream_sync()?;
        let mut raw = vec![0u8; LIST_BYTES];
        self.dtoh_bytes(&mut raw, sketch.work + Sketch::list_at(mat.rows) as u64)?;
        Ok(listed(&raw))
    }

    fn sketch_queue(
        &self,
        mat: DevMat,
        sketch: Sketch,
        x: u64,
        top: usize,
    ) -> Result<(), GpuError> {
        let mut cell = sketch.work;
        let mut px = x;
        let mut high = sketch.work + (256 + COLS * 4) as u64;
        let mut best = high + (mat.rows * 4) as u64;
        let (mut bits, mut meta, mut weight) = (sketch.bits, sketch.meta, mat.ptr);
        let mut sigmas = SIGMAS;
        let mut rows = mat.rows as u32;
        let mut tiles = mat.rows.div_ceil(BLOCK) as u32;
        let block = BLOCK as u32;
        let mut args = [
            std::ptr::addr_of_mut!(bits).cast::<c_void>(),
            std::ptr::addr_of_mut!(meta).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(high).cast::<c_void>(),
            std::ptr::addr_of_mut!(best).cast::<c_void>(),
            std::ptr::addr_of_mut!(cell).cast::<c_void>(),
            std::ptr::addr_of_mut!(sigmas).cast::<c_void>(),
            std::ptr::addr_of_mut!(rows).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SKETCH_SCAN], tiles, block, &mut args)?;
        if top > 0 {
            return self.sketch_lead(mat, sketch, x, top);
        }
        let grid = tiles.div_ceil(8);
        let mut args = [
            std::ptr::addr_of_mut!(weight).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(best).cast::<c_void>(),
            std::ptr::addr_of_mut!(cell).cast::<c_void>(),
            std::ptr::addr_of_mut!(tiles).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SKETCH_SEED], grid, block, &mut args)?;
        let grid = tiles;
        let mut args = [
            std::ptr::addr_of_mut!(weight).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(high).cast::<c_void>(),
            std::ptr::addr_of_mut!(cell).cast::<c_void>(),
            std::ptr::addr_of_mut!(rows).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SKETCH_EXACT], grid, block, &mut args)
    }

    fn sketch_lead(&self, mat: DevMat, sketch: Sketch, x: u64, top: usize) -> Result<(), GpuError> {
        let mut cell = sketch.work;
        let mut px = x;
        let mut high = sketch.work + (256 + COLS * 4) as u64;
        let mut best = high + (mat.rows * 4) as u64;
        let mut scores = sketch.work + Sketch::scores_at(mat.rows) as u64;
        let mut list = sketch.work + Sketch::list_at(mat.rows) as u64;
        let mut weight = mat.ptr;
        let mut rows = mat.rows as u32;
        let mut tiles = mat.rows.div_ceil(BLOCK) as u32;
        let mut top = top as u32;
        let block = BLOCK as u32;
        let grid = tiles.div_ceil(8);
        let mut args = [
            std::ptr::addr_of_mut!(weight).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(best).cast::<c_void>(),
            std::ptr::addr_of_mut!(scores).cast::<c_void>(),
            std::ptr::addr_of_mut!(tiles).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SKETCH_SEEDS], grid, block, &mut args)?;
        let grid = tiles.div_ceil(block);
        let mut args = [
            std::ptr::addr_of_mut!(scores).cast::<c_void>(),
            std::ptr::addr_of_mut!(cell).cast::<c_void>(),
            std::ptr::addr_of_mut!(list).cast::<c_void>(),
            std::ptr::addr_of_mut!(tiles).cast::<c_void>(),
            std::ptr::addr_of_mut!(top).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SKETCH_RANK], grid, block, &mut args)?;
        let grid = tiles;
        let mut args = [
            std::ptr::addr_of_mut!(weight).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(high).cast::<c_void>(),
            std::ptr::addr_of_mut!(cell).cast::<c_void>(),
            std::ptr::addr_of_mut!(list).cast::<c_void>(),
            std::ptr::addr_of_mut!(rows).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SKETCH_LEAD], grid, block, &mut args)
    }

    fn mix_and_pick(
        &mut self,
        mat: DevMat,
        sketch: Sketch,
        mixed: &mut [f32],
        top: usize,
    ) -> Result<bool, GpuError> {
        let (off, _, _, hidden) = self.hc_shape;
        let x = self.hcb + (off * 4) as u64;
        if self.hcb == 0 || !sketch.fits(mat) || mixed.len() != COLS || hidden != COLS {
            return Ok(false);
        }
        if !x.is_multiple_of(16) {
            return Ok(false);
        }
        self.bind()?;
        if self.pick.host == 0 {
            let mut event: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
            self.check(unsafe { (self.api.event_create)(&mut event, 2) })?;
            self.pick.event = event as usize;
            let mut host: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; cỡ khác 0. `pick_free` trả cả hai.
            self.check(unsafe { (self.api.host_alloc)(&mut host, COLS * 4 + LIST_BYTES) })?;
            self.pick.host = host as usize;
        }
        // `host_copy` đi trên stream tính, không xếp hàng sau các lệnh chép expert ở bộ chép PCIe.
        self.host_copy(self.pick.host as u64, x, COLS * 4)?;
        self.tape_flush()?;
        let event = self.pick.event as *mut c_void;
        // SAFETY: event và stream do context này tạo.
        self.check(unsafe { (self.api.event_record)(event, self.stream as *mut c_void) })?;
        self.sketch_queue(mat, sketch, x, top)?;
        let (from, bytes) = match top {
            0 => (sketch.work, 16),
            _ => (sketch.work + Sketch::list_at(mat.rows) as u64, LIST_BYTES),
        };
        self.host_copy((self.pick.host + COLS * 4) as u64, from, bytes)?;
        self.stream_kick()?;
        let started = std::time::Instant::now();
        // SAFETY: event vừa ghi.
        self.check(unsafe { (self.api.event_sync)(event) })?;
        sync_note(started);
        // SAFETY: `host_copy` đầu đã xong; vùng ghim đủ `COLS` f32 và chỉ card vừa ghi.
        mixed.copy_from_slice(unsafe {
            std::slice::from_raw_parts(self.pick.host as *const f32, COLS)
        });
        Ok(true)
    }

    fn pick_wait(&self) -> Result<Option<u32>, GpuError> {
        self.bind()?;
        self.stream_sync()?;
        // SAFETY: stream vừa xong nên khoá đã về; vùng ghim có `LIST_BYTES` byte sau `COLS` f32.
        let key = unsafe { std::ptr::read((self.pick.host + COLS * 4) as *const [u8; 8]) };
        Ok(token_of(key))
    }

    fn top_wait(&self) -> Result<Option<Vec<(f32, u32)>>, GpuError> {
        self.bind()?;
        self.stream_sync()?;
        // SAFETY: như `pick_wait`, và `mix_and_pick` với `top` khác 0 vừa ghi đủ `LIST_BYTES` byte.
        let raw = unsafe {
            std::slice::from_raw_parts((self.pick.host + COLS * 4) as *const u8, LIST_BYTES)
        };
        Ok(listed(raw))
    }

    fn pick_free(&mut self) {
        let old = std::mem::take(&mut self.pick);
        // SAFETY: do `mix_and_pick` tạo; caller đã đợi stream.
        unsafe {
            if old.event != 0 {
                (self.api.event_destroy)(old.event as *mut c_void);
            }
            if old.host != 0 {
                (self.api.host_free)(old.host as *mut c_void);
            }
        }
    }
}
