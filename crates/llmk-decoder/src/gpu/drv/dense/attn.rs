//! Attention prefill trên card: chiếu dense dùng chung, metadata và lõi theo hàng.

use super::*;

/// Mỗi hàng ghi số vị trí, số phần, độ dài phần và offset theo đơn vị u32. Trả độ dài phần
/// lớn nhất.
pub(crate) fn attention_metadata(
    meta: &mut Vec<f32>,
    base: usize,
    selected: &[Vec<u32>],
) -> Result<usize, GpuError> {
    let m = selected.len();
    let mut longest = 0;
    meta.clear();
    meta.resize(4 * m, 0.);
    for (i, positions) in selected.iter().enumerate() {
        let pos = base + i + 1;
        let (len, off) = if positions.is_empty() {
            (pos, 0)
        } else {
            let off = meta.len();
            if positions.iter().any(|&p| p as usize >= pos) {
                return Err(GpuError::msg("indexer vượt prefix"));
            }
            meta.extend(positions.iter().copied().map(f32::from_bits));
            (positions.len(), off)
        };
        let splits = len.div_ceil(64).clamp(1, 8);
        if len > 8 * 2048 {
            return Err(GpuError::msg("split-K quá dài"));
        }
        let chunk = len.div_ceil(splits);
        longest = longest.max(chunk);
        let header = [len, splits, chunk, off].map(|v| f32::from_bits(v as u32));
        meta[4 * i..4 * i + 4].copy_from_slice(&header);
    }

    Ok(longest)
}

/// Buffer ghim nhận K/V mới của một lớp attention (`kv_back_start`). `bytes` khác 0: đang có lần
/// đọc chưa ai lấy.
#[derive(Default)]
pub(crate) struct KvBack {
    pub(in crate::gpu::drv) host: usize,
    cap: usize,
    pub(in crate::gpu::drv) event: usize,
    bytes: usize,
}

/// Chế độ kernel attention prefill theo hàng.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttnRowMode {
    Base,
    Grouped,
    GroupedFast,
}

/// Attention của đường dense theo lô.
pub(crate) trait DenseAttnOps {
    /// D1/D3. Từng hàng chỉ đọc prefix đến chính token đó dù KV đã ghi cả cửa sổ.
    /// Xếp các tile `[j.from, j.upto)` (xem `DenseAttention`), trả hàng cuối đã xếp. Chia
    /// lớp thành nhiều lần gọi giữ nguyên thứ tự kernel trên stream.
    fn attention_dense(
        &mut self,
        plan: &DenseBatch,
        j: &mut super::super::super::DenseAttention<'_>,
        mats: &[DevMat],
        qn: u64,
        kn: u64,
    ) -> Result<usize, GpuError>;

    fn attention_dense_inner(
        &mut self,
        plan: &DenseBatch,
        j: &mut super::super::super::DenseAttention<'_>,
        mats: &[DevMat],
        qn: u64,
        kn: u64,
    ) -> Result<usize, GpuError>;

    /// Xếp lệnh đọc K và V mới (`bytes` byte mỗi bảng) về buffer ghim, không đợi card.
    fn kv_back_start(&mut self, src: [u64; 2], bytes: usize) -> Result<(), GpuError>;

    /// Đợi lần đọc của `kv_back_start` rồi nối K, V vào cuối hai vector. Mỗi lần đọc chỉ lấy được
    /// một lần, trước lần `kv_back_start` kế.
    fn kv_back_take(&mut self, rows: [&mut Vec<f32>; 2]) -> Result<(), GpuError>;

    /// E: shared expert [2048,512], cùng gate/up với B, mọi token theo thứ tự.
    fn dense_shared(&self, x: u64, y: u64, wg: u64, rows: usize) -> Result<(), GpuError>;

    #[allow(clippy::too_many_arguments)]
    fn attention_core_rows(
        &self,
        count: u32,
        qo: u64,
        k: u64,
        v: u64,
        parts: u64,
        sel: u64,
        raw: u64,
        att: u64,
        mode: AttnRowMode,
    ) -> Result<(), GpuError>;
}

impl DenseAttnOps for Device {
    fn attention_dense(
        &mut self,
        plan: &DenseBatch,
        j: &mut super::super::super::DenseAttention<'_>,
        mats: &[DevMat],
        qn: u64,
        kn: u64,
    ) -> Result<usize, GpuError> {
        self.bind()?;
        // RoPE dùng bản sao async từ j.table. Khi lỗi giữa hai lần đọc,
        // đợi stream trước khi trả quyền sở hữu bảng về cho caller.
        self.attention_dense_inner(plan, j, mats, qn, kn)
            .inspect_err(|_| {
                let _ = self.stream_sync();
            })
    }

    fn attention_dense_inner(
        &mut self,
        plan: &DenseBatch,
        j: &mut super::super::super::DenseAttention<'_>,
        mats: &[DevMat],
        mut qn: u64,
        mut kn: u64,
    ) -> Result<usize, GpuError> {
        let (k, cap, base) = self.attn_kv[j.slot];
        let v = k + cap as u64 * 2048;
        let n = j.selected.len();
        let last = j.upto >= n;
        if n == 0
            || base + n > cap
            || (j.fresh && (j.from != 0 || mats.len() != 4))
            || j.table.len() > n * 256
            || !j.table.len().is_multiple_of(2 * n)
        {
            return Err(GpuError::msg("attention batch sai kích thước"));
        }
        let width = j.table.len() / n;
        let mut half = (width / 2) as u32;
        let mut eps = j.eps;
        let mut nq = 16u32;
        let wi = plan.ptr;
        let wo = wi + 36 * 1024 * 1024;
        // Giới hạn vùng partial split-K. Cửa sổ 64 vẫn đủ khi arena đã thu nhỏ.
        let tile = (plan.window / 2).clamp(64, 256).next_multiple_of(64);
        let mut raw = wo + PROJ_W as u64;
        let mut rk = raw + 8192 * 4;
        let mut rv = rk + 512 * 4;
        let mut qo = raw + tile as u64 * 36864;
        let att = qo + tile as u64 * 16384;
        let tmp = att + tile as u64 * 16384;
        let parts = tmp + tile as u64 * 8192;
        let mut tab = parts + tile as u64 * 133120;
        let sel = tab + tile as u64 * 1024;
        let end = wi + Self::dense_bytes(plan) as u64;
        if !j.from.is_multiple_of(tile) || j.from > n {
            return Err(GpuError::msg("attention bắt đầu lệch tile"));
        }
        if j.fresh {
            let mut dst = wi;
            for &mat in &mats[..3] {
                self.expand_dense(mat, dst)?;
                dst += (mat.rows * mat.cols * 2) as u64;
            }
            self.expand_dense(mats[3], wo)?;
        }
        let mut meta = Vec::<f32>::new();
        let mut done = j.from;
        for start in (j.from..n).step_by(tile) {
            let m = tile.min(n - start);
            if !last && start + m > j.upto {
                break;
            }
            done = start + m;
            let count = m as u32;
            let mut ko = k + (base + start) as u64 * 2048;
            let mut vo = v + (base + start) as u64 * 2048;
            let longest =
                attention_metadata(&mut meta, base + start, &j.selected[start..start + m])?;
            // Ba kernel trùng bit; chọn theo đoạn dài nhất của tile.
            let mode = if longest <= GROUP_FAST_CAP {
                AttnRowMode::GroupedFast
            } else if longest <= GROUP_CAP {
                AttnRowMode::Grouped
            } else {
                AttnRowMode::Base
            };
            if sel + meta.len() as u64 * 4 > end {
                return Err(GpuError::msg("attention vượt workspace"));
            }
            // htod_bytes sao chép meta vào arena của Device tới lần sync kế tiếp.
            self.htod_bytes(sel, f32_bytes(&meta))?;
            if width != 0 {
                self.htod_bytes(tab, f32_bytes(&j.table[start * width..(start + m) * width]))?;
            }
            self.dense(j.x + start as u64 * 8192, 2048, wi, raw, tmp, m, 9216, 2048)?;
            self.enqueue_2d(
                self.kernels[K_PREP_ROWS],
                18,
                count,
                256,
                &mut args![raw, rk, rv, qn, kn, tab, half, qo, ko, vo, eps, nq],
            )?;
            self.attention_core_rows(count, qo, k, v, parts, sel, raw, att, mode)?;
            self.dense(
                att,
                4096,
                wo,
                j.out + start as u64 * 8192,
                tmp,
                m,
                2048,
                4096,
            )?;
        }
        if !last {
            return Ok(done);
        }
        self.kv_back_start([k, v].map(|p| p + base as u64 * 2048), n * 2048)?;
        self.attn_kv[j.slot].2 = base + n;
        Ok(n)
    }

    fn kv_back_start(&mut self, src: [u64; 2], bytes: usize) -> Result<(), GpuError> {
        self.bind()?;
        if self.kv_back.event == 0 {
            let mut event: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; 2 = CU_EVENT_DISABLE_TIMING.
            self.check(unsafe { (self.api.event_create)(&mut event, 2) })?;
            self.kv_back.event = event as usize;
        }
        if self.kv_back.cap < 2 * bytes {
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: context current; bytes > 0.
            self.check(unsafe { (self.api.host_alloc)(&mut ptr, 2 * bytes) })?;
            let old = std::mem::replace(&mut self.kv_back.host, ptr as usize);
            self.kv_back.cap = 2 * bytes;
            if old != 0 {
                // Lần đọc trước có thể còn treo khi caller bỏ kết quả của nó.
                self.stream_sync()?;
                // SAFETY: buffer cũ do lần gọi trước cấp; không DMA nào còn ghi vào nó.
                unsafe { (self.api.host_free)(old as *mut c_void) };
            }
        }
        let stream = self.stream as *mut c_void;
        for (i, src) in src.into_iter().enumerate() {
            // Buffer ghim đủ `2 * bytes`; nguồn là hàng KV của lô trong vùng của slot.
            self.read_back(self.kv_back.host + i * bytes, src, bytes)?;
        }
        // SAFETY: event và stream do context này tạo.
        self.check(unsafe { (self.api.event_record)(self.kv_back.event as *mut c_void, stream) })?;
        self.kv_back.bytes = bytes;
        Ok(())
    }

    fn kv_back_take(&mut self, rows: [&mut Vec<f32>; 2]) -> Result<(), GpuError> {
        let bytes = std::mem::take(&mut self.kv_back.bytes);
        if bytes == 0 {
            return Err(GpuError::msg("chưa có K/V nào đang đọc về"));
        }
        self.bind()?;
        // SAFETY: event do `kv_back_start` tạo và đã ghi sau hai lệnh chép.
        self.check(unsafe { (self.api.event_sync)(self.kv_back.event as *mut c_void) })?;
        for (i, dst) in rows.into_iter().enumerate() {
            let src = (self.kv_back.host + i * bytes) as *const f32;
            // SAFETY: DMA đã xong; buffer ghim căn trang, đủ `2 * bytes` byte f32.
            dst.extend_from_slice(unsafe { std::slice::from_raw_parts(src, bytes / 4) });
        }
        Ok(())
    }

    fn dense_shared(&self, mut x: u64, y: u64, wg: u64, rows: usize) -> Result<(), GpuError> {
        let wu = wg + 2048 * 512 * 2;
        let wd = wu + 2048 * 512 * 2;
        let mut xh = wd + 2048 * 512 * 2;
        let padded = rows.next_multiple_of(16) as u32;
        let h = xh + padded as u64 * 2048 * 2;
        let mut m = rows as u32;
        let mut k = 2048u32;
        let mut s = k;
        let f = 512u32;
        self.enqueue_2d(
            self.kernels[K_CAST_ROWS],
            8,
            padded,
            128,
            &mut args![x, xh, m, k, s],
        )?;
        // Shared expert (`m` 160 hoặc 256): `t32` cho 64 CTA, nhanh hơn `t64` (32 CTA).
        self.launch_mma_gu_fast(xh, wg, wu, h, padded, k, f, false)?;
        self.launch_proj_tiled(h, wd, y, rows, k as usize, f as usize)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_core_rows(
        &self,
        count: u32,
        mut qo: u64,
        mut k: u64,
        mut v: u64,
        mut parts: u64,
        mut sel: u64,
        mut raw: u64,
        mut att: u64,
        mode: AttnRowMode,
    ) -> Result<(), GpuError> {
        // Mục 4: `Grouped` khi đoạn <= `GROUP_CAP`, `GroupedFast` khi đoạn <= `GROUP_FAST_CAP`;
        // cả hai cùng byte với `part_rows`.
        let (func, blocks) = match mode {
            AttnRowMode::GroupedFast => (self.kernels[K_PART_ROWS8_FAST], 16),
            AttnRowMode::Grouped => (self.kernels[K_PART_ROWS8], 16),
            AttnRowMode::Base => (self.kernels[K_PART_ROWS], 128),
        };
        self.enqueue_2d(func, blocks, count, 256, &mut args![qo, k, v, parts, sel])?;
        self.enqueue_2d(
            self.kernels[K_MERGE_ROWS],
            16,
            count,
            256,
            &mut args![parts, raw, att, sel],
        )?;

        Ok(())
    }
}
