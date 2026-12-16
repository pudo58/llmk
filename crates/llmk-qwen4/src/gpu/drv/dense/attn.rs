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

/// `LLMK_GPU_ATTN_GROUP` (mặc định bật): attention prefill chạy `part_rows8`.
pub(crate) fn attn_group_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_ATTN_GROUP.on())
}

/// `LLMK_GPU_ATTN_FAST` (mặc định bật): dùng `part_rows8_fast` khi đoạn dài tối đa 320 vị trí.
pub(crate) fn attn_fast_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_ATTN_FAST.on())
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
            || (last && (j.new_k.len() != n * 512 || j.new_v.len() != n * 512))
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
            let mode = if longest <= GROUP_FAST_CAP && attn_group_on() && attn_fast_on() {
                AttnRowMode::GroupedFast
            } else if longest <= GROUP_CAP && attn_group_on() {
                AttnRowMode::Grouped
            } else {
                AttnRowMode::Base
            };
            if sel + meta.len() as u64 * 4 > end {
                return Err(GpuError::msg("attention vượt workspace"));
            }
            if super::super::super::batch_async() {
                // htod_bytes sao chép meta vào arena của Device tới lần sync kế tiếp.
                self.htod_bytes(sel, f32_bytes(&meta))?;
            } else {
                self.upload_staged(sel, f32_bytes(&meta))?;
            }
            if width != 0 {
                self.htod_bytes(tab, f32_bytes(&j.table[start * width..(start + m) * width]))?;
            }
            self.dense(
                j.x + start as u64 * 8192,
                2048,
                wi,
                raw,
                tmp,
                m,
                9216,
                2048,
                plan.wide,
            )?;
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
                plan.wide,
            )?;
        }
        if !last {
            return Ok(done);
        }
        self.read_f32(k + base as u64 * 2048, j.new_k)?;
        self.read_f32(v + base as u64 * 2048, j.new_v)?;
        self.attn_kv[j.slot].2 = base + n;
        Ok(n)
    }

    fn dense_shared(
        &self,
        mut x: u64,
        mut y: u64,
        mut wg: u64,
        rows: usize,
    ) -> Result<(), GpuError> {
        let mut wu = wg + 2048 * 512 * 2;
        let mut wd = wu + 2048 * 512 * 2;
        let mut xh = wd + 2048 * 512 * 2;
        let padded = rows.next_multiple_of(16) as u32;
        let mut h = xh + padded as u64 * 2048 * 2;
        let mut m = rows as u32;
        let mut k = 2048u32;
        let mut s = k;
        let mut f = 512u32;
        self.enqueue_2d(
            self.kernels[K_CAST_ROWS],
            8,
            padded,
            128,
            &mut args![x, xh, m, k, s],
        )?;
        if super::super::moe::moe_fast_on() {
            // Shared expert (`m` 160 hoặc 256): `t32` cho 64 CTA, nhanh hơn `t64` (32 CTA).
            self.launch_mma_gu_fast(xh, wg, wu, h, padded, k, f, false)?;
        } else {
            self.enqueue_2d(
                self.kernels[K_MMA_GU],
                4,
                padded / 16,
                128,
                &mut args![xh, wg, wu, h, k, f],
            )?;
        }
        if proj_tile_on() {
            self.launch_proj_tiled(h, wd, y, rows, k as usize, f as usize)
        } else {
            self.enqueue_2d(
                self.kernels[K_DENSE_WIDE],
                padded / 16,
                8,
                128,
                &mut args![h, wd, y, m, k, f],
            )
        }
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
