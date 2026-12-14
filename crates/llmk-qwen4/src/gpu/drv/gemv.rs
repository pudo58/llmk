//! GEMV trên card: F16/F32/Q4_K/Q6_K, kernel v2 và GEMV gộp nhiều ma trận.

use super::*;

/// Số warp chia một hàng Q4_K/Q6_K của kernel v2; đo trên RTX 4060 (`gpu_timing`).
pub(super) fn split_for(cols: usize) -> u32 {
    let nblocks = cols / 256;
    if nblocks >= 32 {
        4
    } else if nblocks >= 16 {
        2
    } else {
        1
    }
}

/// Một nhóm GEMV chạy chung: `tab` là bảng con trỏ trên device khi gom được.
pub(super) struct Batch {
    pub(super) members: Vec<usize>,
    pub(super) tab: Option<u64>,
}

impl Device {
    /// Giải Q4_K (`kind` 0) hoặc Q6_K (`kind` 1) vào scratch f16 và trả con trỏ đó.
    #[cfg(test)]
    pub(crate) fn quant_f16(
        &mut self,
        raw: u64,
        rows: usize,
        cols: usize,
        kind: u32,
    ) -> Result<u64, GpuError> {
        if kind != 0 && kind != 1 {
            return Err(GpuError::msg("expert không phải Q4_K/Q6_K"));
        }
        let elems = rows
            .checked_mul(cols)
            .ok_or_else(|| GpuError::msg("tràn expert"))?;
        if elems == 0 || !elems.is_multiple_of(256) {
            return Err(GpuError::msg("expert không chia hết khối 256"));
        }
        let Some(blocks) = u32::try_from(elems / 256).ok() else {
            return Err(GpuError::msg("quá nhiều khối expert"));
        };
        self.bind()?;
        self.grow_w(elems.saturating_mul(2))?;
        self.dequant_device(raw, self.w, blocks, kind)?;
        Ok(self.w)
    }

    #[cfg(test)]
    pub(super) fn dequant_device(
        &mut self,
        src: u64,
        dst: u64,
        blocks: u32,
        kind: u32,
    ) -> Result<(), GpuError> {
        if blocks == 0 {
            return Ok(());
        }
        self.bind()?;
        let mut psrc = src;
        let mut pdst = dst;
        let mut pkind = kind;
        let mut args = [
            std::ptr::addr_of_mut!(psrc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pdst).cast::<c_void>(),
            std::ptr::addr_of_mut!(pkind).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_DEQUANT], blocks, DEQUANT_BLOCK, &mut args)?;
        self.stream_sync()
    }

    pub(crate) fn greedy(
        &mut self,
        mat: DevMat,
        x: &[f32],
        prepare: impl FnOnce(),
    ) -> Result<Option<u32>, GpuError> {
        if x.len() != mat.cols || mat.rows == 0 || mat.rows > (u32::MAX - 1024) as usize {
            return Ok(None);
        }
        let mut n = mat.rows as u32;
        let tiles = n.div_ceil(1024);
        self.bind()?;
        self.grow_x(x.len() * 4)?;
        let offset = (mat.rows * 4).next_multiple_of(8);
        self.grow_y(offset + tiles as usize * 8)?;
        self.htod_bytes(self.x, f32_bytes(x))?;
        self.launch_kind(mat, self.x, self.y)?;
        let mut src = self.y;
        let mut dst = src + offset as u64;
        let mut args = [
            (&mut src as *mut u64).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut n as *mut u32).cast(),
        ];
        self.enqueue(self.kernels[K_GREEDY], tiles, 32, &mut args)?;
        prepare();
        self.stream_sync()?;
        let mut data = vec![0u8; tiles as usize * 8];
        self.dtoh_bytes(&mut data, dst)?;
        let key = data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b))
            .max()
            .unwrap();
        Ok((key >> 32 != u32::MAX as u64).then_some(key as u32))
    }

    /// D5: argmax của `mat · x` cho `m = xs.len() / cols` vector host bằng một GEMM và `m` lượt
    /// `greedy_tile`; chỉ tải về khoá thắng của từng tile. `None`: kiểu ma trận không có GEMM,
    /// thiếu VRAM cho buffer tạm, hoặc có NaN (caller dùng đường từng vector).
    pub(crate) fn greedy_many(
        &mut self,
        mat: DevMat,
        xs: &[f32],
    ) -> Result<Option<Vec<u32>>, GpuError> {
        if mat.cols == 0
            || mat.rows == 0
            || mat.rows > (u32::MAX - 1024) as usize
            || !xs.len().is_multiple_of(mat.cols)
            || !mat.cols.is_multiple_of(256)
            // GEMM ghi `[m, rows]` liền nhau; `greedy_tile` ghi khoá u64 nên hàng phải chẵn.
            || !mat.rows.is_multiple_of(2)
            || !matches!(mat.kind, DevKind::Q4 | DevKind::Q6)
        {
            return Ok(None);
        }
        let m = xs.len() / mat.cols;
        let mut n = mat.rows as u32;
        let tiles = n.div_ceil(1024) as usize;
        let x_bytes = (xs.len() * 4).next_multiple_of(256);
        let row = mat.rows * 4;
        self.bind()?;
        let buf = match self.alloc(x_bytes + m * row + m * tiles * 8) {
            Ok(buf) => buf,
            Err(err) if err.code == CUDA_OOM => return Ok(None),
            Err(err) => return Err(err),
        };
        let scores = buf + x_bytes as u64;
        let winners = scores + (m * row) as u64;
        let mut data = vec![0u8; m * tiles * 8];
        let run = (|| {
            self.htod_bytes(buf, f32_bytes(xs))?;
            self.launch_q2_multi(mat, buf, scores, m)?;
            for t in 0..m {
                let mut src = scores + (t * row) as u64;
                let mut dst = winners + (t * tiles * 8) as u64;
                let mut args = [
                    (&mut src as *mut u64).cast(),
                    (&mut dst as *mut u64).cast(),
                    (&mut n as *mut u32).cast(),
                ];
                self.enqueue(self.kernels[K_GREEDY], tiles as u32, 32, &mut args)?;
            }
            self.stream_sync()?;
            self.dtoh_bytes(&mut data, winners)
        })();
        // Lỗi giữa chừng: kernel đã xếp còn đọc `buf`, đợi xong rồi mới trả.
        let synced = if run.is_err() {
            self.stream_sync()
        } else {
            Ok(())
        };
        self.free_ptr(buf);
        run.and(synced)?;
        let mut out = Vec::with_capacity(m);
        for keys in data.chunks_exact(tiles * 8) {
            let key = keys
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .max()
                .unwrap_or(u64::MAX);
            if key >> 32 == u32::MAX as u64 {
                return Ok(None);
            }
            out.push(key as u32);
        }
        Ok(Some(out))
    }

    pub(crate) fn gemv_kind(
        &mut self,
        mat: DevMat,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), GpuError> {
        if x.len() != mat.cols || y.len() != mat.rows {
            return Err(GpuError::msg("GEMV lệch kích thước"));
        }
        if mat.rows == 0 {
            return Ok(());
        }
        self.bind()?;
        self.grow_x(mat.cols.saturating_mul(4))?;
        self.grow_y(mat.rows.saturating_mul(4))?;
        self.htod_bytes(self.x, f32_bytes(x))?;
        self.launch_kind(mat, self.x, self.y)?;
        self.stream_sync()?;
        self.dtoh_bytes(f32_bytes_mut(y), self.y)
    }

    /// Nhiều GEMV cùng một vector `x`: một lần HtoD, một lần đợi, một lần DtoH.
    /// Mỗi hàng tính đúng như `gemv_kind` trên từng ma trận.
    pub(crate) fn gemv_many(
        &mut self,
        mats: &[DevMat],
        x: &[f32],
        x_dev: u64,
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError> {
        // `x_dev` khác 0: `x` đã nằm trên card (mixed của HC), bỏ qua slice `x`.
        let cols = if x_dev != 0 {
            mats.first().map_or(0, |m| m.cols)
        } else {
            x.len()
        };
        if mats.len() != ys.len()
            || mats
                .iter()
                .zip(ys.iter())
                .any(|(m, y)| m.cols != cols || m.rows != y.len())
        {
            return Err(GpuError::msg("GEMV gộp lệch kích thước"));
        }
        let total: usize = mats.iter().map(|m| m.rows).sum();
        if total == 0 {
            return Ok(());
        }
        self.bind()?;
        self.grow_x(cols.saturating_mul(4))?;
        self.grow_y(total.saturating_mul(4))?;
        let xp = if x_dev != 0 {
            x_dev
        } else {
            self.htod_bytes(self.x, f32_bytes(x))?;
            self.x
        };
        let mut at = 0usize;
        for mat in mats {
            self.launch_kind(*mat, xp, self.y + (at.saturating_mul(4) as u64))?;
            at += mat.rows;
        }
        self.stream_sync()?;
        let mut all = vec![0f32; total];
        self.dtoh_bytes(f32_bytes_mut(&mut all), self.y)?;
        let mut at = 0usize;
        for y in ys.iter_mut() {
            let n = y.len();
            y.copy_from_slice(&all[at..at + n]);
            at += n;
        }
        Ok(())
    }

    /// GEMV với `x` từ host, kết quả ở lại card (`self.y`). Không đợi.
    pub(crate) fn gemv_enqueue(&mut self, mat: DevMat, x: &[f32]) -> Result<u64, GpuError> {
        if x.len() != mat.cols || mat.rows == 0 {
            return Err(GpuError::msg("GEMV lệch kích thước"));
        }
        self.bind()?;
        self.grow_x(mat.cols.saturating_mul(4))?;
        self.grow_y(mat.rows.saturating_mul(4))?;
        self.htod_bytes(self.x, f32_bytes(x))?;
        self.launch_kind(mat, self.x, self.y)?;
        Ok(self.y)
    }

    pub(super) fn launch_kind(&self, mat: DevMat, x: u64, y: u64) -> Result<(), GpuError> {
        if self.kprof.is_some() {
            self.kshape
                .set((mat.rows as u32, mat.cols as u32, 1, mat_bytes(&mat)));
        }
        let Some(rows) = u32::try_from(mat.rows).ok() else {
            return Err(GpuError::msg("quá nhiều hàng cho grid CUDA"));
        };
        let Some(cols) = u32::try_from(mat.cols).ok() else {
            return Err(GpuError::msg("quá nhiều cột cho GEMV CUDA"));
        };
        let mut pw = mat.ptr;
        let mut px = x;
        let mut py = y;
        let mut pcols = cols;
        match mat.kind {
            DevKind::Q4 | DevKind::Q6 if x.is_multiple_of(16) && mat.cols.is_multiple_of(256) => {
                self.launch_q2(mat, x, y, split_for(mat.cols))
            }
            DevKind::Q4 | DevKind::Q6 => {
                if !mat.cols.is_multiple_of(256) {
                    return Err(GpuError::msg("cột không chia hết 256"));
                }
                let func = if matches!(mat.kind, DevKind::Q4) {
                    self.kernels[K_Q4]
                } else {
                    self.kernels[K_Q6]
                };
                let mut args = [
                    std::ptr::addr_of_mut!(pw).cast::<c_void>(),
                    std::ptr::addr_of_mut!(px).cast::<c_void>(),
                    std::ptr::addr_of_mut!(py).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
                ];
                self.enqueue(func, rows, WARP, &mut args)
            }
            DevKind::F16 | DevKind::F32 => {
                let mut pesz = if matches!(mat.kind, DevKind::F16) {
                    2u32
                } else {
                    4
                };
                let mut args = [
                    std::ptr::addr_of_mut!(pw).cast::<c_void>(),
                    std::ptr::addr_of_mut!(px).cast::<c_void>(),
                    std::ptr::addr_of_mut!(py).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pesz).cast::<c_void>(),
                ];
                self.enqueue(self.kernels[K_GEMV], rows, BLOCK, &mut args)
            }
        }
    }

    /// Q4_K/Q6_K GEMV bản 2 (`gen_gemv2.py`): 4 warp mỗi khối, `split` warp chia một hàng.
    /// `x` phải căn 16 byte.
    /// Gom các GEMV của mỗi pha thành nhóm cùng loại và hình dạng, ghi bảng con trỏ của mọi
    /// nhóm vào scratch từ `off_tab` (số f32) bằng một lần copy. Phần tử không gom được
    /// (loại khác Q4_K/Q6_K, x lệch căn) thành nhóm một phần tử, chạy bằng `launch_kind`.
    /// `head = Some((off, v))`: `v` nằm ở `off` (số f32), ngay trước `off_tab`; chép chung
    /// với bảng trong một HtoD.
    pub(super) fn batch_tables(
        &self,
        phases: &[&[(DevMat, u64, u64)]],
        off_tab: usize,
        head: Option<(usize, &[f32])>,
    ) -> Result<Vec<Vec<Batch>>, GpuError> {
        let mut host: Vec<u64> = Vec::new();
        let mut plans = Vec::with_capacity(phases.len());
        for items in phases {
            let mut groups: Vec<(Vec<usize>, bool)> = Vec::new();
            for (index, (mat, x, _)) in items.iter().enumerate() {
                let batchable = matches!(mat.kind, DevKind::Q4 | DevKind::Q6)
                    && x.is_multiple_of(16)
                    && mat.cols.is_multiple_of(256);
                let found = groups.iter_mut().find(|(members, ok)| {
                    let head = items[members[0]].0;
                    *ok && batchable
                        && head.kind as u32 == mat.kind as u32
                        && head.rows == mat.rows
                        && head.cols == mat.cols
                });
                match found {
                    Some((members, _)) => members.push(index),
                    None => groups.push((vec![index], batchable)),
                }
            }
            let mut plan = Vec::with_capacity(groups.len());
            for (members, ok) in groups {
                if !ok || members.len() == 1 {
                    plan.push(Batch { members, tab: None });
                    continue;
                }
                let start = host.len();
                host.extend(members.iter().map(|&i| items[i].0.ptr));
                host.extend(members.iter().map(|&i| items[i].1));
                host.extend(members.iter().map(|&i| items[i].2));
                let tab = self.at(off_tab) + (start * 8) as u64;
                plan.push(Batch {
                    members,
                    tab: Some(tab),
                });
            }
            plans.push(plan);
        }
        let tab_bytes = host.iter().flat_map(|p| p.to_le_bytes());
        match head {
            Some((off, v)) if off + v.len() <= off_tab => {
                // Một HtoD: `v`, đệm 0 tới `off_tab`, rồi bảng con trỏ (nếu có).
                let mut bytes: Vec<u8> = Vec::with_capacity((off_tab - off) * 4 + host.len() * 8);
                bytes.extend_from_slice(f32_bytes(v));
                bytes.resize((off_tab - off) * 4, 0);
                if !host.is_empty() {
                    bytes.extend(tab_bytes);
                }
                self.htod_bytes(self.at(off), &bytes)?;
            }
            Some(_) => return Err(GpuError::msg("đầu bảng chồng lên bảng con trỏ")),
            None => {
                if !host.is_empty() {
                    let bytes: Vec<u8> = tab_bytes.collect();
                    self.htod_bytes(self.at(off_tab), &bytes)?;
                }
            }
        }
        Ok(plans)
    }

    pub(super) fn launch_batches(
        &self,
        items: &[(DevMat, u64, u64)],
        plan: &[Batch],
    ) -> Result<(), GpuError> {
        for batch in plan {
            match batch.tab {
                Some(tab) => {
                    let mat = items[batch.members[0]].0;
                    let n = batch.members.len() as u64;
                    self.launch_q2_batch(mat, tab, tab + 8 * n, tab + 16 * n, n as u32)?;
                }
                None => {
                    for &i in &batch.members {
                        let (mat, x, y) = items[i];
                        self.launch_kind(mat, x, y)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// `n` ma trận cùng loại và hình dạng `mat`; bảng con trỏ w, x, y trên device.
    pub(super) fn launch_q2_batch(
        &self,
        mat: DevMat,
        tab_w: u64,
        tab_x: u64,
        tab_y: u64,
        n: u32,
    ) -> Result<(), GpuError> {
        let (Ok(rows), Ok(cols)) = (u32::try_from(mat.rows), u32::try_from(mat.cols)) else {
            return Err(GpuError::msg("GEMV v2 quá lớn"));
        };
        let func = match mat.kind {
            DevKind::Q4 => self.kernels[K_Q4V2B],
            DevKind::Q6 => self.kernels[K_Q6V2B],
            _ => return Err(GpuError::msg("GEMV v2 chỉ nhận Q4_K/Q6_K")),
        };
        if self.kprof.is_some() {
            let bytes = mat_bytes(&mat) * u64::from(n);
            self.kshape
                .set((mat.rows as u32, mat.cols as u32, n, bytes));
        }
        let split = split_for(mat.cols);
        let mut pw = tab_w;
        let mut px = tab_x;
        let mut py = tab_y;
        let mut pcols = cols;
        let mut prows = rows;
        let mut psplit = split;
        let mut args = [
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
            std::ptr::addr_of_mut!(prows).cast::<c_void>(),
            std::ptr::addr_of_mut!(psplit).cast::<c_void>(),
        ];
        let rows_per_block = 4 / split;
        self.enqueue_2d(func, rows.div_ceil(rows_per_block), n, 128, &mut args)
    }

    /// Như `launch_q2` nhưng `y[r] = acc·scale`, rồi `silu` khi `r < rank` (`scale_silu` gộp).
    pub(super) fn launch_q2_ss(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        split: u32,
        rank: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        if !matches!(split, 1 | 2 | 4) || !mat.cols.is_multiple_of(256) || !x.is_multiple_of(16) {
            return Err(GpuError::msg("GEMV v2: split, cột hoặc căn x không hợp lệ"));
        }
        let (Ok(rows), Ok(cols), Ok(rank)) = (
            u32::try_from(mat.rows),
            u32::try_from(mat.cols),
            u32::try_from(rank),
        ) else {
            return Err(GpuError::msg("GEMV v2 quá lớn"));
        };
        let func = match mat.kind {
            DevKind::Q4 => self.kernels[K_Q4V2SS],
            DevKind::Q6 => self.kernels[K_Q6V2SS],
            _ => return Err(GpuError::msg("GEMV v2 chỉ nhận Q4_K/Q6_K")),
        };
        if self.kprof.is_some() {
            self.kshape.set((rows, cols, 1, mat_bytes(&mat)));
        }
        let mut pw = mat.ptr;
        let mut px = x;
        let mut py = y;
        let mut pcols = cols;
        let mut prows = rows;
        let mut psplit = split;
        let mut prank = rank;
        let mut pscale = scale;
        let mut args = [
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
            std::ptr::addr_of_mut!(prows).cast::<c_void>(),
            std::ptr::addr_of_mut!(psplit).cast::<c_void>(),
            std::ptr::addr_of_mut!(prank).cast::<c_void>(),
            std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
        ];
        let rows_per_block = 4 / split;
        self.enqueue(func, rows.div_ceil(rows_per_block), 128, &mut args)
    }

    /// Bước 9: `ys[i]` (`[m, rows_i]`) = `mats[i]` nhân từng vector `x` đã ở card (vector
    /// `t` ở `base + t * stride` f32, căn 16 byte), cùng kernel GEMV như `gemv_many` nên
    /// trùng từng bit; đợi card một lần rồi đọc về. Buffer riêng, giải phóng trước khi trả.
    pub(crate) fn gemv_rows_dev(
        &mut self,
        mats: &[DevMat],
        (base, stride, m): (u64, usize, usize),
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError> {
        let Some(cols) = mats.first().map(|mat| mat.cols) else {
            return Ok(());
        };
        if m == 0
            || mats.len() != ys.len()
            || !base.is_multiple_of(16)
            || !(stride * 4).is_multiple_of(16)
            || mats
                .iter()
                .zip(ys.iter())
                .any(|(mat, y)| mat.cols != cols || y.len() != m * mat.rows)
        {
            return Err(GpuError::msg("GEMV theo hàng lệch kích thước"));
        }
        self.bind()?;
        let pad = |n: usize| (n * 4).next_multiple_of(256);
        let total: usize = ys.iter().map(|y| pad(y.len())).sum();
        let buf = self.alloc(total)?;
        let run = self.gemv_rows_in(buf, mats, (base, stride, m), ys);
        let synced = self.stream_sync();
        self.free_ptr(buf);
        run.and(synced)
    }

    fn gemv_rows_in(
        &self,
        buf: u64,
        mats: &[DevMat],
        (base, stride, m): (u64, usize, usize),
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError> {
        let pad = |n: usize| (n * 4).next_multiple_of(256) as u64;
        let mut off = 0u64;
        for (mat, y) in mats.iter().zip(ys.iter()) {
            if matches!(mat.kind, DevKind::F16 | DevKind::F32)
                && super::super::dense_stage() >= 5
                && m <= 65535
                && u32::try_from(stride * m).is_ok()
                && u32::try_from(y.len()).is_ok()
            {
                let mut w = mat.ptr;
                let mut x = base;
                let mut dst = buf + off;
                let mut cols = mat.cols as u32;
                let mut size = if matches!(mat.kind, DevKind::F16) {
                    2u32
                } else {
                    4u32
                };
                let mut xs = stride as u32;
                let mut rows = mat.rows as u32;
                let mut args = [
                    std::ptr::addr_of_mut!(w).cast::<c_void>(),
                    std::ptr::addr_of_mut!(x).cast::<c_void>(),
                    std::ptr::addr_of_mut!(dst).cast::<c_void>(),
                    std::ptr::addr_of_mut!(cols).cast::<c_void>(),
                    std::ptr::addr_of_mut!(size).cast::<c_void>(),
                    std::ptr::addr_of_mut!(xs).cast::<c_void>(),
                    std::ptr::addr_of_mut!(rows).cast::<c_void>(),
                ];
                self.enqueue_2d(self.kernels[K_GEMV_ROWS], rows, m as u32, BLOCK, &mut args)?;
            } else {
                for t in 0..m {
                    let x = base + (t * stride * 4) as u64;
                    self.launch_kind(*mat, x, buf + off + (t * mat.rows * 4) as u64)?;
                }
            }
            off += pad(y.len());
        }
        self.stream_sync()?;
        let mut off = 0u64;
        for y in ys.iter_mut() {
            let len = y.len();
            self.dtoh_bytes(f32_bytes_mut(y), buf + off)?;
            off += pad(len);
        }
        Ok(())
    }

    /// Bước 7: `ys[i] = mats[i] · xs` cho `m = xs.len() / cols` vector host (Q4_K/Q6_K,
    /// `q4gemm8`/`q6gemm8`), đợi card rồi đọc kết quả. Buffer riêng, giải phóng trước khi trả.
    pub(crate) fn gemm_host(
        &mut self,
        mats: &[DevMat],
        xs: &[f32],
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError> {
        let Some(cols) = mats.first().map(|mat| mat.cols) else {
            return Ok(());
        };
        if cols == 0 || !xs.len().is_multiple_of(cols) || mats.len() != ys.len() {
            return Err(GpuError::msg("GEMM host lệch kích thước"));
        }
        let m = xs.len() / cols;
        for (mat, y) in mats.iter().zip(ys.iter()) {
            if mat.cols != cols || y.len() != m * mat.rows {
                return Err(GpuError::msg("GEMM host lệch kích thước"));
            }
        }
        self.bind()?;
        let pad = |n: usize| (n * 4).next_multiple_of(256);
        let total = pad(xs.len()) + ys.iter().map(|y| pad(y.len())).sum::<usize>();
        let buf = self.alloc(total)?;
        let run = self.gemm_host_in(buf, mats, xs, m, ys);
        self.free_ptr(buf);
        run
    }

    fn gemm_host_in(
        &self,
        buf: u64,
        mats: &[DevMat],
        xs: &[f32],
        m: usize,
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError> {
        let pad = |n: usize| (n * 4).next_multiple_of(256) as u64;
        self.htod_bytes(buf, f32_bytes(xs))?;
        let mut off = pad(xs.len());
        for (mat, y) in mats.iter().zip(ys.iter()) {
            self.launch_q2_multi(*mat, buf, buf + off, m)?;
            off += pad(y.len());
        }
        self.stream_sync()?;
        let mut off = pad(xs.len());
        for y in ys.iter_mut() {
            let len = y.len();
            self.dtoh_bytes(f32_bytes_mut(y), buf + off)?;
            off += pad(len);
        }
        Ok(())
    }

    /// Q4_K/Q6_K nhân `m` vector một lần (`q4gemm8`/`q6gemm8`): x `[m, cols]`, y `[m, rows]`.
    /// Mỗi khối lượng tử đọc một lần cho 8 vector; từng vector trùng từng bit với `launch_q2`.
    pub(super) fn launch_q2_multi(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        m: usize,
    ) -> Result<(), GpuError> {
        let split = split_for(mat.cols);
        if !mat.cols.is_multiple_of(256) || !x.is_multiple_of(16) {
            return Err(GpuError::msg("GEMM v2: cột hoặc căn x không hợp lệ"));
        }
        let (Ok(rows), Ok(cols), Ok(count)) = (
            u32::try_from(mat.rows),
            u32::try_from(mat.cols),
            u32::try_from(m),
        ) else {
            return Err(GpuError::msg("GEMM v2 quá lớn"));
        };
        let func = match mat.kind {
            DevKind::Q4 => self.kernels[K_Q4M],
            DevKind::Q6 => self.kernels[K_Q6M],
            _ => return Err(GpuError::msg("GEMM v2 chỉ nhận Q4_K/Q6_K")),
        };
        let mut pw = mat.ptr;
        let mut px = x;
        let mut py = y;
        let mut pcols = cols;
        let mut prows = rows;
        let mut psplit = split;
        let mut pm = count;
        let mut args = [
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
            std::ptr::addr_of_mut!(prows).cast::<c_void>(),
            std::ptr::addr_of_mut!(psplit).cast::<c_void>(),
            std::ptr::addr_of_mut!(pm).cast::<c_void>(),
        ];
        let rows_per_block = 4 / split;
        self.enqueue_2d(
            func,
            rows.div_ceil(rows_per_block),
            count.div_ceil(MULTI_TILE),
            128,
            &mut args,
        )
    }

    pub(super) fn launch_q2(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        split: u32,
    ) -> Result<(), GpuError> {
        if !matches!(split, 1 | 2 | 4) || !mat.cols.is_multiple_of(256) || !x.is_multiple_of(16) {
            return Err(GpuError::msg("GEMV v2: split, cột hoặc căn x không hợp lệ"));
        }
        let (Ok(rows), Ok(cols)) = (u32::try_from(mat.rows), u32::try_from(mat.cols)) else {
            return Err(GpuError::msg("GEMV v2 quá lớn"));
        };
        let func = match mat.kind {
            DevKind::Q4 => self.kernels[K_Q4V2],
            DevKind::Q6 => self.kernels[K_Q6V2],
            _ => return Err(GpuError::msg("GEMV v2 chỉ nhận Q4_K/Q6_K")),
        };
        if self.kprof.is_some() {
            self.kshape
                .set((mat.rows as u32, mat.cols as u32, 1, mat_bytes(&mat)));
        }
        let mut pw = mat.ptr;
        let mut px = x;
        let mut py = y;
        let mut pcols = cols;
        let mut prows = rows;
        let mut psplit = split;
        let mut args = [
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
            std::ptr::addr_of_mut!(prows).cast::<c_void>(),
            std::ptr::addr_of_mut!(psplit).cast::<c_void>(),
        ];
        let rows_per_block = 4 / split;
        self.enqueue(func, rows.div_ceil(rows_per_block), 128, &mut args)
    }
}
