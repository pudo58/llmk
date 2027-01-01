//! GEMV trên card: F16/F32/Q4_K/Q6_K, kernel v2 và GEMV gộp nhiều ma trận.

use super::*;

mod rows;
pub(crate) use rows::GemvRowsOps;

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
pub(crate) struct Batch {
    pub(super) members: Vec<usize>,
    pub(super) tab: Option<u64>,
}

/// GEMV một vector và nhiều GEMV cùng đầu vào.
pub(crate) trait GemvOps {
    /// Giải Q4_K (`kind` 0) hoặc Q6_K (`kind` 1) vào scratch f16 và trả con trỏ đó.
    #[cfg(test)]
    fn quant_f16(&mut self, raw: u64, rows: usize, cols: usize, kind: u32)
    -> Result<u64, GpuError>;

    #[cfg(test)]
    fn dequant_device(
        &mut self,
        src: u64,
        dst: u64,
        blocks: u32,
        kind: u32,
    ) -> Result<(), GpuError>;

    fn greedy(&mut self, mat: DevMat, x: &[f32]) -> Result<Option<u32>, GpuError>;

    /// D5: argmax của `mat · x` cho `m = xs.len() / cols` vector host bằng một GEMM và `m` lượt
    /// `greedy_tile`; chỉ tải về khoá thắng của từng tile. `None`: kiểu ma trận không có GEMM,
    /// thiếu VRAM cho buffer tạm, hoặc có NaN (caller dùng đường từng vector).
    fn greedy_many(&mut self, mat: DevMat, xs: &[f32]) -> Result<Option<Vec<u32>>, GpuError>;

    fn gemv_kind(&mut self, mat: DevMat, x: &[f32], y: &mut [f32]) -> Result<(), GpuError>;

    /// Nhiều GEMV cùng một vector `x`: một lần HtoD, một lần đợi, một lần DtoH.
    /// Mỗi hàng tính đúng như `gemv_kind` trên từng ma trận.
    fn gemv_many(
        &mut self,
        mats: &[DevMat],
        x: &[f32],
        x_dev: u64,
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError>;

    /// GEMV với `x` từ host, kết quả ở lại card (`self.y`). Không đợi.
    fn gemv_enqueue(&mut self, mat: DevMat, x: &[f32]) -> Result<u64, GpuError>;

    fn launch_kind(&self, mat: DevMat, x: u64, y: u64) -> Result<(), GpuError>;

    /// `launch_kind` cho các ma trận cùng đọc `x`. Ma trận nằm liền nhau trong VRAM và có đầu ra liền nhau thì
    /// chạy chung một lượt; mỗi hàng vẫn tính như cũ nên trùng bit.
    fn launch_joined(&self, items: &[(DevMat, u64)], x: u64) -> Result<(), GpuError>;

    /// Q4_K/Q6_K GEMV bản 2 (`gemv2_vec.py`): 4 warp mỗi khối, `split` warp chia một hàng.
    /// `x` phải căn 16 byte.
    /// Gom các GEMV của mỗi pha thành nhóm cùng loại và hình dạng, ghi bảng con trỏ của mọi
    /// nhóm vào scratch từ `off_tab` (số f32) bằng một lần copy. Phần tử không gom được
    /// (loại khác Q4_K/Q6_K, x lệch căn) thành nhóm một phần tử, chạy bằng `launch_kind`.
    /// `head = Some((off, v))`: `v` nằm ở `off` (số f32), ngay trước `off_tab`; chép chung
    /// với bảng trong một HtoD.
    fn batch_tables(
        &self,
        phases: &[&[(DevMat, u64, u64)]],
        off_tab: usize,
        head: Option<(usize, &[f32])>,
    ) -> Result<Vec<Vec<Batch>>, GpuError>;

    fn launch_batches(&self, items: &[(DevMat, u64, u64)], plan: &[Batch]) -> Result<(), GpuError>;
}

impl GemvOps for Device {
    #[cfg(test)]
    fn quant_f16(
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
    fn dequant_device(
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
        let mut args = args![psrc, pdst, pkind];
        self.enqueue(self.kernels[K_DEQUANT], blocks, DEQUANT_BLOCK, &mut args)?;
        self.stream_sync()
    }

    fn greedy(&mut self, mat: DevMat, x: &[f32]) -> Result<Option<u32>, GpuError> {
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

    fn greedy_many(&mut self, mat: DevMat, xs: &[f32]) -> Result<Option<Vec<u32>>, GpuError> {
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

    fn gemv_kind(&mut self, mat: DevMat, x: &[f32], y: &mut [f32]) -> Result<(), GpuError> {
        if x.len() != mat.cols || y.len() != mat.rows {
            return Err(GpuError::msg(llmk_env::tr!(
                "GEMV lệch kích thước",
                "GEMV size mismatch"
            )));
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

    fn gemv_many(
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
            return Err(GpuError::msg(llmk_env::tr!(
                "GEMV gộp lệch kích thước",
                "combined GEMV size mismatch"
            )));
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

    fn gemv_enqueue(&mut self, mat: DevMat, x: &[f32]) -> Result<u64, GpuError> {
        if x.len() != mat.cols || mat.rows == 0 {
            return Err(GpuError::msg(llmk_env::tr!(
                "GEMV lệch kích thước",
                "GEMV size mismatch"
            )));
        }
        self.bind()?;
        self.grow_x(mat.cols.saturating_mul(4))?;
        self.grow_y(mat.rows.saturating_mul(4))?;
        self.htod_bytes(self.x, f32_bytes(x))?;
        self.launch_kind(mat, self.x, self.y)?;
        Ok(self.y)
    }

    fn launch_kind(&self, mat: DevMat, x: u64, y: u64) -> Result<(), GpuError> {
        if self.kprof.is_some() {
            self.kshape
                .set((mat.rows as u32, mat.cols as u32, 1, mat_bytes(&mat)));
        }
        let Some(rows) = u32::try_from(mat.rows).ok() else {
            return Err(GpuError::msg(llmk_env::tr!(
                "quá nhiều hàng cho grid CUDA",
                "too many rows for the CUDA grid"
            )));
        };
        let Some(cols) = u32::try_from(mat.cols).ok() else {
            return Err(GpuError::msg(llmk_env::tr!(
                "quá nhiều cột cho GEMV CUDA",
                "too many columns for CUDA GEMV"
            )));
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
                    return Err(GpuError::msg(llmk_env::tr!(
                        "cột không chia hết 256",
                        "columns not divisible by 256"
                    )));
                }
                let func = if matches!(mat.kind, DevKind::Q4) {
                    self.kernels[K_Q4]
                } else {
                    self.kernels[K_Q6]
                };
                let mut args = args![pw, px, py, pcols];
                self.enqueue(func, rows, WARP, &mut args)
            }
            DevKind::Q8 => {
                if !mat.cols.is_multiple_of(32) {
                    return Err(GpuError::msg(llmk_env::tr!(
                        "cột Q8_0 không chia hết 32",
                        "Q8_0 columns not divisible by 32"
                    )));
                }
                let mut args = args![pw, px, py, pcols];
                self.enqueue(self.kernels[K_Q8GEMV], rows, BLOCK, &mut args)
            }
            DevKind::F16 | DevKind::F32 => {
                let mut pesz = if matches!(mat.kind, DevKind::F16) {
                    2u32
                } else {
                    4
                };
                let mut args = args![pw, px, py, pcols, pesz];
                self.enqueue(self.kernels[K_GEMV], rows, BLOCK, &mut args)
            }
        }
    }

    fn launch_joined(&self, items: &[(DevMat, u64)], x: u64) -> Result<(), GpuError> {
        let next = |(a, ya): &(DevMat, u64), (b, yb): &(DevMat, u64)| {
            matches!(a.kind, DevKind::Q4 | DevKind::Q6)
                && a.kind as u32 == b.kind as u32
                && a.cols == b.cols
                && a.ptr + mat_bytes(a) == b.ptr
                && ya + (a.rows * 4) as u64 == *yb
        };
        for run in items.chunk_by(next) {
            let (mut mat, y) = run[0];
            mat.rows = run.iter().map(|(m, _)| m.rows).sum();
            self.launch_kind(mat, x, y)?;
        }
        Ok(())
    }

    fn batch_tables(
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
            Some(_) => {
                return Err(GpuError::msg(llmk_env::tr!(
                    "đầu bảng chồng lên bảng con trỏ",
                    "table head overlaps the pointer table"
                )));
            }
            None => {
                if !host.is_empty() {
                    let bytes: Vec<u8> = tab_bytes.collect();
                    self.htod_bytes(self.at(off_tab), &bytes)?;
                }
            }
        }
        Ok(plans)
    }

    fn launch_batches(&self, items: &[(DevMat, u64, u64)], plan: &[Batch]) -> Result<(), GpuError> {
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
}
