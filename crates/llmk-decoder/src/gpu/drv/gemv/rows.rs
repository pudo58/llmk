//! GEMV nhiều hàng/nhiều token: Q2 theo lô, `gemv_rows`, GEMM host và GEMM chia K.

use super::*;

/// GEMV/GEMM nhiều hàng, nhiều vector.
pub(crate) trait GemvRowsOps {
    /// `n` ma trận cùng loại và hình dạng `mat`; bảng con trỏ w, x, y trên device.
    fn launch_q2_batch(
        &self,
        mat: DevMat,
        tab_w: u64,
        tab_x: u64,
        tab_y: u64,
        n: u32,
    ) -> Result<(), GpuError>;

    /// Như `launch_q2` nhưng `y[r] = acc·scale`, rồi `silu` khi `r < rank` (`scale_silu` gộp).
    fn launch_q2_ss(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        split: u32,
        rank: usize,
        scale: f32,
    ) -> Result<(), GpuError>;

    /// Bước 9: `ys[i]` (`[m, rows_i]`) = `mats[i]` nhân từng vector `x` đã ở card (vector
    /// `t` ở `base + t * stride` f32, căn 16 byte), cùng kernel GEMV như `gemv_many` nên
    /// trùng từng bit; đợi card một lần rồi đọc về. Buffer riêng, giải phóng trước khi trả.
    fn gemv_rows_dev(
        &mut self,
        mats: &[DevMat],
        base_stride_m: (u64, usize, usize),
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError>;

    /// Mỗi đầu ra giữ nguyên 128 dãy cột và cây cộng FP32 của gemv_rows.
    fn launch_rows(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        stride: usize,
        m: usize,
    ) -> Result<(), GpuError>;

    fn rows_impl(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        stride: usize,
        m: usize,
        tile: bool,
    ) -> Result<(), GpuError>;

    fn gemv_rows_in(
        &self,
        buf: u64,
        mats: &[DevMat],
        base_stride_m: (u64, usize, usize),
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError>;

    /// Bước 7: `ys[i] = mats[i] · xs` cho `m = xs.len() / cols` vector host (Q4_K/Q6_K,
    /// `q4gemm8`/`q6gemm8`), đợi card rồi đọc kết quả. Buffer riêng, giải phóng trước khi trả.
    fn gemm_host(
        &mut self,
        mats: &[DevMat],
        xs: &[f32],
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError>;

    fn gemm_host_in(
        &self,
        buf: u64,
        mats: &[DevMat],
        xs: &[f32],
        m: usize,
        ys: &mut [&mut [f32]],
    ) -> Result<(), GpuError>;

    /// Q4_K/Q6_K nhân `m` vector một lần (`q4gemm8`/`q6gemm8`): x `[m, cols]`, y `[m, rows]`.
    /// Mỗi khối lượng tử đọc một lần cho 8 vector (2 vector khi `m` ≤ 2); từng vector trùng từng bit
    /// với `launch_q2`.
    fn launch_q2_multi(&self, mat: DevMat, x: u64, y: u64, m: usize) -> Result<(), GpuError>;

    /// Đối chứng FP32 chỉ đổi thứ tự cộng (`q4gemm_sk`/`q6gemm_sk`, `hc_reord.ptx`) cho
    /// `LLMK_GPU_HC_MMA=6/7/8`: giải lượng tử Q4_K/Q6_K và tích khối-làn nguyên bản như
    /// `q4gemm8`/`q6gemm8`, chỉ đổi phân đoạn split-K liền nhau và thứ tự cộng reduce.
    fn launch_q2_reord(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        m: usize,
        split_cap: u32,
    ) -> Result<(), GpuError>;

    fn launch_q2(&self, mat: DevMat, x: u64, y: u64, split: u32) -> Result<(), GpuError>;
}

impl GemvRowsOps for Device {
    fn launch_q2_batch(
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

    fn launch_q2_ss(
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

    fn gemv_rows_dev(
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
        if self.batch_tmp != 0 {
            // `cuMemFree` đợi mọi DMA đang chạy, nên trong lô prefill giữ vùng này tới cuối lô.
            if self.rows_tmp.1 < total {
                let old = std::mem::take(&mut self.rows_tmp);
                self.free_ptr(old.0);
                self.rows_tmp = (self.alloc(total)?, total);
            }
            let run = self.gemv_rows_in(self.rows_tmp.0, mats, (base, stride, m), ys);
            return run.map_err(super::super::no_retry);
        }
        let buf = self.alloc(total)?;
        let run = self.gemv_rows_in(buf, mats, (base, stride, m), ys);
        let synced = self.stream_sync();
        self.free_ptr(buf);
        // R8i: chỉ OOM của `alloc` ở trên được thử lại; sau launch thì không.
        run.and(synced).map_err(super::super::no_retry)
    }

    fn launch_rows(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        stride: usize,
        m: usize,
    ) -> Result<(), GpuError> {
        // `tile = false` chỉ còn làm chuẩn so bit trong test.
        self.rows_impl(mat, x, y, stride, m, true)
    }

    fn rows_impl(
        &self,
        mat: DevMat,
        mut x: u64,
        mut y: u64,
        stride: usize,
        m: usize,
        tile: bool,
    ) -> Result<(), GpuError> {
        macro_rules! args {
            ($($p:ident),+ $(,)?) => { [$(std::ptr::addr_of_mut!($p).cast::<c_void>()),+] };
        }
        let mut w = mat.ptr;
        let mut xs = stride as u32;
        let mut rows = mat.rows as u32;
        let mut cols = mat.cols as u32;
        let mut n = m as u32;
        let mut size = if matches!(mat.kind, DevKind::F16) {
            2u32
        } else {
            4u32
        };
        if self.kprof.is_some() {
            self.kshape.set((rows, cols, n, mat_bytes(&mat)));
        }
        if matches!(mat.kind, DevKind::Q8) {
            // Cùng chọn tile/gemv_rows như F16, kernel Q8_0 cùng thứ tự cộng nên trùng bit.
            if !mat.cols.is_multiple_of(32) {
                return Err(GpuError::msg("cột Q8_0 không chia hết 32"));
            }
            return if cols == 2048 && rows.is_multiple_of(4) && m >= 4 && tile {
                self.enqueue_2d(
                    self.kernels[K_Q8_TILE],
                    rows / 4,
                    n.div_ceil(4),
                    BLOCK,
                    &mut args![w, x, y, xs, rows, n],
                )
            } else {
                self.enqueue_2d(
                    self.kernels[K_Q8GEMV_ROWS],
                    rows,
                    n,
                    BLOCK,
                    &mut args![w, x, y, cols, xs, rows],
                )
            };
        }
        if cols == 2048 && rows.is_multiple_of(4) && m >= 4 && tile {
            let k = if size == 2 { K_TILE_F16 } else { K_TILE_F32 };
            self.enqueue_2d(
                self.kernels[k],
                rows / 4,
                n.div_ceil(4),
                BLOCK,
                &mut args![w, x, y, xs, rows, n],
            )
        } else {
            self.enqueue_2d(
                self.kernels[K_GEMV_ROWS],
                rows,
                n,
                BLOCK,
                &mut args![w, x, y, cols, size, xs, rows],
            )
        }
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
            if matches!(mat.kind, DevKind::F16 | DevKind::F32 | DevKind::Q8)
                && super::super::super::dense_stage() >= 5
                && m <= 65535
                && u32::try_from(stride * m).is_ok()
                && u32::try_from(y.len()).is_ok()
            {
                self.launch_rows(*mat, base, buf + off, stride, m)?;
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

    fn gemm_host(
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
        // R8i: chỉ OOM của `alloc` ở trên được thử lại; sau chép/launch thì không.
        run.map_err(super::super::no_retry)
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

    fn launch_q2_multi(&self, mat: DevMat, x: u64, y: u64, m: usize) -> Result<(), GpuError> {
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
        // Mục 3: Q4_K đi `q4gemmr` (mỗi warp 4 hàng), cùng bit với `q4gemm8`.
        // Lô 1–2 vector: khối 2 vector (`q4gemm2`/`q6gemm2`), cùng bit, ít thanh ghi hơn.
        let small = m <= 2;
        let (func, rows_per_block) = match (mat.kind, small) {
            (DevKind::Q4, true) => (self.kernels[K_Q4M2], 4 / split),
            (DevKind::Q6, true) => (self.kernels[K_Q6M2], 4 / split),
            (DevKind::Q4, false) => (self.kernels[K_Q4R], 4 / split * GEMM_R_ROWS),
            (DevKind::Q6, false) => (self.kernels[K_Q6M], 4 / split),
            _ => return Err(GpuError::msg("GEMM v2 chỉ nhận Q4_K/Q6_K")),
        };
        let tile = if small { 2 } else { MULTI_TILE };
        if self.kprof.is_some() {
            // Cột thứ ba của kprof là số vector `m`; byte là trọng số đọc một lần.
            self.kshape.set((rows, cols, count, mat_bytes(&mat)));
        }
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
        self.enqueue_2d(
            func,
            rows.div_ceil(rows_per_block),
            count.div_ceil(tile),
            128,
            &mut args,
        )
    }

    fn launch_q2_reord(
        &self,
        mat: DevMat,
        x: u64,
        y: u64,
        m: usize,
        split_cap: u32,
    ) -> Result<(), GpuError> {
        if mat.cols == 0 || !mat.cols.is_multiple_of(256) || !x.is_multiple_of(16) {
            return Err(GpuError::msg(
                "GEMM FP32 reord: cột hoặc căn x không hợp lệ",
            ));
        }
        let (Ok(rows), Ok(cols), Ok(count)) = (
            u32::try_from(mat.rows),
            u32::try_from(mat.cols),
            u32::try_from(m),
        ) else {
            return Err(GpuError::msg("GEMM FP32 reord quá lớn"));
        };
        let (func, block_threads) = match mat.kind {
            DevKind::Q4 => (self.kernels[K_Q4_SK], 256u32),
            DevKind::Q6 => (self.kernels[K_Q6_SK], 128u32),
            _ => return Err(GpuError::msg("GEMM FP32 reord chỉ nhận Q4_K/Q6_K")),
        };
        if self.kprof.is_some() {
            self.kshape.set((rows, cols, count, mat_bytes(&mat)));
        }
        let split = hc_fp32_splits(mat.cols).min(split_cap);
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
        let rows_per_block = 8 / split;
        self.enqueue_2d(
            func,
            rows.div_ceil(rows_per_block),
            count.div_ceil(MULTI_TILE),
            block_threads,
            &mut args,
        )
    }

    fn launch_q2(&self, mat: DevMat, x: u64, y: u64, split: u32) -> Result<(), GpuError> {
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
