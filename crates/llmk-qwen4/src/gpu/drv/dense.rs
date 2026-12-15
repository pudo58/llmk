//! Prefill: W[N,K] và X[M,K] f16, tích lũy và đầu ra f32.
use super::super::DenseBatch;
use super::*;
pub(super) use llmk_consts::qwen4::gpu::drv::dense::GROUP_CAP;
use llmk_consts::qwen4::gpu::drv::dense::{PROJ_W, QKVZ_W, SPLIT_LO_ALPHA};

macro_rules! args {
    ($($p:ident),+ $(,)?) => { [$(std::ptr::addr_of_mut!($p).cast::<c_void>()),+] };
}

/// Workspace và GEMM của đường dense (prefill theo lô).
pub(crate) trait DenseOps {
    fn expand_dense(&self, mat: DevMat, dst: u64) -> Result<(), GpuError>;

    /// Giải lượng tử Q4_K/Q6_K và tách thành hai ma trận FP16 `(W_hi, W_lo_scaled)` với
    /// `W ≈ W_hi + 2^-11 · W_lo_scaled` (`dequant_split`).
    fn expand_dense_split(&self, mat: DevMat, dst_hi: u64, dst_lo: u64) -> Result<(), GpuError>;

    /// x16 chứa đủ hàng đệm tới bội 64. K chia hết 256, N chia hết tile_n (64 hoặc 256).
    #[allow(clippy::too_many_arguments)]
    fn dense(
        &self,
        x: u64,
        stride: usize,
        w: u64,
        y: u64,
        x16: u64,
        rows: usize,
        cols: usize,
        width: usize,
        wide: bool,
    ) -> Result<(), GpuError>;

    /// Như `dense`, nhưng ghi hình dạng `(N, K, M)` vào `kprof` để tách phép chiếu HC MMA.
    #[allow(clippy::too_many_arguments)]
    fn dense_shaped(
        &self,
        x: u64,
        stride: usize,
        w: u64,
        y: u64,
        x16: u64,
        rows: usize,
        cols: usize,
        width: usize,
        wide: bool,
    ) -> Result<(), GpuError>;

    /// Prefill HC tách FP16 hi+lo tích lũy FP32 (Ootomo & Yokota 2022 / Dekker-Ozaki):
    /// - `w_lo == None` (chế độ 3/4): 2 MMA `W_hi·x_hi + 2^-11·(W_hi·x_lo)`.
    /// - `w_lo == Some` (chế độ 5): 3 MMA `W_hi·x_hi + 2^-11·(W_hi·x_lo + W_lo·x_hi)`.
    /// - `split_k == Some((part, splits))`: chia K thành `splits` đoạn bằng `mma_proj_splitk`
    ///   rồi cộng tất định bằng `mma_splitk_reduce`.
    ///
    /// Ghi `kshape = (N, K, term, bytes)` với `term` = 1 (`hi*hi`), 2 (`hi*lo`), 3 (`lo*hi`) để
    /// `kprof` tách được từng MMA.
    #[allow(clippy::too_many_arguments)]
    fn dense_split_shaped(
        &self,
        x: u64,
        stride: usize,
        w_hi_w_lo: (u64, Option<u64>),
        y: u64,
        x_hi_x_lo: (u64, u64),
        rows_cols_width: (usize, usize, usize),
        split_k: Option<(u64, usize)>,
    ) -> Result<(), GpuError>;

    #[allow(clippy::too_many_arguments)]
    fn dense_in(
        &self,
        x: u64,
        stride: usize,
        w: u64,
        y: u64,
        x16: u64,
        rows: usize,
        cols: usize,
        width: usize,
        wide: bool,
        shaped: bool,
    ) -> Result<(), GpuError>;

    fn dense_bytes(plan: &DenseBatch) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn dense_ba(
        &mut self,
        beta: DevMat,
        x: u64,
        ba: u64,
        n: usize,
        host: &mut [f32],
        plan: &DenseBatch,
        qkv_proj: [DevMat; 2],
    ) -> Result<(), GpuError>;

    /// Chỉ chia activation theo cửa sổ. Giải lượng tử hai ma trận một lần mỗi lớp.
    #[allow(clippy::too_many_arguments)]
    fn dense_delta(
        &mut self,
        plan: &DenseBatch,
        qkv_proj: [DevMat; 2],
        x: u64,
        ba: u64,
        gb: &[f32],
        conv: u64,
        hist: u64,
        state: u64,
        norm: u64,
        eps: f32,
        out: u64,
    ) -> Result<(), GpuError>;

    /// r chứa [M,4096] đầu ra và [M,8192] tạm cho QK/V.
    #[allow(clippy::too_many_arguments)]
    fn delta_window(
        &self,
        stage: u8,
        m: usize,
        raw: u64,
        ba: u64,
        conv: u64,
        hist: u64,
        state: u64,
        norm: u64,
        eps: f32,
        r: u64,
    ) -> Result<(), GpuError>;
}

impl DenseOps for Device {
    fn expand_dense(&self, mat: DevMat, dst: u64) -> Result<(), GpuError> {
        let kind = match mat.kind {
            DevKind::Q4 => 0,
            DevKind::Q6 => 1,
            _ => return Err(GpuError::msg("dense cần Q4_K/Q6_K")),
        };
        self.launch_dequant(mat.ptr, dst, (mat.rows * mat.cols / 256) as u32, kind)
    }

    fn expand_dense_split(&self, mat: DevMat, dst_hi: u64, dst_lo: u64) -> Result<(), GpuError> {
        let kind = match mat.kind {
            DevKind::Q4 => 0,
            DevKind::Q6 => 1,
            _ => return Err(GpuError::msg("dense cần Q4_K/Q6_K")),
        };
        let mut psrc = mat.ptr;
        let mut phi = dst_hi;
        let mut plo = dst_lo;
        let mut pkind = kind;
        self.enqueue(
            self.kernels[K_DEQUANT_SPLIT],
            (mat.rows * mat.cols / 256) as u32,
            DEQUANT_BLOCK,
            &mut args![psrc, phi, plo, pkind],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dense(
        &self,
        x: u64,
        stride: usize,
        w: u64,
        y: u64,
        x16: u64,
        rows: usize,
        cols: usize,
        width: usize,
        wide: bool,
    ) -> Result<(), GpuError> {
        self.dense_in(x, stride, w, y, x16, rows, cols, width, wide, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_shaped(
        &self,
        x: u64,
        stride: usize,
        w: u64,
        y: u64,
        x16: u64,
        rows: usize,
        cols: usize,
        width: usize,
        wide: bool,
    ) -> Result<(), GpuError> {
        self.dense_in(x, stride, w, y, x16, rows, cols, width, wide, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_split_shaped(
        &self,
        mut x: u64,
        stride: usize,
        (w_hi, w_lo): (u64, Option<u64>),
        y: u64,
        (mut x_hi, mut x_lo): (u64, u64),
        (rows, cols, width): (usize, usize, usize),
        split_k: Option<(u64, usize)>,
    ) -> Result<(), GpuError> {
        const TILE_M: usize = 64;
        const TILE_N: usize = 64;
        if rows == 0
            || rows > 32768
            || stride < width
            || !stride.is_multiple_of(2)
            || !width.is_multiple_of(256)
            || !cols.is_multiple_of(TILE_N)
        {
            return Err(GpuError::msg("dense split lệch kích thước"));
        }
        let mut m = rows as u32;
        let n = cols as u32;
        let mut k = width as u32;
        let mut s = stride as u32;
        if self.kprof.is_some() {
            self.kshape.set((n, k, m, (rows * width * 4) as u64));
        }
        self.enqueue_2d(
            self.kernels[K_CAST_ROWS_SPLIT],
            k / 256,
            rows.next_multiple_of(TILE_M) as u32,
            128,
            &mut args![x, x_hi, x_lo, m, k, s],
        )?;

        let gx = rows.div_ceil(TILE_M) as u32;
        let gy = n / TILE_N as u32;
        let w_bytes = (cols * width * 2) as u64;

        let run_pass =
            |mut xa: u64, mut wb: u64, term: u32, alpha: f32, acc: bool| -> Result<(), GpuError> {
                let (mut py, mut pm, mut pn, mut pk) = (y, rows as u32, cols as u32, width as u32);
                if let Some((mut part, splits)) = split_k {
                    if splits <= 1 || !width.is_multiple_of(splits * 16) {
                        return Err(GpuError::msg("split-K lệch kích thước"));
                    }
                    let mut k_seg = (width / splits) as u32;
                    let mut splits_u32 = splits as u32;
                    if self.kprof.is_some() {
                        self.kshape.set((pn, pk, term, w_bytes));
                    }
                    self.enqueue_3d(
                        self.kernels[K_MMA_PROJ_SPLITK],
                        gx,
                        gy,
                        splits_u32,
                        128,
                        &mut args![xa, wb, part, pm, pn, pk, k_seg],
                    )?;
                    let mut total = (rows * cols) as u32;
                    let mut palpha = alpha;
                    let mut pacc = u32::from(acc);
                    if self.kprof.is_some() {
                        self.kshape
                            .set((pn, pk, term, (splits * rows * cols * 4) as u64));
                    }
                    self.enqueue(
                        self.kernels[K_MMA_SPLITK_REDUCE],
                        total.div_ceil(256),
                        256,
                        &mut args![part, py, total, splits_u32, palpha, pacc],
                    )
                } else {
                    if self.kprof.is_some() {
                        self.kshape.set((pn, pk, term, w_bytes));
                    }
                    if acc {
                        let mut palpha = alpha;
                        self.enqueue_2d(
                            self.kernels[K_MMA_PROJ_ACC],
                            gx,
                            gy,
                            128,
                            &mut args![xa, wb, py, pm, pn, pk, palpha],
                        )
                    } else {
                        self.enqueue_2d(
                            self.kernels[K_DENSE],
                            gx,
                            gy,
                            128,
                            &mut args![xa, wb, py, pm, pn, pk],
                        )
                    }
                }
            };

        run_pass(x_hi, w_hi, 1, 1.0, false)?;
        run_pass(x_lo, w_hi, 2, SPLIT_LO_ALPHA, true)?;
        if let Some(w_lo_ptr) = w_lo {
            run_pass(x_hi, w_lo_ptr, 3, SPLIT_LO_ALPHA, true)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_in(
        &self,
        mut x: u64,
        stride: usize,
        mut w: u64,
        mut y: u64,
        mut x16: u64,
        rows: usize,
        cols: usize,
        width: usize,
        wide: bool,
        shaped: bool,
    ) -> Result<(), GpuError> {
        let (tile_m, tile_n, kernel) = if wide {
            (16, 256, K_DENSE_WIDE)
        } else {
            (64, 64, K_DENSE)
        };
        if rows == 0
            || rows > 32768
            || stride < width
            || !stride.is_multiple_of(2)
            || !width.is_multiple_of(256)
            || !cols.is_multiple_of(tile_n)
        {
            return Err(GpuError::msg("dense lệch kích thước"));
        }
        let mut m = rows as u32;
        let mut n = cols as u32;
        let mut k = width as u32;
        let mut s = stride as u32;
        if shaped && self.kprof.is_some() {
            self.kshape.set((n, k, m, (rows * width * 4) as u64));
        }
        self.enqueue_2d(
            self.kernels[K_CAST_ROWS],
            k / 256,
            rows.next_multiple_of(tile_m) as u32,
            128,
            &mut args![x, x16, m, k, s],
        )?;
        if shaped && self.kprof.is_some() {
            self.kshape.set((n, k, m, (cols * width * 2) as u64));
        }
        self.enqueue_2d(
            self.kernels[kernel],
            rows.div_ceil(tile_m) as u32,
            n / tile_n as u32,
            128,
            &mut args![x16, w, y, m, n, k],
        )
    }

    fn dense_bytes(plan: &DenseBatch) -> usize {
        QKVZ_W + PROJ_W + plan.window * (12288 * 4 + 4096 * 2 + 4096 * 4 + 8192 * 4)
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_ba(
        &mut self,
        beta: DevMat,
        x: u64,
        ba: u64,
        n: usize,
        host: &mut [f32],
        plan: &DenseBatch,
        [qkv, proj]: [DevMat; 2],
    ) -> Result<(), GpuError> {
        let stage = plan.stage;
        self.bind()?;
        if stage >= 3 {
            self.launch_q2_multi(beta, x, ba, n)?;
        } else {
            for t in 0..n as u64 {
                self.launch_kind(beta, x + t * 8192, ba + t * 256)?;
            }
        }
        if !super::super::batch_async() {
            return self.read_f32(ba, host);
        }
        // R9: DtoH cả beta và inject. Trong lúc host tính gb, card đã có
        // hai lần giải lượng tử và projection cửa sổ đầu tiên để chạy.
        let bytes = std::mem::size_of_val(host);
        self.ensure_readback(bytes)?;
        let stream = self.stream as *mut c_void;
        // SAFETY: rb_host của Device đủ bytes, ba và inject liền nhau, cùng stream.
        self.check(unsafe {
            (self.api.dtoh_async)(self.rb_host as *mut c_void, ba, bytes, stream)
        })?;
        let run = (|| {
            // SAFETY: ensure_readback đã tạo event trên context hiện hành.
            self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
            let wi = plan.ptr;
            let wo = wi + QKVZ_W as u64;
            let raw = wo + PROJ_W as u64;
            let tmp = raw + plan.window as u64 * 12288 * 4;
            self.expand_dense(qkv, wi)?;
            if stage >= 2 {
                self.expand_dense(proj, wo)?;
            }
            self.dense(
                x,
                2048,
                wi,
                raw,
                tmp,
                n.min(plan.window),
                12288,
                2048,
                plan.wide,
            )?;
            self.event_wait(self.rb_event)
        })();
        run.inspect_err(|_| {
            let _ = self.stream_sync();
        })?;
        // SAFETY: event sau DtoH đã xong, rb_host đủ số f32 và không trùng host.
        unsafe {
            std::ptr::copy_nonoverlapping(self.rb_host as *const f32, host.as_mut_ptr(), host.len())
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_delta(
        &mut self,
        plan: &DenseBatch,
        [qkv, proj]: [DevMat; 2],
        x: u64,
        ba: u64,
        gb: &[f32],
        conv: u64,
        hist: u64,
        state: u64,
        norm: u64,
        eps: f32,
        out: u64,
    ) -> Result<(), GpuError> {
        let n = gb.len() / 64;
        let cap = plan.window as u64;
        let wi = plan.ptr;
        let wo = wi + QKVZ_W as u64;
        let raw = wo + PROJ_W as u64;
        let tmp = raw + cap * 12288 * 4;
        let r = tmp + cap * 4096 * 2;
        self.htod_bytes(ba, f32_bytes(gb))?;
        // htod_bytes giữ bản sao gb, mọi vùng còn lại sống hết lô.
        let early = super::super::batch_async();
        let run = (|| {
            if !early {
                self.expand_dense(qkv, wi)?;
                if plan.stage >= 2 {
                    self.expand_dense(proj, wo)?;
                }
            }
            for t0 in (0..n).step_by(plan.window) {
                let m = (n - t0).min(plan.window);
                let x0 = x + t0 as u64 * 8192;
                let y0 = out + t0 as u64 * 8192;
                if !early || t0 != 0 {
                    self.dense(x0, 2048, wi, raw, tmp, m, 12288, 2048, plan.wide)?;
                }
                self.delta_window(
                    plan.stage,
                    m,
                    raw,
                    ba + t0 as u64 * 256,
                    conv,
                    hist,
                    state,
                    norm,
                    eps,
                    r,
                )?;
                if plan.stage == 1 {
                    for t in 0..m as u64 {
                        self.launch_kind(proj, r + t * 16384, y0 + t * 8192)?;
                    }
                }
                if plan.stage >= 2 {
                    self.dense(r, 4096, wo, y0, tmp, m, 2048, 4096, plan.wide)?;
                }
            }
            Ok(())
        })();
        if early && run.is_ok() {
            run
        } else {
            run.and(self.stream_sync())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_window(
        &self,
        stage: u8,
        m: usize,
        mut raw: u64,
        ba: u64,
        mut conv: u64,
        mut hist: u64,
        mut state: u64,
        mut norm: u64,
        mut eps: f32,
        mut r: u64,
    ) -> Result<(), GpuError> {
        let mut count = m as u32;
        let mut qk = r + m as u64 * 4096 * 4;
        let mut v = qk + m as u64 * 4096 * 4;
        let mut g0 = ba;
        if stage >= 3 {
            self.enqueue_2d(
                self.kernels[K_CONV_ROWS],
                64,
                count,
                128,
                &mut args![raw, hist, conv, qk, count],
            )?;
            self.enqueue(
                self.kernels[K_CONV_COMMIT],
                64,
                128,
                &mut args![raw, hist, count],
            )?;
            self.launch_l2(qk, m * 32, eps)?;
        }
        if stage >= 4 {
            self.enqueue(
                self.kernels[K_RECUR],
                1024,
                128,
                &mut args![state, qk, v, g0, r, count],
            )?;
            let mut z = raw + 32768;
            self.enqueue_2d(
                self.kernels[K_RMS_GATE],
                32,
                count,
                128,
                &mut args![r, z, norm, eps],
            )?;
        } else {
            for t in 0..m as u64 {
                let row = raw + t * 12288 * 4;
                let g = g0 + t * 256;
                let o = r + t * 4096 * 4;
                let (q, vt) = if stage >= 3 {
                    (qk + t * 16384, v + t * 16384)
                } else {
                    self.launch_dwconv(row, hist, conv, row, 8192, 4)?;
                    self.launch_silu(row, 8192)?;
                    self.launch_l2(row, 32, eps)?;
                    (row, row + 16384)
                };
                self.gdn_prepared(
                    state,
                    q,
                    q + 8192,
                    vt,
                    row + 32768,
                    g,
                    g + 128,
                    norm,
                    16,
                    32,
                    128,
                    eps,
                    o,
                )?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests;

mod attn;
pub(crate) use attn::*;
