//! Expert MXFP4 của gpt-oss trên card (`mxfp4.ptx`): từng token, và nhiều token của một expert.

use super::super::dense::Gemm;
use super::super::ops::*;
use super::super::{Device, GpuError};
use crate::gpu::Fp4Use;
use llmk_consts::decoder::gpu::drv::fp4::{FEW, TILE};
use llmk_consts::decoder::gpu::kernel::{K_FP4_ADD, K_FP4_GEMV, K_FP4_GLU, K_FP4_HALF, K_FP4_ROWS};

/// Trọng số và bias gate, up, down của một expert trên card.
#[derive(Clone, Copy)]
pub(crate) struct Fp4Expert {
    pub mats: [u64; 3],
    pub bias: [u64; 3],
}

pub(crate) trait MoeFp4Ops {
    /// `y` = tổng `w · expert(x)` của một token. Trả con trỏ `y`, còn đúng tới lần gọi kế. Không đợi.
    fn fp4_token(
        &mut self,
        experts: &[(Fp4Expert, f32)],
        x: u64,
        shape: (usize, usize),
    ) -> Result<u64, GpuError>;

    /// Cấp vùng tạm của `fp4_lot`. Gọi trước lô để thiếu VRAM thì báo khi chưa xếp gì.
    fn fp4_reserve(&mut self, shape: (usize, usize)) -> Result<(), GpuError>;

    /// Cộng `w · expert(x[hàng])` vào `y[hàng]` cho mọi token của `job`; `x` và `y` là `[n, hidden]`. Không đợi.
    fn fp4_lot(
        &mut self,
        expert: Fp4Expert,
        job: Fp4Use,
        x: u64,
        y: u64,
        shape: (usize, usize),
    ) -> Result<(), GpuError>;

    /// `y[rows[t]] += ones[t] · (d[t] + bias)` cho `m` hàng. Không đợi.
    fn rows_add(
        &mut self,
        d: (u64, u64),
        to: (u64, u64),
        y: u64,
        shape: (usize, usize),
    ) -> Result<(), GpuError>;
}

/// Phép nhân theo khối cần số cột là bội của 256.
fn padded(cols: usize) -> usize {
    cols.next_multiple_of(256)
}

/// Các vùng tạm của một lô `TILE` token trong `Device::mma`.
struct Areas {
    /// Trọng số FP16 đệm 0.
    half: [u64; 3],
    x: u64,
    g: u64,
    u: u64,
    h: u64,
    d: u64,
    cast: u64,
    bytes: usize,
}

impl Areas {
    fn of(base: u64, (hidden, inter): (usize, usize)) -> Self {
        let (wide, deep) = (padded(hidden), padded(inter));
        let mut at = 0;
        let mut take = |bytes: usize| {
            let from = base + at as u64;
            at += bytes.next_multiple_of(256);
            from
        };
        let half = [inter * wide * 2, inter * wide * 2, hidden * deep * 2].map(&mut take);
        let [x, g, u, h, d] = [wide, inter, inter, deep, hidden].map(|cols| take(TILE * cols * 4));
        let cast = take(TILE * wide.max(deep) * 2);
        Self {
            half,
            x,
            g,
            u,
            h,
            d,
            cast,
            bytes: at,
        }
    }
}

fn small(n: usize) -> Result<u32, GpuError> {
    u32::try_from(n).map_err(|_| {
        GpuError::msg(llmk_env::tr!(
            "expert MXFP4 quá lớn",
            "MXFP4 expert is too large"
        ))
    })
}

/// Từng kernel của `mxfp4.ptx`. `fp4_rows` và `fp4_add` cũng đệm cột và cộng bias cho attention của gpt-oss.
pub(crate) trait Fp4Kernels {
    fn fp4_gemv(&self, w: u64, x: u64, y: u64, rows: usize, cols: usize) -> Result<(), GpuError>;
    fn fp4_half(&self, w: u64, out: u64, rows: usize, cols: usize) -> Result<(), GpuError>;
    /// Hàng `rows[t]` của `x` (`cols` cột) thành hàng `t` của `out` (`width` cột).
    fn fp4_rows(
        &self,
        x: u64,
        rows: u64,
        out: u64,
        shape: (usize, usize, usize),
    ) -> Result<(), GpuError>;
    fn fp4_glu(
        &self,
        gu: [u64; 2],
        bias: [u64; 3],
        out: u64,
        shape: (usize, usize, usize),
    ) -> Result<(), GpuError>;
    /// `rows` bằng 0: một token, hệ số `one`.
    fn fp4_add(
        &self,
        d: (u64, u64),
        to: (u64, u64, f32),
        y: u64,
        shape: (usize, usize),
    ) -> Result<(), GpuError>;
    /// Một expert cho một token bằng nhân thẳng.
    fn fp4_one(
        &self,
        expert: Fp4Expert,
        x: u64,
        tmp: [u64; 4],
        shape: (usize, usize),
    ) -> Result<(), GpuError>;
}

impl Fp4Kernels for Device {
    fn fp4_gemv(&self, w: u64, x: u64, y: u64, rows: usize, cols: usize) -> Result<(), GpuError> {
        if !rows.is_multiple_of(16) || !cols.is_multiple_of(32) || !x.is_multiple_of(4) {
            return Err(GpuError::msg(llmk_env::tr!(
                "expert MXFP4 lệch kích thước",
                "MXFP4 expert size mismatch"
            )));
        }
        let (mut pw, mut px, mut py, mut pcols) = (w, x, y, small(cols)?);
        let mut args = args![pw, px, py, pcols];
        self.enqueue(self.kernels[K_FP4_GEMV], small(rows / 16)?, 128, &mut args)
    }

    fn fp4_half(&self, w: u64, out: u64, rows: usize, cols: usize) -> Result<(), GpuError> {
        let width = padded(cols);
        let (mut pw, mut pout, mut pcols) = (w, out, small(cols)?);
        let (mut pwidth, mut prows) = (small(width)?, small(rows)?);
        let grid = small((rows * width / 32).div_ceil(128))?;
        let mut args = args![pw, pout, pcols, pwidth, prows];
        self.enqueue(self.kernels[K_FP4_HALF], grid, 128, &mut args)
    }

    fn fp4_rows(
        &self,
        x: u64,
        rows: u64,
        out: u64,
        (m, cols, width): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        let (mut px, mut pidx, mut pout) = (x, rows, out);
        let (mut ncols, mut nwidth) = (small(cols)?, small(width)?);
        let mut args = args![px, pidx, pout, ncols, nwidth];
        self.enqueue(self.kernels[K_FP4_ROWS], small(m)?, 128, &mut args)
    }

    fn fp4_glu(
        &self,
        [mut pg, mut pu]: [u64; 2],
        [mut pbg, mut pbu, _]: [u64; 3],
        mut pout: u64,
        (m, cols, width): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        let (mut ncols, mut nwidth) = (small(cols)?, small(width)?);
        let mut args = args![pg, pu, pbg, pbu, pout, ncols, nwidth];
        self.enqueue(self.kernels[K_FP4_GLU], small(m)?, 128, &mut args)
    }

    fn fp4_add(
        &self,
        (mut pd, mut pbias): (u64, u64),
        (mut pidx, mut pw, mut fone): (u64, u64, f32),
        mut py: u64,
        (m, cols): (usize, usize),
    ) -> Result<(), GpuError> {
        let (mut ncols, mut nwidth) = (small(cols)?, small(cols)?);
        let mut args = args![pd, pbias, pidx, pw, py, ncols, nwidth, fone];
        self.enqueue(self.kernels[K_FP4_ADD], small(m)?, 128, &mut args)
    }

    fn fp4_one(
        &self,
        expert: Fp4Expert,
        x: u64,
        [g, u, h, d]: [u64; 4],
        (hidden, inter): (usize, usize),
    ) -> Result<(), GpuError> {
        let [gate, up, down] = expert.mats;
        self.fp4_gemv(gate, x, g, inter, hidden)?;
        self.fp4_gemv(up, x, u, inter, hidden)?;
        self.fp4_glu([g, u], expert.bias, h, (1, inter, inter))?;
        self.fp4_gemv(down, h, d, hidden, inter)
    }
}

impl MoeFp4Ops for Device {
    fn rows_add(
        &mut self,
        d: (u64, u64),
        (rows, ones): (u64, u64),
        y: u64,
        shape: (usize, usize),
    ) -> Result<(), GpuError> {
        self.bind()?;
        self.fp4_add(d, (rows, ones, 0.0), y, shape)
    }

    fn fp4_token(
        &mut self,
        experts: &[(Fp4Expert, f32)],
        x: u64,
        (hidden, inter): (usize, usize),
    ) -> Result<u64, GpuError> {
        self.bind()?;
        let row = hidden.max(inter) * 4;
        self.mma_grow(5 * row)?;
        self.wait_copies()?;
        let [y, g, u, h, d] = [0, 1, 2, 3, 4].map(|i| self.mma + (i * row) as u64);
        self.memset_zero(y, hidden * 4)?;
        for &(expert, weight) in experts {
            self.fp4_one(expert, x, [g, u, h, d], (hidden, inter))?;
            self.fp4_add((d, expert.bias[2]), (0, 0, weight), y, (1, hidden))?;
        }
        Ok(y)
    }

    fn fp4_reserve(&mut self, shape: (usize, usize)) -> Result<(), GpuError> {
        self.bind()?;
        self.mma_grow(Areas::of(0, shape).bytes)
    }

    fn fp4_lot(
        &mut self,
        expert: Fp4Expert,
        job: Fp4Use,
        x: u64,
        y: u64,
        (hidden, inter): (usize, usize),
    ) -> Result<(), GpuError> {
        self.fp4_reserve((hidden, inter))?;
        self.wait_copies()?;
        let at = Areas::of(self.mma, (hidden, inter));
        let (wide, deep) = (padded(hidden), padded(inter));
        let few = job.count <= FEW;
        if !few {
            let [gate, up, down] = expert.mats;
            self.fp4_half(gate, at.half[0], inter, hidden)?;
            self.fp4_half(up, at.half[1], inter, hidden)?;
            self.fp4_half(down, at.half[2], hidden, inter)?;
        }
        for t0 in (0..job.count).step_by(TILE) {
            let m = TILE.min(job.count - t0);
            let to = (
                job.rows + (t0 * 4) as u64,
                job.weights + (t0 * 4) as u64,
                0.0,
            );
            self.fp4_rows(x, to.0, at.x, (m, hidden, wide))?;
            if few {
                for t in 0..m {
                    let row = |base: u64, cols: usize| base + (t * cols * 4) as u64;
                    let tmp = [at.g, at.u, at.h, row(at.d, hidden)];
                    self.fp4_one(expert, row(at.x, wide), tmp, (hidden, inter))?;
                }
            } else {
                let half = Gemm::Half;
                self.gemm(
                    half,
                    (at.x, wide),
                    at.half[0],
                    at.g,
                    at.cast,
                    (m, inter, wide),
                )?;
                self.gemm(
                    half,
                    (at.x, wide),
                    at.half[1],
                    at.u,
                    at.cast,
                    (m, inter, wide),
                )?;
                self.fp4_glu([at.g, at.u], expert.bias, at.h, (m, inter, deep))?;
                self.gemm(
                    half,
                    (at.h, deep),
                    at.half[2],
                    at.d,
                    at.cast,
                    (m, hidden, deep),
                )?;
            }
            self.fp4_add((at.d, expert.bias[2]), to, y, (m, hidden))?;
        }
        Ok(())
    }
}
