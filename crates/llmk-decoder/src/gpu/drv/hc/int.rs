//! Phép nhân của HC theo lô với trọng số Q4_K giữ nguyên số nguyên (`hc_int.ptx`): một lượt `mma` 8 bit cho
//! kết quả sát FP32 hơn ba lượt FP16 của `dense_split_shaped`.

use super::*;

/// Ma trận Q4_K `[n, k]` đã bung (`hc_int_mat`): `q` từng byte, và cặp `(s, 8 s - m)` của mỗi đoạn 32 cột.
#[derive(Clone, Copy)]
pub(crate) struct IntMat {
    pub(crate) q: u64,
    pub(crate) w: u64,
}

#[cfg(test)]
/// Byte vùng tạm của `hc_int_dense`: ba mặt chữ số, tổng từng đoạn, hệ số từng khúc K.
pub(crate) fn hc_int_tmp(m: usize, k: usize, splits: usize) -> usize {
    (3 * m * k).next_multiple_of(256) + (m * k / 8).next_multiple_of(256) + m * splits * 4
}

/// `LLMK_GPU_HC_MMA=5` trở về ba lượt FP16.
pub(super) fn hc_int_on() -> bool {
    llmk_env::GPU_HC_MMA.parse::<u8>() != Some(5)
}

pub(crate) trait HcIntOps {
    /// Bung `mat` (Q4_K) vào `to`: `q` cần `n * k` byte, `w` cần `n * k / 4`.
    fn hc_int_mat(&self, mat: DevMat, to: IntMat) -> Result<(), GpuError>;

    /// `y = x w^T`, `x` f32 `[m, k]`, `y` f32 `[m, n]`. `part`: vùng `[splits, m, n]` f32 và số khúc K, khi lưới
    /// M x N quá nhỏ để lấp đầy card.
    fn hc_int_dense(
        &self,
        x: u64,
        w: IntMat,
        y: u64,
        tmp: u64,
        shape: (usize, usize, usize),
        part: Option<(u64, usize)>,
    ) -> Result<(), GpuError>;
}

impl HcIntOps for Device {
    fn hc_int_mat(&self, mat: DevMat, to: IntMat) -> Result<(), GpuError> {
        if !matches!(mat.kind, DevKind::Q4) || !mat.cols.is_multiple_of(256) {
            return Err(GpuError::msg(llmk_env::tr!(
                "HC số nguyên cần Q4_K",
                "integer HC needs Q4_K"
            )));
        }
        let (mut src, mut q, mut w) = (mat.ptr, to.q, to.w);
        let (mut cols, mut rows) = (mat.cols as u32, mat.rows as u32);
        self.enqueue(
            self.kernels[K_HQ_MAT],
            (mat.rows * mat.cols / 256) as u32,
            256,
            &mut args![src, q, w, cols, rows],
        )
    }

    fn hc_int_dense(
        &self,
        x: u64,
        w: IntMat,
        y: u64,
        tmp: u64,
        (m, n, k): (usize, usize, usize),
        part: Option<(u64, usize)>,
    ) -> Result<(), GpuError> {
        let splits = part.map_or(1, |p| p.1);
        let seg = k / splits.max(1);
        if m == 0
            || !n.is_multiple_of(64)
            || seg == 0
            || !seg.is_multiple_of(256)
            || seg * splits != k
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "HC số nguyên lệch kích thước",
                "integer HC size mismatch"
            )));
        }
        let mut sums = tmp + (3 * m * k).next_multiple_of(256) as u64;
        let mut xs = sums + (m * k / 8).next_multiple_of(256) as u64;
        let (mut px, mut digits) = (x, tmp);
        let (mut pm, mut pn, mut pk, mut pseg) = (m as u32, n as u32, k as u32, seg as u32);
        let mut stride = pk;
        self.enqueue_2d(
            self.kernels[K_HQ_ROWS],
            splits as u32,
            pm,
            128,
            &mut args![px, digits, sums, xs, stride, pk, pseg, pm],
        )?;
        let (mut q, mut pairs) = (w.q, w.w);
        let mut out = part.map_or(y, |p| p.0);
        self.enqueue_3d(
            self.kernels[K_HQ_PROJ],
            pm.div_ceil(64),
            pn / 64,
            splits as u32,
            128,
            &mut args![digits, sums, xs, q, pairs, out, pm, pn, pk, pseg],
        )?;
        if part.is_some() {
            let (mut py, mut total, mut count) = (y, pm * pn, splits as u32);
            let (mut alpha, mut acc) = (1f32, 0u32);
            self.enqueue(
                self.kernels[K_MMA_SPLITK_REDUCE],
                total.div_ceil(256),
                256,
                &mut args![out, py, total, count, alpha, acc],
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
