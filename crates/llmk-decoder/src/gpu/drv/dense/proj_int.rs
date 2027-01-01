//! Nhân ma trận của lượt đọc prompt bằng int8 (`proj_int.ptx`) hoặc FP16, cùng một lối gọi.

use super::*;
use llmk_consts::decoder::gpu::drv::dense::INT_BAND;

/// Kiểu số của một phép nhân ma trận theo lô.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gemm {
    /// Trọng số và đầu vào FP16, cộng FP32.
    Half,
    /// Mỗi đoạn 64 giá trị một hệ số, nhanh gấp đôi, sai số tương đối khoảng 1% mỗi phép nhân.
    Int8,
}

impl Gemm {
    /// Byte của một ma trận `n` hàng, `k` cột: giá trị rồi hệ số từng đoạn. Đủ cả cho đầu vào của lô khi
    /// `n` là bội 64.
    pub(crate) fn bytes(self, n: usize, k: usize) -> usize {
        match self {
            Self::Half => n * k * 2,
            Self::Int8 => (n * k + n * k / 16).next_multiple_of(256),
        }
    }

    /// Byte vùng tạm `gemm_load` cần cho ma trận `n` hàng, `k` cột.
    pub(crate) fn load_tmp(self, n: usize, k: usize) -> usize {
        match self {
            Self::Half => 0,
            Self::Int8 => n.min(load_rows(k)) * k * 2,
        }
    }

    /// Vùng tạm đủ cho mọi ma trận `(hàng, cột)` trong `shapes`. Ma trận nhiều cột nhất chưa chắc cần nhiều nhất:
    /// số hàng mỗi mẻ được làm tròn lên.
    pub(crate) fn load_most(self, shapes: &[(usize, usize)]) -> usize {
        let each = shapes.iter().map(|&(n, k)| self.load_tmp(n, k));
        each.max().unwrap_or(0)
    }
}

/// Số hàng giải mỗi mẻ: khoảng 4 MB FP16, để vùng tạm nằm gọn trong L2 của card.
fn load_rows(k: usize) -> usize {
    ((2 << 20) / k).next_multiple_of(64)
}

/// Các hàng `from..to` của `mat`.
fn slice_rows(mat: DevMat, from: usize, to: usize) -> Result<DevMat, GpuError> {
    let row = match mat.kind {
        DevKind::Q4 => mat.cols / 256 * 144,
        DevKind::Q6 => mat.cols / 256 * 210,
        DevKind::Q8 => mat.cols / 32 * 34,
        DevKind::F16 => mat.cols * 2,
        _ => {
            return Err(GpuError::msg(llmk_env::tr!(
                "GEMM int8 cần Q4_K/Q6_K/Q8_0/F16",
                "int8 GEMM needs Q4_K/Q6_K/Q8_0/F16"
            )));
        }
    };
    Ok(DevMat {
        ptr: mat.ptr + (from * row) as u64,
        rows: to - from,
        ..mat
    })
}

/// Kiểu số cho model FFN thường (`LLMK_GPU_INT8`).
pub(crate) fn gemm_kind() -> Gemm {
    if llmk_env::GPU_INT8.on() {
        Gemm::Int8
    } else {
        Gemm::Half
    }
}

pub(crate) trait IntOps {
    /// Giải `mats` (cùng số cột, hàng nối liền nhau) ra dạng của `kind` ở `dst`. `tmp`:
    /// `Gemm::load_tmp` byte cho ma trận lớn nhất, không chồng lên `dst`.
    fn gemm_load(&self, kind: Gemm, mats: &[DevMat], dst: u64, tmp: u64) -> Result<(), GpuError>;

    /// `y = x w^T`: `x` là f32 `[m, stride]`, `w` là `[n, k]` từ `gemm_load`, `y` là `[m, n]`. `tmp` đủ
    /// `Gemm::bytes(m làm tròn lên bội 64, k)`.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        kind: Gemm,
        x: (u64, usize),
        w: u64,
        y: u64,
        tmp: u64,
        shape: (usize, usize, usize),
    ) -> Result<(), GpuError>;

    /// Đổi `x` (f32 `[m, stride]`, dùng `k` cột đầu) ra int8 ở `q` cho `int_proj`.
    fn int_rows(&self, x: (u64, usize), q: u64, shape: (usize, usize)) -> Result<(), GpuError>;

    /// Như `int_rows` cho `silu(g) * u`, `g` và `u` là f32 `[m, k]`.
    fn int_swiglu(&self, g: u64, u: u64, q: u64, shape: (usize, usize)) -> Result<(), GpuError>;

    /// Phép nhân của `gemm` với đầu vào đã là int8.
    fn int_proj(
        &self,
        q: u64,
        w: u64,
        y: u64,
        shape: (usize, usize, usize),
    ) -> Result<(), GpuError>;
}

impl IntOps for Device {
    fn gemm_load(&self, kind: Gemm, mats: &[DevMat], dst: u64, tmp: u64) -> Result<(), GpuError> {
        if kind == Gemm::Half {
            let mut at = dst;
            for mat in mats {
                self.expand_dense(*mat, at)?;
                at += (mat.rows * mat.cols * 2) as u64;
            }
            return Ok(());
        }
        let k = mats.first().map_or(0, |mat| mat.cols);
        let n = mats.iter().map(|mat| mat.rows).sum::<usize>();
        let scales = dst + (n * k) as u64;
        let mut row = 0;
        for mat in mats {
            for from in (0..mat.rows).step_by(load_rows(k)) {
                let to = (from + load_rows(k)).min(mat.rows);
                self.expand_dense(slice_rows(*mat, from, to)?, tmp)?;
                let (q, s) = (dst + (row * k) as u64, scales + (row * 4) as u64);
                self.quantize(K_INT_MAT, tmp, k * 2, (q, s), (to - from, n, k), None)?;
                row += to - from;
            }
        }
        Ok(())
    }

    fn gemm(
        &self,
        kind: Gemm,
        (x, stride): (u64, usize),
        w: u64,
        y: u64,
        tmp: u64,
        (m, n, k): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        if kind == Gemm::Half {
            return self.dense(x, stride, w, y, tmp, m, n, k);
        }
        self.int_rows((x, stride), tmp, (m, k))?;
        self.int_proj(tmp, w, y, (m, n, k))
    }

    fn int_rows(
        &self,
        (x, stride): (u64, usize),
        q: u64,
        (m, k): (usize, usize),
    ) -> Result<(), GpuError> {
        let pad = m.next_multiple_of(64);
        let to = (q, q + (pad * k) as u64);
        self.quantize(K_INT_ROWS, x, stride * 4, to, (m, pad, k), None)
    }

    fn int_swiglu(&self, g: u64, u: u64, q: u64, (m, k): (usize, usize)) -> Result<(), GpuError> {
        let pad = m.next_multiple_of(64);
        let to = (q, q + (pad * k) as u64);
        self.quantize(K_INT_SWIGLU, g, k * 4, to, (m, pad, k), Some(u))
    }

    fn int_proj(
        &self,
        q: u64,
        w: u64,
        y: u64,
        (m, n, k): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        let pad = m.next_multiple_of(64);
        let (mut px, mut pw, mut py) = (q, w, y);
        let (mut sx, mut sw) = (q + (pad * k) as u64, w + (n * k) as u64);
        // Kernel đếm cột theo cặp byte, như khung FP16.
        let (mut pm, mut pn, mut pk) = (m as u32, n as u32, (k / 2) as u32);
        let mut mpad = pad as u32;
        self.enqueue_2d(
            self.kernels[K_INT_PROJ],
            pm.div_ceil(64),
            pn.div_ceil(64),
            128,
            &mut args![px, pw, py, pm, pn, pk, sx, sw, mpad],
        )
    }
}

impl Device {
    /// Đổi `rows` hàng `k` cột ở `src` (cách nhau `stride` byte) ra int8, hệ số của đoạn `c` hàng `r` ở
    /// `scales[c * pad + r]`. `up` chỉ dành cho `K_INT_SWIGLU`.
    fn quantize(
        &self,
        kernel: usize,
        src: u64,
        stride: usize,
        (dst, scales): (u64, u64),
        (rows, pad, k): (usize, usize, usize),
        up: Option<u64>,
    ) -> Result<(), GpuError> {
        if rows == 0 || !k.is_multiple_of(256) || !pad.is_multiple_of(64) {
            return Err(GpuError::msg(llmk_env::tr!(
                "GEMM int8 lệch kích thước",
                "int8 GEMM size mismatch"
            )));
        }
        let (mut px, mut pq, mut ps) = (src, dst, scales);
        let (mut step, mut pk, mut pr) = (stride as u32, k as u32, pad as u32);
        let mut pu = up.unwrap_or(0);
        let mut pm = rows as u32;
        let mut args = args![px, pq, ps, step, pk, pr, pm, pu];
        let count = if up.is_some() { 8 } else { 7 };
        self.enqueue_2d(
            self.kernels[kernel],
            pk / 256,
            pm.div_ceil(INT_BAND),
            128,
            &mut args[..count],
        )
    }
}

/// Cỡ FFN của Qwen3-14B và Llama-3.2-3B: `gate` cần vùng tạm lớn hơn `down`.
#[test]
fn load_space_covers_every_matrix() {
    for (hidden, inter) in [(5120, 17_408), (3072, 8192), (4096, 14_336)] {
        let most = Gemm::Int8.load_most(&[(inter, hidden), (hidden, inter)]);
        for (n, k) in [(inter, hidden), (hidden, inter)] {
            assert!(n.min(load_rows(k)) * k * 2 <= most);
        }
    }
    assert!(Gemm::Int8.load_tmp(17_408, 5120) > Gemm::Int8.load_tmp(5120, 17_408));
}
