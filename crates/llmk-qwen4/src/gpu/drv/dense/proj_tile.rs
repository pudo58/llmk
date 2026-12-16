//! Họ kernel MMA projection chia khối dùng shared memory, `cp.async` và `ldmatrix`.
//!
//! Trùng từng bit với `mma_proj`, `mma_proj_wide`, `mma_proj_acc` và `mma_proj_splitk`.

use super::*;

/// `LLMK_GPU_PROJ_TILE` (mặc định bật): họ kernel MMA projection chia khối.
pub(crate) fn proj_tile_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_PROJ_TILE.on())
}

/// Chọn CTA `128×128` khi ma trận trọng số vượt L2 24 MiB và không lãng phí đuôi M (`512×12288`).
/// Các hình dạng còn lại dùng CTA `64×64` (4 CTA/SM = 16 warp/SM, ít lãng phí đuôi M, đạt 25–33 TFLOPS).
fn use_proj_t128(rows: usize, cols: usize, width: usize) -> bool {
    rows >= 512
        && rows.is_multiple_of(128)
        && cols.is_multiple_of(128)
        && cols.saturating_mul(width).saturating_mul(2) > 32 << 20
}

/// Launch họ kernel MMA projection chia khối (`proj_tile.ptx`).
pub(crate) trait ProjTileOps {
    /// `Y = X @ W^T` chia khối, trùng từng bit với `mma_proj` / `mma_proj_wide`.
    #[allow(clippy::too_many_arguments)]
    fn launch_proj_tiled(
        &self,
        x16: u64,
        w: u64,
        y: u64,
        rows: usize,
        cols: usize,
        width: usize,
    ) -> Result<(), GpuError>;

    /// `Y += alpha * (X @ W^T)` chia khối (`64×64`), trùng từng bit với `mma_proj_acc`.
    #[allow(clippy::too_many_arguments)]
    fn launch_proj_acc_tiled(
        &self,
        x16: u64,
        w: u64,
        y: u64,
        rows: usize,
        cols: usize,
        width: usize,
        alpha: f32,
    ) -> Result<(), GpuError>;

    /// `part[s] = X_s @ W_s^T` chia khối (`64×64`), trùng từng bit với `mma_proj_splitk`.
    #[allow(clippy::too_many_arguments)]
    fn launch_proj_splitk_tiled(
        &self,
        x16: u64,
        w: u64,
        part: u64,
        rows: usize,
        cols: usize,
        width: usize,
        k_seg: usize,
        splits: usize,
    ) -> Result<(), GpuError>;

    /// Gọi trực tiếp `mma_proj_t64` hoặc `mma_proj_t128` (dùng trong test trùng bit và microbench).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn launch_proj_variant(
        &self,
        use_128: bool,
        x16: u64,
        w: u64,
        y: u64,
        rows: usize,
        cols: usize,
        width: usize,
    ) -> Result<(), GpuError>;
}

impl ProjTileOps for Device {
    #[allow(clippy::too_many_arguments)]
    fn launch_proj_tiled(
        &self,
        mut x16: u64,
        mut w: u64,
        mut y: u64,
        rows: usize,
        cols: usize,
        width: usize,
    ) -> Result<(), GpuError> {
        let (bm, bn, block, kernel) = if use_proj_t128(rows, cols, width) {
            (128usize, 128usize, 256u32, K_MMA_PROJ_T128)
        } else {
            (64, 64, 128, K_MMA_PROJ_T64)
        };
        let mut m = rows as u32;
        let mut n = cols as u32;
        let mut k = width as u32;
        self.enqueue_2d(
            self.kernels[kernel],
            rows.div_ceil(bm) as u32,
            (cols / bn) as u32,
            block,
            &mut args![x16, w, y, m, n, k],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_proj_acc_tiled(
        &self,
        mut x16: u64,
        mut w: u64,
        mut y: u64,
        rows: usize,
        cols: usize,
        width: usize,
        mut alpha: f32,
    ) -> Result<(), GpuError> {
        let mut m = rows as u32;
        let mut n = cols as u32;
        let mut k = width as u32;
        self.enqueue_2d(
            self.kernels[K_MMA_PROJ_ACC_T64],
            rows.div_ceil(64) as u32,
            (cols / 64) as u32,
            128,
            &mut args![x16, w, y, m, n, k, alpha],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_proj_splitk_tiled(
        &self,
        mut x16: u64,
        mut w: u64,
        mut part: u64,
        rows: usize,
        cols: usize,
        width: usize,
        k_seg: usize,
        splits: usize,
    ) -> Result<(), GpuError> {
        let mut m = rows as u32;
        let mut n = cols as u32;
        let mut k = width as u32;
        let mut pk_seg = k_seg as u32;
        self.enqueue_3d(
            self.kernels[K_MMA_PROJ_SPLITK_T64],
            rows.div_ceil(64) as u32,
            (cols / 64) as u32,
            splits as u32,
            128,
            &mut args![x16, w, part, m, n, k, pk_seg],
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn launch_proj_variant(
        &self,
        use_128: bool,
        mut x16: u64,
        mut w: u64,
        mut y: u64,
        rows: usize,
        cols: usize,
        width: usize,
    ) -> Result<(), GpuError> {
        let (bm, bn, block, kernel) = if use_128 {
            (128usize, 128usize, 256u32, K_MMA_PROJ_T128)
        } else {
            (64, 64, 128, K_MMA_PROJ_T64)
        };
        let mut m = rows as u32;
        let mut n = cols as u32;
        let mut k = width as u32;
        self.enqueue_2d(
            self.kernels[kernel],
            rows.div_ceil(bm) as u32,
            (cols / bn) as u32,
            block,
            &mut args![x16, w, y, m, n, k],
        )
    }
}
