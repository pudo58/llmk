//! Launch từng kernel DeltaNet và chép bảng con trỏ cho `GdnOps`.

use super::*;

/// Kernel DeltaNet riêng lẻ (conv, silu, L2, GDN) và bảng con trỏ của chúng.
pub(crate) trait GdnKernelOps {
    /// D5: `y` (`[m, rows]`) = `mat` nhân `m` vector liền nhau ở `x` (`[m, cols]`), không đợi.
    /// Q4_K/Q6_K đọc mỗi khối lượng tử một lần cho cả lô, từng hàng trùng bit với `gemv_dev`.
    /// `false`: kiểu ma trận không có GEMM, caller chạy GEMV từng vector.
    fn gemm_dev(&mut self, mat: DevMat, x: u64, y: u64, m: usize) -> Result<bool, GpuError>;

    /// GEMV đầu vào/đầu ra đều trên card, không đợi.
    fn gemv_dev(&mut self, mat: DevMat, x: u64, y: u64) -> Result<(), GpuError>;

    /// Con trỏ device của `inject` từ lần HC gần nhất (0 khi chưa có HC).
    fn hc_inject(&self) -> u64;

    /// Đọc f32 từ card qua buffer ghim (đợi stream).
    fn read_f32(&mut self, src: u64, out: &mut [f32]) -> Result<(), GpuError>;

    /// Ghi f32 lên card trên stream tính (vùng lớn qua buffer ghim). Đợi xong rồi mới trả.
    fn write_f32(&mut self, dst: u64, data: &[f32]) -> Result<(), GpuError>;

    #[allow(clippy::too_many_arguments)]
    fn gdn_ptrs(
        &mut self,
        state: u64,
        q: u64,
        k: u64,
        v: u64,
        z: u64,
        g: &[f32],
        beta: &[f32],
        norm: &[f32],
        n_qk: usize,
        n_v: usize,
        d: usize,
        eps: f32,
        o: u64,
    ) -> Result<(), GpuError>;

    #[allow(clippy::too_many_arguments)]
    fn gdn_prepared(
        &self,
        state: u64,
        q: u64,
        k: u64,
        v: u64,
        z: u64,
        g: u64,
        beta: u64,
        norm: u64,
        n_qk: usize,
        n_v: usize,
        d: usize,
        eps: f32,
        o: u64,
    ) -> Result<(), GpuError>;

    #[allow(clippy::too_many_arguments)]
    fn launch_dwconv(
        &self,
        cur: u64,
        hist: u64,
        w: u64,
        out: u64,
        channels: usize,
        k: usize,
    ) -> Result<(), GpuError>;

    fn delta_fused(&self, x: u64, hist: u64, conv: u64, eps: f32) -> Result<(), GpuError>;

    fn launch_silu(&self, x: u64, n: usize) -> Result<(), GpuError>;

    fn launch_l2(&self, x: u64, heads: usize, eps: f32) -> Result<(), GpuError>;
}

impl GdnKernelOps for Device {
    fn gemm_dev(&mut self, mat: DevMat, x: u64, y: u64, m: usize) -> Result<bool, GpuError> {
        if !matches!(mat.kind, DevKind::Q4 | DevKind::Q6) || !mat.cols.is_multiple_of(256) {
            return Ok(false);
        }
        self.bind()?;
        self.launch_q2_multi(mat, x, y, m)?;
        Ok(true)
    }

    fn gemv_dev(&mut self, mat: DevMat, x: u64, y: u64) -> Result<(), GpuError> {
        self.bind()?;
        self.launch_kind(mat, x, y)
    }

    fn hc_inject(&self) -> u64 {
        if self.hcb == 0 {
            return 0;
        }
        self.hcb + (self.hc_shape.1.saturating_mul(4) as u64)
    }

    fn read_f32(&mut self, src: u64, out: &mut [f32]) -> Result<(), GpuError> {
        self.download_staged(src, f32_bytes_mut(out))
    }

    fn write_f32(&mut self, dst: u64, data: &[f32]) -> Result<(), GpuError> {
        self.upload(dst, f32_bytes(data))
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_ptrs(
        &mut self,
        state: u64,
        q: u64,
        k: u64,
        v: u64,
        z: u64,
        g: &[f32],
        beta: &[f32],
        norm: &[f32],
        n_qk: usize,
        n_v: usize,
        d: usize,
        eps: f32,
        o: u64,
    ) -> Result<(), GpuError> {
        let off_g = 0usize;
        let off_b = n_v;
        let off_n = n_v.saturating_mul(2);
        let need = off_n.saturating_add(d);
        self.grow_scratch(need.saturating_mul(4))?;
        // g, beta, norm liền nhau trong scratch: một HtoD thay vì ba.
        let mut packed = Vec::with_capacity(need);
        packed.extend_from_slice(g);
        packed.extend_from_slice(beta);
        packed.extend_from_slice(norm);
        self.htod_bytes(self.at(off_g), f32_bytes(&packed))?;
        self.gdn_prepared(
            state,
            q,
            k,
            v,
            z,
            self.at(off_g),
            self.at(off_b),
            self.at(off_n),
            n_qk,
            n_v,
            d,
            eps,
            o,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_prepared(
        &self,
        state: u64,
        q: u64,
        k: u64,
        v: u64,
        z: u64,
        g: u64,
        beta: u64,
        norm: u64,
        n_qk: usize,
        n_v: usize,
        d: usize,
        eps: f32,
        o: u64,
    ) -> Result<(), GpuError> {
        let mut ps = state;
        let mut pq = q;
        let mut pk = k;
        let mut pv = v;
        let mut pz = z;
        let mut pg = g;
        let mut pb = beta;
        let mut pn = norm;
        let mut po = o;
        let mut pd = u32::try_from(d).unwrap_or(0);
        let mut pnqk = u32::try_from(n_qk).unwrap_or(0);
        let mut peps = eps;
        let mut args = [
            std::ptr::addr_of_mut!(ps).cast::<c_void>(),
            std::ptr::addr_of_mut!(pq).cast::<c_void>(),
            std::ptr::addr_of_mut!(pk).cast::<c_void>(),
            std::ptr::addr_of_mut!(pv).cast::<c_void>(),
            std::ptr::addr_of_mut!(pz).cast::<c_void>(),
            std::ptr::addr_of_mut!(pg).cast::<c_void>(),
            std::ptr::addr_of_mut!(pb).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
            std::ptr::addr_of_mut!(po).cast::<c_void>(),
            std::ptr::addr_of_mut!(pd).cast::<c_void>(),
            std::ptr::addr_of_mut!(pnqk).cast::<c_void>(),
            std::ptr::addr_of_mut!(peps).cast::<c_void>(),
        ];
        let grid = u32::try_from(n_v).map_err(|_| GpuError::msg("quá nhiều head"))?;
        if d != 128 {
            return Err(GpuError::msg("gdn2 cần d = 128"));
        }
        let gdn = if self.silu_gate { K_GDN2_SILU } else { K_GDN2 };
        self.enqueue(self.kernels[gdn], grid, 512, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dwconv(
        &self,
        cur: u64,
        hist: u64,
        w: u64,
        out: u64,
        channels: usize,
        k: usize,
    ) -> Result<(), GpuError> {
        let mut pcur = cur;
        let mut ph = hist;
        let mut pw = w;
        let mut po = out;
        let mut pch = u32::try_from(channels).unwrap_or(0);
        let mut pk = u32::try_from(k).unwrap_or(0);
        let mut args = [
            std::ptr::addr_of_mut!(pcur).cast::<c_void>(),
            std::ptr::addr_of_mut!(ph).cast::<c_void>(),
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(po).cast::<c_void>(),
            std::ptr::addr_of_mut!(pch).cast::<c_void>(),
            std::ptr::addr_of_mut!(pk).cast::<c_void>(),
        ];
        let grid = (channels as u32).div_ceil(128);
        self.enqueue(self.kernels[K_DWCONV], grid, 128, &mut args)
    }

    fn delta_fused(
        &self,
        mut x: u64,
        mut hist: u64,
        mut conv: u64,
        mut eps: f32,
    ) -> Result<(), GpuError> {
        let mut args = [
            std::ptr::addr_of_mut!(x).cast::<c_void>(),
            std::ptr::addr_of_mut!(hist).cast::<c_void>(),
            std::ptr::addr_of_mut!(conv).cast::<c_void>(),
            std::ptr::addr_of_mut!(eps).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_DELTA_FUSED], 64, 128, &mut args)
    }

    fn launch_silu(&self, x: u64, n: usize) -> Result<(), GpuError> {
        let mut px = x;
        let mut pn = u32::try_from(n).unwrap_or(0);
        let mut args = [
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
        ];
        self.enqueue(
            self.kernels[K_SILU],
            (n as u32).div_ceil(128),
            128,
            &mut args,
        )
    }

    fn launch_l2(&self, x: u64, heads: usize, eps: f32) -> Result<(), GpuError> {
        if heads == 0 {
            return Ok(());
        }
        let mut px = x;
        let mut ph = u32::try_from(heads).unwrap_or(0);
        let mut pe = eps;
        let mut args = [
            std::ptr::addr_of_mut!(px).cast::<c_void>(),
            std::ptr::addr_of_mut!(ph).cast::<c_void>(),
            std::ptr::addr_of_mut!(pe).cast::<c_void>(),
        ];
        let grid = u32::try_from(heads).unwrap_or(0);
        self.enqueue(self.kernels[K_L2], grid, 128, &mut args)
    }
}
