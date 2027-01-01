//! Router theo lô cho model 128 expert chọn 8, không có shared expert (`qwen3moe`), và FFN thường theo lô.

use super::super::dense::Gemm;
use super::*;

pub(crate) trait MoePlainOps {
    /// Router của cả lô trên card: `x` là `[n, hidden]`, mọi expert báo trượt vào `rbs` như
    /// `moe_route_batch`. `ys` (`[n, hidden]`) về 0 vì không có shared; `inject` là (vùng trên card,
    /// đích), đọc cùng lần với kết quả router. OOM chỉ trả trước mọi launch.
    fn moe_route_plain(
        &mut self,
        router: DevMat,
        x: u64,
        ys: u64,
        rbs: &mut [[u32; 25]],
        inject: (u64, &mut [f32]),
    ) -> Result<(), GpuError>;

    /// FFN thường của cả lô: `y = down(silu(gate x) * up x)`, `x` và `y` là `[n, hidden]` trên card. Trọng số
    /// giải ra dạng của `kind`, nhân theo khối `FFN_TILE` token. Không đợi.
    fn ffn_lot(
        &mut self,
        kind: Gemm,
        mats: [DevMat; 3],
        x: u64,
        y: u64,
        n: usize,
    ) -> Result<(), GpuError>;
}

impl MoePlainOps for Device {
    fn moe_route_plain(
        &mut self,
        router: DevMat,
        x: u64,
        ys: u64,
        rbs: &mut [[u32; 25]],
        inject: (u64, &mut [f32]),
    ) -> Result<(), GpuError> {
        let (n, hidden) = (rbs.len(), router.cols);
        if n == 0
            || router.rows != 128
            || !matches!(router.kind, DevKind::F16 | DevKind::F32 | DevKind::Q8)
            || !x.is_multiple_of(16)
            || u32::try_from(n.saturating_mul(hidden)).is_err()
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "router 128 theo lô lệch kích thước",
                "batched router 128 size mismatch"
            )));
        }
        self.bind().map_err(no_retry)?;
        let head = n.min(ROUTE_BATCH_TILE) * router.rows * 4;
        // Kết quả của HC nằm ngoài `batch_tmp`, nên cùng stream dùng lại được vùng này.
        let logits = self.reserve_batch_tmp(head + n * 128)?;
        let rb = logits + head as u64;
        let queue = || {
            for t0 in (0..n).step_by(ROUTE_BATCH_TILE) {
                let m = (n - t0).min(ROUTE_BATCH_TILE);
                self.launch_rows(router, x + (t0 * hidden * 4) as u64, logits, hidden, m)?;
                let (mut plog, mut prb) = (logits, rb + (t0 * 128) as u64);
                let mut args = args![plog, prb];
                self.enqueue(self.kernels[K_MOE_ROUTE_128], m as u32, WARP, &mut args)?;
            }
            self.route_read(rb, rbs, inject, |dev| dev.zero_dev(ys, n * hidden * 4))
        };
        queue().map_err(no_retry)
    }

    fn ffn_lot(
        &mut self,
        kind: Gemm,
        mats: [DevMat; 3],
        x: u64,
        y: u64,
        n: usize,
    ) -> Result<(), GpuError> {
        let (inter, hidden) = (mats[0].rows, mats[0].cols);
        let tile = n.min(FFN_TILE).next_multiple_of(64);
        let weight = kind.bytes(inter, hidden);
        let load = kind.load_most(&mats.map(|mat| (mat.rows, mat.cols)));
        let mid = tile * inter * 4;
        self.bind()?;
        // Trọng số gate, up, down; hai chiếu và h; rồi vùng tạm cho đầu vào của khối hay lúc giải trọng số.
        let work = load.max(kind.bytes(tile, hidden.max(inter)));
        self.mma_grow(3 * weight + 3 * mid + work)?;
        let at = |off: usize| self.mma + off as u64;
        let w = [at(0), at(weight), at(2 * weight)];
        let [g, u, h, tmp] = [0, 1, 2, 3].map(|i| at(3 * weight + i * mid));
        for (mat, dst) in mats.into_iter().zip(w) {
            self.gemm_load(kind, &[mat], dst, tmp)?;
        }
        for t0 in (0..n).step_by(tile) {
            let m = tile.min(n - t0);
            let row = (t0 * hidden * 4) as u64;
            let from = (x + row, hidden);
            if kind == Gemm::Int8 {
                // gate và up dùng chung đầu vào đã đổi; tích SwiGLU ra thẳng int8.
                self.int_rows(from, tmp, (m, hidden))?;
                self.int_proj(tmp, w[0], g, (m, inter, hidden))?;
                self.int_proj(tmp, w[1], u, (m, inter, hidden))?;
                self.int_swiglu(g, u, h, (m, inter))?;
                self.int_proj(h, w[2], y + row, (m, hidden, inter))?;
                continue;
            }
            self.gemm(kind, from, w[0], g, tmp, (m, inter, hidden))?;
            self.gemm(kind, from, w[1], u, tmp, (m, inter, hidden))?;
            self.launch_swiglu(g, u, h, m * inter)?;
            self.gemm(kind, (h, inter), w[2], y + row, tmp, (m, hidden, inter))?;
        }
        Ok(())
    }
}
