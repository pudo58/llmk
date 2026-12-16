//! K12d: họ kernel MoE prefill nhanh trùng byte (`moe_fast.ptx`, cờ `LLMK_GPU_MOE_FAST`).
//!
//! - `dequant_fast` / `mma_deq_grp_fast`: giải lượng tử Q4_K/Q6_K 1 warp/khối, ghi `v4.u32`.
//! - `mma_gu_t32/t64`, `mma_gu_grp_t32/t64`: gate/up + SiLU dùng `cp.async` + swizzle XOR + `ldmatrix`.
//! - `mma_dn_t32/t64`: chiếu down + scatter-FMA dùng `cp.async` + swizzle XOR + `ldmatrix`.

use super::*;

/// `LLMK_GPU_MOE_FAST` (mặc định bật, `0` tắt): dùng họ kernel MoE prefill nhanh trùng byte.
pub(crate) fn moe_fast_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_MOE_FAST.on())
}

/// Kiểm tra căn lề cho đường giải lượng tử vector hoá (Q4_K cần nguồn căn 16 byte, Q6_K căn 2 byte).
fn deq_aligned(src: u64, dst: u64, kind: u32) -> bool {
    dst.is_multiple_of(16)
        && if kind == 0 {
            src.is_multiple_of(16)
        } else {
            src.is_multiple_of(2)
        }
}

/// Khởi chạy họ kernel MoE nhanh trùng byte (`moe_fast.ptx`).
pub(crate) trait MoeFastOps {
    /// Giải lượng tử Q4_K/Q6_K vector hoá 1 warp/khối, trùng từng bit với `dequant`.
    fn launch_dequant_fast(
        &self,
        src: u64,
        dst: u64,
        blocks: u32,
        kind: u32,
    ) -> Result<(), GpuError>;

    /// Giải lượng tử nhóm tối đa 6 ma trận Q4_K/Q6_K, trùng từng bit với `mma_deq_grp`.
    fn launch_deq_grp_fast(
        &self,
        dst: u64,
        stride: usize,
        srcs: [u64; 6],
        kinds: u32,
        blocks: u32,
        count: usize,
    ) -> Result<(), GpuError>;

    /// Gate/up + SiLU chia khối cho một expert / shared, trùng từng bit với `mma_gu`.
    #[allow(clippy::too_many_arguments)]
    fn launch_mma_gu_fast(
        &self,
        xh: u64,
        wg: u64,
        wu: u64,
        h: u64,
        m_pad: u32,
        k: u32,
        n: u32,
        use_t64: bool,
    ) -> Result<(), GpuError>;

    /// Gate/up + SiLU chia khối cho nhóm 1..=3 expert nóng, trùng từng bit với `mma_gu_grp`.
    #[allow(clippy::too_many_arguments)]
    fn launch_mma_gu_grp_fast(
        &self,
        xh: u64,
        gu: [u64; 6],
        h: u64,
        k: u32,
        n: u32,
        row_at: [usize; 3],
        m_pads: [usize; 3],
        g: usize,
        use_t64: bool,
    ) -> Result<(), GpuError>;

    /// Chiếu down + scatter-FMA chia khối, trùng từng bit với `mma_dn`.
    #[allow(clippy::too_many_arguments)]
    fn launch_mma_dn_fast(
        &self,
        h: u64,
        wd: u64,
        idx: u64,
        wt: u64,
        out: u64,
        k: u32,
        n: u32,
        m: u32,
        use_t64: bool,
    ) -> Result<(), GpuError>;
}

impl MoeFastOps for Device {
    fn launch_dequant_fast(
        &self,
        mut src: u64,
        mut dst: u64,
        mut blocks: u32,
        mut kind: u32,
    ) -> Result<(), GpuError> {
        if !deq_aligned(src, dst, kind) || blocks == 0 {
            let mut args = [
                std::ptr::addr_of_mut!(src).cast::<c_void>(),
                std::ptr::addr_of_mut!(dst).cast::<c_void>(),
                std::ptr::addr_of_mut!(kind).cast::<c_void>(),
            ];
            return self.enqueue(self.kernels[K_DEQUANT], blocks, DEQUANT_BLOCK, &mut args);
        }
        let mut args = [
            std::ptr::addr_of_mut!(src).cast::<c_void>(),
            std::ptr::addr_of_mut!(dst).cast::<c_void>(),
            std::ptr::addr_of_mut!(kind).cast::<c_void>(),
            std::ptr::addr_of_mut!(blocks).cast::<c_void>(),
        ];
        self.enqueue(
            self.kernels[K_DEQUANT_FAST],
            blocks.div_ceil(4),
            128,
            &mut args,
        )
    }

    fn launch_deq_grp_fast(
        &self,
        mut dst: u64,
        stride: usize,
        srcs: [u64; 6],
        mut kinds: u32,
        mut blocks: u32,
        count: usize,
    ) -> Result<(), GpuError> {
        let mut pstride = stride as u64;
        let [mut s0, mut s1, mut s2, mut s3, mut s4, mut s5] = srcs;
        let aligned = dst.is_multiple_of(16)
            && stride.is_multiple_of(16)
            && (0..count).all(|i| deq_aligned(srcs[i], dst, (kinds >> i) & 1));
        if !aligned || blocks == 0 {
            let mut args = [
                std::ptr::addr_of_mut!(dst).cast::<c_void>(),
                std::ptr::addr_of_mut!(pstride).cast::<c_void>(),
                std::ptr::addr_of_mut!(s0).cast::<c_void>(),
                std::ptr::addr_of_mut!(s1).cast::<c_void>(),
                std::ptr::addr_of_mut!(s2).cast::<c_void>(),
                std::ptr::addr_of_mut!(s3).cast::<c_void>(),
                std::ptr::addr_of_mut!(s4).cast::<c_void>(),
                std::ptr::addr_of_mut!(s5).cast::<c_void>(),
                std::ptr::addr_of_mut!(kinds).cast::<c_void>(),
            ];
            return self.enqueue_2d(
                self.kernels[K_DEQUANT_GRP],
                blocks,
                count as u32,
                DEQUANT_BLOCK,
                &mut args,
            );
        }
        let mut args = [
            std::ptr::addr_of_mut!(dst).cast::<c_void>(),
            std::ptr::addr_of_mut!(pstride).cast::<c_void>(),
            std::ptr::addr_of_mut!(s0).cast::<c_void>(),
            std::ptr::addr_of_mut!(s1).cast::<c_void>(),
            std::ptr::addr_of_mut!(s2).cast::<c_void>(),
            std::ptr::addr_of_mut!(s3).cast::<c_void>(),
            std::ptr::addr_of_mut!(s4).cast::<c_void>(),
            std::ptr::addr_of_mut!(s5).cast::<c_void>(),
            std::ptr::addr_of_mut!(kinds).cast::<c_void>(),
            std::ptr::addr_of_mut!(blocks).cast::<c_void>(),
        ];
        self.enqueue_2d(
            self.kernels[K_DEQUANT_GRP_FAST],
            blocks.div_ceil(4),
            count as u32,
            128,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mma_gu_fast(
        &self,
        mut xh: u64,
        mut wg: u64,
        mut wu: u64,
        mut h: u64,
        mut m_pad: u32,
        mut k: u32,
        mut n: u32,
        use_t64: bool,
    ) -> Result<(), GpuError> {
        if !k.is_multiple_of(32) || !n.is_multiple_of(64) || !m_pad.is_multiple_of(16) || m_pad == 0
        {
            let mut args = [
                std::ptr::addr_of_mut!(xh).cast::<c_void>(),
                std::ptr::addr_of_mut!(wg).cast::<c_void>(),
                std::ptr::addr_of_mut!(wu).cast::<c_void>(),
                std::ptr::addr_of_mut!(h).cast::<c_void>(),
                std::ptr::addr_of_mut!(k).cast::<c_void>(),
                std::ptr::addr_of_mut!(n).cast::<c_void>(),
            ];
            return self.enqueue_2d(self.kernels[K_MMA_GU], n / 128, m_pad / 16, 128, &mut args);
        }
        let (kidx, bm, block) = if use_t64 {
            (K_MMA_GU_T64, 64u32, 256u32)
        } else {
            (K_MMA_GU_T32, 32u32, 128u32)
        };
        let mut args = [
            std::ptr::addr_of_mut!(xh).cast::<c_void>(),
            std::ptr::addr_of_mut!(wg).cast::<c_void>(),
            std::ptr::addr_of_mut!(wu).cast::<c_void>(),
            std::ptr::addr_of_mut!(h).cast::<c_void>(),
            std::ptr::addr_of_mut!(k).cast::<c_void>(),
            std::ptr::addr_of_mut!(n).cast::<c_void>(),
            std::ptr::addr_of_mut!(m_pad).cast::<c_void>(),
        ];
        self.enqueue_2d(
            self.kernels[kidx],
            n / 64,
            m_pad.div_ceil(bm),
            block,
            &mut args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mma_gu_grp_fast(
        &self,
        mut xh: u64,
        gu: [u64; 6],
        mut h: u64,
        mut k: u32,
        mut n: u32,
        row_at: [usize; 3],
        m_pads: [usize; 3],
        g: usize,
        use_t64: bool,
    ) -> Result<(), GpuError> {
        let (kidx, bm, block) = if use_t64 {
            (K_MMA_GU_GRP_T64, 64usize, 256u32)
        } else {
            (K_MMA_GU_GRP_T32, 32usize, 128u32)
        };
        let mut tiles = [0u32; 3];
        for j in 0..g {
            tiles[j] = m_pads[j].div_ceil(bm) as u32;
        }
        let total_tiles = tiles[0] + tiles[1] + tiles[2];
        let mut t1 = if g > 1 { tiles[0] } else { u32::MAX };
        let mut t2 = if g > 2 { tiles[0] + tiles[1] } else { u32::MAX };
        let mut r1 = row_at[1] as u32;
        let mut r2 = row_at[2] as u32;
        let mut m0 = (row_at[0] + m_pads[0]) as u32;
        let mut m1 = if g > 1 {
            (row_at[1] + m_pads[1]) as u32
        } else {
            0
        };
        let mut m2 = if g > 2 {
            (row_at[2] + m_pads[2]) as u32
        } else {
            0
        };
        let [mut g0, mut u0, mut g1, mut u1, mut g2, mut u2] = gu;
        let mut args = [
            std::ptr::addr_of_mut!(xh).cast::<c_void>(),
            std::ptr::addr_of_mut!(g0).cast::<c_void>(),
            std::ptr::addr_of_mut!(u0).cast::<c_void>(),
            std::ptr::addr_of_mut!(g1).cast::<c_void>(),
            std::ptr::addr_of_mut!(u1).cast::<c_void>(),
            std::ptr::addr_of_mut!(g2).cast::<c_void>(),
            std::ptr::addr_of_mut!(u2).cast::<c_void>(),
            std::ptr::addr_of_mut!(h).cast::<c_void>(),
            std::ptr::addr_of_mut!(k).cast::<c_void>(),
            std::ptr::addr_of_mut!(n).cast::<c_void>(),
            std::ptr::addr_of_mut!(r1).cast::<c_void>(),
            std::ptr::addr_of_mut!(r2).cast::<c_void>(),
            std::ptr::addr_of_mut!(m0).cast::<c_void>(),
            std::ptr::addr_of_mut!(m1).cast::<c_void>(),
            std::ptr::addr_of_mut!(m2).cast::<c_void>(),
            std::ptr::addr_of_mut!(t1).cast::<c_void>(),
            std::ptr::addr_of_mut!(t2).cast::<c_void>(),
        ];
        self.enqueue_2d(self.kernels[kidx], n / 64, total_tiles, block, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mma_dn_fast(
        &self,
        mut h: u64,
        mut wd: u64,
        mut idx: u64,
        mut wt: u64,
        mut out: u64,
        mut k: u32,
        mut n: u32,
        mut m: u32,
        use_t64: bool,
    ) -> Result<(), GpuError> {
        if !k.is_multiple_of(32) || !n.is_multiple_of(64) || m == 0 {
            let mp = m.next_multiple_of(16);
            let mut args = [
                std::ptr::addr_of_mut!(h).cast::<c_void>(),
                std::ptr::addr_of_mut!(wd).cast::<c_void>(),
                std::ptr::addr_of_mut!(idx).cast::<c_void>(),
                std::ptr::addr_of_mut!(wt).cast::<c_void>(),
                std::ptr::addr_of_mut!(out).cast::<c_void>(),
                std::ptr::addr_of_mut!(k).cast::<c_void>(),
                std::ptr::addr_of_mut!(n).cast::<c_void>(),
                std::ptr::addr_of_mut!(m).cast::<c_void>(),
            ];
            return self.enqueue_2d(self.kernels[K_MMA_DN], n / 256, mp / 16, 128, &mut args);
        }
        let (kidx, bm) = if use_t64 {
            (K_MMA_DN_T64, 64u32)
        } else {
            (K_MMA_DN_T32, 32u32)
        };
        let mut args = [
            std::ptr::addr_of_mut!(h).cast::<c_void>(),
            std::ptr::addr_of_mut!(wd).cast::<c_void>(),
            std::ptr::addr_of_mut!(idx).cast::<c_void>(),
            std::ptr::addr_of_mut!(wt).cast::<c_void>(),
            std::ptr::addr_of_mut!(out).cast::<c_void>(),
            std::ptr::addr_of_mut!(k).cast::<c_void>(),
            std::ptr::addr_of_mut!(n).cast::<c_void>(),
            std::ptr::addr_of_mut!(m).cast::<c_void>(),
        ];
        self.enqueue_2d(self.kernels[kidx], n / 64, m.div_ceil(bm), 128, &mut args)
    }
}
