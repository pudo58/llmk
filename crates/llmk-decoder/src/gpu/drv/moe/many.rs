//! MoE nhiều expert một lần (decode): router trên card, bảng con trỏ, trộn kết quả.

use super::*;

/// MoE nhiều token (lượt kiểm, router nhiều token).
pub(crate) trait MoeManyOps {
    /// Kernel `moe_route` của `n` token. `p`: logits, hàng bảng expert, gate của shared, `x`,
    /// rồi các vùng gate, up, h, down, bảng gate/up, bảng down, trọng số và kết quả router.
    /// `n > 1` dùng `moe_route_n`: block `t` dời từng vùng theo bước của `moe_gpu_many`.
    fn launch_route(
        &self,
        n: usize,
        p: [u64; 12],
        hidden_inter: (usize, usize),
        shared: [u64; 3],
    ) -> Result<(), GpuError>;

    /// D5: `moe_gpu` cho `n` token của một lớp trong lượt kiểm, không đợi card. Cùng kernel và
    /// cùng đầu vào với `moe_gpu` từng token nên từng token trùng bit; khác ở chỗ đặt dữ liệu:
    /// `xs` là `[n, hidden]` (mixed của HC theo lô) đọc tại chỗ, kết quả router của token `t`
    /// ghi thẳng vào `rbs + 128 t`, đầu ra ghi thẳng vào hàng `t` của `ys`, và SwiGLU của cả
    /// lô là một launch. So với vòng từng token: bớt 4 lần chép và 1 launch mỗi token.
    ///
    /// Đọc sớm: `early` nhận `[rb (32 từ mỗi token) | inject (n·hc) | x (n·hidden)]` ngay khi
    /// kernel chọn expert xong, trong lúc các GEMV expert còn chạy. Nhờ vậy host tính expert
    /// trượt song song với card thay vì sau khi card xong.
    #[allow(clippy::too_many_arguments)]
    fn moe_gpu_many(
        &mut self,
        router: DevMat,
        xs: u64,
        tab_row: u64,
        sgate: u64,
        kinds: [DevKind; 2],
        shared: (DevMat, DevMat, DevMat),
        pending: &[(u64, [u64; 4])],
        rbs: u64,
        ys: u64,
        n: usize,
        inj_hc: (u64, usize),
        early: &mut [f32],
    ) -> Result<(), GpuError>;

    /// M3: số byte một ô kết quả router hoãn (`route_defer`): 128 byte router + HC.
    fn route_slot_bytes(&self) -> usize;

    /// M3: đặt (khác 0) hoặc bỏ (0) ô device cho kết quả router của lần `moe_gpu` kế.
    fn set_route_defer(&self, ptr: u64);

    /// M3: đợi stream, đọc `n` ô router hoãn liền nhau từ `base` rồi tách rb, inject, mixed.
    fn route_slots_read(
        &mut self,
        base: u64,
        rbs: &mut [[u32; 25]],
        inject: &mut [f32],
        mixed: &mut [f32],
    ) -> Result<(), GpuError>;

    fn launch_swiglu(&self, gate: u64, up: u64, h: u64, n: usize) -> Result<(), GpuError>;

    fn launch_mix_experts(
        &self,
        down: u64,
        weights: u64,
        y: u64,
        hidden: usize,
        n: usize,
    ) -> Result<(), GpuError>;

    /// `moe_mix` cho `t` token: token `s` cộng các hàng `seg[s]..seg[s + 1]` của `down`, ghi
    /// vào con trỏ `dst[s]`.
    fn launch_mix_seg(
        &self,
        down: u64,
        weights: u64,
        seg: u64,
        dst: u64,
        hidden: usize,
        t: usize,
    ) -> Result<(), GpuError>;
}

impl MoeManyOps for Device {
    fn launch_route(
        &self,
        n: usize,
        mut p: [u64; 12],
        (hidden, inter): (usize, usize),
        shared: [u64; 3],
    ) -> Result<(), GpuError> {
        let mut phid = u32::try_from(hidden)
            .map_err(|_| GpuError::msg(llmk_env::tr!("hidden quá lớn", "hidden is too large")))?;
        let mut pint = u32::try_from(inter)
            .map_err(|_| GpuError::msg(llmk_env::tr!("inter quá lớn", "inter is too large")))?;
        let [mut psg, mut psu, mut psd] = shared;
        let [p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11] = &mut p;
        let mut args = [
            std::ptr::addr_of_mut!(*p0).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p1).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p2).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p3).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p4).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p5).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p6).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p7).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p8).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p9).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p10).cast::<c_void>(),
            std::ptr::addr_of_mut!(*p11).cast::<c_void>(),
            std::ptr::addr_of_mut!(phid).cast::<c_void>(),
            std::ptr::addr_of_mut!(pint).cast::<c_void>(),
            std::ptr::addr_of_mut!(psg).cast::<c_void>(),
            std::ptr::addr_of_mut!(psu).cast::<c_void>(),
            std::ptr::addr_of_mut!(psd).cast::<c_void>(),
        ];
        if n == 1 {
            self.enqueue(self.kernels[K_MOE_ROUTE], 1, 32, &mut args)
        } else {
            let grid = u32::try_from(n)
                .map_err(|_| GpuError::msg(llmk_env::tr!("lô quá lớn", "batch is too large")))?;
            self.enqueue(self.kernels[K_MOE_ROUTE_N], grid, 32, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_gpu_many(
        &mut self,
        router: DevMat,
        xs: u64,
        tab_row: u64,
        sgate: u64,
        kinds: [DevKind; 2],
        shared: (DevMat, DevMat, DevMat),
        pending: &[(u64, [u64; 4])],
        rbs: u64,
        ys: u64,
        n: usize,
        (inj, hc): (u64, usize),
        early: &mut [f32],
    ) -> Result<(), GpuError> {
        let hidden = router.cols;
        let (sg, su, sd) = shared;
        let inter = sg.rows;
        if n == 0
            || inj == 0
            || early.len() != n * (32 + hc + hidden)
            || router.rows != 256
            || [xs, rbs, ys]
                .iter()
                .any(|p| *p == 0 || !p.is_multiple_of(16))
            || !hidden.is_multiple_of(256)
            || !inter.is_multiple_of(256)
            || su.rows != inter
            || sd.rows != hidden
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "MoE GPU theo lô lệch kích thước",
                "batched GPU MoE size mismatch"
            )));
        }
        self.bind()?;
        write_entries(self, pending, !pending.is_empty())?;
        // Mỗi loại vùng liền nhau qua các token để SwiGLU chạy một lần.
        let i9 = 9 * inter;
        let d9 = 9 * hidden;
        let off_u = n * i9;
        let off_h = 2 * n * i9;
        let off_d = 3 * n * i9;
        let off_a = off_d + n * d9;
        let off_tg = off_a + n * 16;
        let off_td = off_tg + n * 108;
        let need = off_td + n * 54;
        self.grow_scratch(need.saturating_mul(4))?;
        self.grow_y(n * 256 * 4)?;
        let mats = ExpertMats::new(kinds, shared, hidden, inter);
        router_rows(self, router, xs, n)?;
        // Một launch chọn expert cho cả lô; bước dời vùng khớp `gen_route_n.py`.
        self.launch_route(
            n,
            [
                self.y,
                tab_row,
                sgate,
                xs,
                self.at(0),
                self.at(off_u),
                self.at(off_h),
                self.at(off_d),
                self.at(off_tg),
                self.at(off_td),
                self.at(off_a),
                rbs,
            ],
            (hidden, inter),
            mats.shared_ptrs(),
        )?;
        let early_bytes = std::mem::size_of_val(early);
        self.ensure_readback(early_bytes)?;
        {
            let stream = self.stream as *mut c_void;
            let mut at = self.rb_host;
            for (src, bytes) in [(rbs, n * 128), (inj, n * hc * 4), (xs, n * hidden * 4)] {
                // SAFETY: rb_host ghim đủ `early_bytes` (ensure_readback phía trên), ba đoạn nối
                // nhau vừa khít; nguồn là vùng device caller cấp đủ `bytes`; cùng stream.
                self.check(unsafe {
                    (self.api.dtoh_async)(at as *mut c_void, src, bytes, stream)
                })?;
                at += bytes;
            }
            // SAFETY: event do ensure_readback tạo, thuộc context này.
            self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
        }
        for t in 0..n {
            let x = xs + (t * hidden * 4) as u64;
            let (g, u) = (self.at(t * i9), self.at(off_u + t * i9));
            mats.gate_up(self, self.at(off_tg + t * 108), x, g, u)?;
        }
        self.launch_swiglu(self.at(0), self.at(off_u), self.at(off_h), n * i9)?;
        for t in 0..n {
            let (h, d) = (self.at(off_h + t * i9), self.at(off_d + t * d9));
            let (a, td) = (self.at(off_a + t * 16), self.at(off_td + t * 54));
            mats.down(self, td, h, d)?;
            self.launch_mix_experts(d, a, ys + (t * hidden * 4) as u64, hidden, 9)?;
        }
        self.event_wait(self.rb_event)?;
        // SAFETY: ba DtoH trước event đã xong; rb_host đủ `early.len()` f32, căn theo trang.
        let got = unsafe { std::slice::from_raw_parts(self.rb_host as *const f32, early.len()) };
        early.copy_from_slice(got);
        Ok(())
    }

    fn route_slot_bytes(&self) -> usize {
        let (off_mixed, rank, _, hidden) = self.hc_shape;
        128 + (off_mixed + hidden - rank) * 4
    }

    fn set_route_defer(&self, ptr: u64) {
        self.route_defer.set(ptr);
    }

    fn route_slots_read(
        &mut self,
        base: u64,
        rbs: &mut [[u32; 25]],
        inject: &mut [f32],
        mixed: &mut [f32],
    ) -> Result<(), GpuError> {
        let (off_mixed, rank, hc, hidden) = self.hc_shape;
        let n = rbs.len();
        let slot = self.route_slot_bytes();
        if inject.len() != n * hc || mixed.len() != n * hidden {
            return Err(GpuError::msg(llmk_env::tr!(
                "ô router lệch kích thước",
                "router slot size mismatch"
            )));
        }
        let mut host = vec![0u8; n * slot];
        self.download_staged(base, &mut host)?;
        for t in 0..n {
            let bytes = &host[t * slot..(t + 1) * slot];
            let word = |i: usize| {
                u32::from_le_bytes([
                    bytes[4 * i],
                    bytes[4 * i + 1],
                    bytes[4 * i + 2],
                    bytes[4 * i + 3],
                ])
            };
            for (i, w) in rbs[t].iter_mut().enumerate() {
                *w = word(i);
            }
            let f = |i: usize| f32::from_bits(word(32 + i));
            for s in 0..hc {
                inject[t * hc + s] = f(s);
            }
            let m0 = off_mixed - rank;
            for j in 0..hidden {
                mixed[t * hidden + j] = f(m0 + j);
            }
        }
        Ok(())
    }

    fn launch_swiglu(&self, gate: u64, up: u64, h: u64, n: usize) -> Result<(), GpuError> {
        let Some(count) = u32::try_from(n).ok() else {
            return Err(GpuError::msg(llmk_env::tr!(
                "SwiGLU quá dài",
                "SwiGLU is too long"
            )));
        };
        let mut pg = gate;
        let mut pu = up;
        let mut ph = h;
        let mut pn = count;
        let mut args = args![pg, pu, ph, pn];
        self.enqueue(self.kernels[K_SWIGLU], count.div_ceil(VEC), VEC, &mut args)
    }

    fn launch_mix_experts(
        &self,
        down: u64,
        weights: u64,
        y: u64,
        hidden: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let Some(hid) = u32::try_from(hidden).ok() else {
            return Err(GpuError::msg(llmk_env::tr!(
                "hidden quá dài",
                "hidden is too long"
            )));
        };
        let Some(count) = u32::try_from(n).ok() else {
            return Err(GpuError::msg(llmk_env::tr!(
                "quá nhiều expert",
                "too many experts"
            )));
        };
        let mut pdown = down;
        let mut pa = weights;
        let mut py = y;
        let mut phidden = hid;
        let mut pn = count;
        let mut args = args![pdown, pa, py, phidden, pn];
        self.enqueue(self.kernels[K_MOE], hid.div_ceil(VEC), VEC, &mut args)
    }

    fn launch_mix_seg(
        &self,
        down: u64,
        weights: u64,
        seg: u64,
        dst: u64,
        hidden: usize,
        t: usize,
    ) -> Result<(), GpuError> {
        let (Ok(hid), Ok(count)) = (u32::try_from(hidden), u32::try_from(t)) else {
            return Err(GpuError::msg(llmk_env::tr!(
                "expert nguội quá lớn",
                "cold expert is too large"
            )));
        };
        let mut pdown = down;
        let mut pa = weights;
        let mut pseg = seg;
        let mut pdst = dst;
        let mut phidden = hid;
        let mut args = args![pdown, pa, pseg, pdst, phidden];
        self.enqueue_2d(
            self.kernels[K_MOE_MIX_SEG],
            hid.div_ceil(VEC),
            count,
            VEC,
            &mut args,
        )
    }
}

/// Logits router của `n` token vào `y`, 256 số mỗi hàng. Router F16/F32 chạy một launch `gemv_rows`
/// cho cả lô (cùng phép cộng với `gemv`), kiểu khác từng token.
fn router_rows(dev: &mut Device, router: DevMat, xs: u64, n: usize) -> Result<(), GpuError> {
    let hidden = router.cols;
    if !matches!(router.kind, DevKind::F16 | DevKind::F32) {
        for t in 0..n {
            let x = xs + (t * hidden * 4) as u64;
            dev.launch_kind(router, x, dev.y + (t * 256 * 4) as u64)?;
        }
        return Ok(());
    }
    let mut pw = router.ptr;
    let mut px = xs;
    let mut py = dev.y;
    let mut pcols = hidden as u32;
    let mut pesz = if matches!(router.kind, DevKind::F16) {
        2u32
    } else {
        4
    };
    let mut pxs = hidden as u32;
    let mut pys = 256u32;
    let mut args = args![pw, px, py, pcols, pesz, pxs, pys];
    dev.enqueue_2d(dev.kernels[K_GEMV_ROWS], 256, n as u32, BLOCK, &mut args)
}
