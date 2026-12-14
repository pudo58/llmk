//! MoE trên card: expert gộp, route trên GPU (L16/L17), SwiGLU và trộn expert.

use super::*;

/// Bước A2: số token mỗi khối của `moe_route_batch` (buffer tạm ~3 MB với shared 512).
const ROUTE_BATCH_TILE: usize = 256;

pub(crate) struct MoeLaunch<'a> {
    pub gates: &'a [DevMat],
    pub ups: &'a [DevMat],
    pub downs: &'a [DevMat],
    pub weights: &'a [f32],
    /// `(gate, up, down)` của expert dùng chung, cộng thêm với `shared_gain`.
    pub shared: Option<(DevMat, DevMat, DevMat)>,
    pub shared_gain: f32,
    pub x: &'a [f32],
    /// `x` đã nằm trên card (căn 16 byte) thì khỏi chép lên; 0 là chép `x`.
    pub x_dev: u64,
    pub hidden: usize,
    pub intermediate: usize,
}

impl Device {
    #[cfg(test)]
    pub(super) fn moe(&mut self, job: &MoeLaunch<'_>, y: &mut [f32]) -> Result<(), GpuError> {
        if y.len() != job.hidden {
            return Err(GpuError::msg("MoE lệch kích thước"));
        }
        let y_ptr = self.moe_enqueue(job)?;
        self.finish_into(y_ptr, y)
    }

    /// Xếp MoE (expert routed trên card và shared) lên stream, không đợi.
    /// Trả con trỏ device của `y`; đọc bằng `finish_into` trước lần dùng scratch kế.
    pub(crate) fn moe_enqueue(&mut self, job: &MoeLaunch<'_>) -> Result<u64, GpuError> {
        let routed = job.weights.len();
        if (routed == 0 && job.shared.is_none())
            || job.gates.len() != routed
            || job.ups.len() != routed
            || job.downs.len() != routed
            || (job.x.len() != job.hidden && (job.x_dev == 0 || !job.x_dev.is_multiple_of(16)))
        {
            return Err(GpuError::msg("MoE lệch kích thước"));
        }
        let mut gates = job.gates.to_vec();
        let mut ups = job.ups.to_vec();
        let mut downs = job.downs.to_vec();
        let mut weights = job.weights.to_vec();
        if let Some((gate, up, down)) = job.shared {
            gates.push(gate);
            ups.push(up);
            downs.push(down);
            weights.push(job.shared_gain);
        }
        let n = weights.len();
        let inter = job.intermediate;
        let hid = job.hidden;
        let off_gate = 0usize;
        let off_up = off_gate + n * inter;
        let off_h = off_up + n * inter;
        let off_down = off_h + n * inter;
        let off_y = off_down + n * hid;
        let off_a = off_y + hid;
        // Bảng con trỏ cho kernel batched: 3 u64 mỗi ma trận, căn 8 byte.
        let off_tab = (off_a + n).next_multiple_of(2);
        let need = off_tab + 2 * 3 * 3 * n;
        self.bind()?;
        self.grow_scratch(need.saturating_mul(4))?;
        // L6: `x` của MoE chính là `mixed` HC đã nằm trên card; dùng thẳng, bỏ một HtoD.
        let x_ptr = if job.x_dev != 0 && job.x_dev.is_multiple_of(16) {
            job.x_dev
        } else {
            self.grow_x(hid.saturating_mul(4))?;
            self.htod_bytes(self.x, f32_bytes(job.x))?;
            self.x
        };
        let mut first = Vec::with_capacity(2 * n);
        for i in 0..n {
            let gate = gates[i];
            let up = ups[i];
            if gate.rows != inter || gate.cols != hid || up.rows != inter || up.cols != hid {
                return Err(GpuError::msg("gate/up lệch hidden"));
            }
            first.push((gate, x_ptr, self.at(off_gate + i * inter)));
            first.push((up, x_ptr, self.at(off_up + i * inter)));
        }
        let mut second = Vec::with_capacity(n);
        for (i, down) in downs.iter().copied().enumerate() {
            if down.rows != hid || down.cols != inter {
                return Err(GpuError::msg("down lệch hidden"));
            }
            second.push((
                down,
                self.at(off_h + i * inter),
                self.at(off_down + i * hid),
            ));
        }
        // L7: hệ số expert và bảng con trỏ đi chung một HtoD.
        let plan = self.batch_tables(&[&first, &second], off_tab, Some((off_a, &weights)))?;
        self.wait_copies()?;
        self.launch_batches(&first, &plan[0])?;
        self.launch_swiglu(
            self.at(off_gate),
            self.at(off_up),
            self.at(off_h),
            n * inter,
        )?;
        self.launch_batches(&second, &plan[1])?;
        self.launch_mix_experts(self.at(off_down), self.at(off_a), self.at(off_y), hid, n)?;
        Ok(self.at(off_y))
    }

    /// L16: MoE chọn expert trên card. Router GEMV, `moe_route` (softmax, top-8, gain, tra bảng
    /// expert `tab_row`, dựng bảng con trỏ batched), rồi gate/up/swiglu/down/mix của expert
    /// trúng + shared xếp luôn, không đợi host. Host chỉ đợi event đọc sớm (ID, trọng số, cờ
    /// trúng, `inject`, `mixed`). `pending`: các ô bảng (địa chỉ, 4 u64) cần ghi trước, sau
    /// khi stream tính đợi copy expert. Trả con trỏ `y` (cộng của expert trúng + shared).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gpu(
        &mut self,
        router: DevMat,
        x_dev: u64,
        tab_row: u64,
        sgate: u64,
        kinds: [DevKind; 2],
        shared: (DevMat, DevMat, DevMat),
        inter: usize,
        pending: &[(u64, [u64; 4])],
        inject: &mut [f32],
        mixed: &mut [f32],
        rb: &mut [u32; 25],
    ) -> Result<u64, GpuError> {
        let (off_mixed, rank, hc, hidden) = self.hc_shape;
        let (sg, su, sd) = shared;
        if self.hcb == 0
            || inject.len() != hc
            || mixed.len() != hidden
            || router.rows != 256
            || router.cols != hidden
            || !x_dev.is_multiple_of(16)
            || !hidden.is_multiple_of(256)
            || !inter.is_multiple_of(256)
            || sg.rows != inter
            || su.rows != inter
            || sd.rows != hidden
        {
            return Err(GpuError::msg("MoE GPU route lệch kích thước"));
        }
        self.bind()?;
        if !pending.is_empty() {
            self.wait_copies()?;
            for (addr, entry) in pending {
                let bytes: Vec<u8> = entry.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.htod_bytes(*addr, &bytes)?;
            }
        }
        let i9 = 9 * inter;
        let off_g = 0usize;
        let off_u = i9;
        let off_h = 2 * i9;
        let off_d = 3 * i9;
        let off_y = off_d + 9 * hidden;
        let off_a = off_y + hidden;
        let off_tg = off_a + 16;
        let off_td = off_tg + 108;
        let off_rb = off_td + 54;
        let need = off_rb + 32;
        self.grow_scratch(need.saturating_mul(4))?;
        self.grow_y(256 * 4)?;
        let logits = self.y;
        self.launch_kind(router, x_dev, logits)?;
        let (g, u, h, d) = (
            self.at(off_g),
            self.at(off_u),
            self.at(off_h),
            self.at(off_d),
        );
        let (y, a, tg, td, rbd) = (
            self.at(off_y),
            self.at(off_a),
            self.at(off_tg),
            self.at(off_td),
            self.at(off_rb),
        );
        // L17: shared vào ô 8 của bảng batched khi cùng kiểu và hình dạng với routed.
        let batched_shared = sg.kind as u32 == kinds[0] as u32
            && su.kind as u32 == kinds[0] as u32
            && sd.kind as u32 == kinds[1] as u32
            && sg.cols == hidden
            && su.cols == hidden
            && sd.cols == inter;
        let (psg, psu, psd) = if batched_shared {
            (sg.ptr, su.ptr, sd.ptr)
        } else {
            (0u64, 0u64, 0u64)
        };
        self.launch_route(
            1,
            [logits, tab_row, sgate, x_dev, g, u, h, d, tg, td, a, rbd],
            (hidden, inter),
            [psg, psu, psd],
        )?;
        let hc_floats = off_mixed + hidden - rank;
        let defer = self.route_defer.get();
        if defer != 0 {
            // M3: kết quả router (100 byte) + HC (`hc_floats` f32) sang ô device của token, không đợi.
            self.dtod(defer, rbd, 100)?;
            self.dtod(
                defer + 128,
                self.hcb + (rank.saturating_mul(4) as u64),
                hc_floats.saturating_mul(4),
            )?;
        } else {
            self.ensure_readback(128 + hc_floats.saturating_mul(4))?;
            let stream = self.stream as *mut c_void;
            // SAFETY: rb_host ghim, đủ chỗ; nguồn là bộ nhớ device của context; cùng stream.
            self.check(unsafe {
                (self.api.dtoh_async)(self.rb_host as *mut c_void, rbd, 100, stream)
            })?;
            // SAFETY: rb_host ghim đủ chỗ từ offset 128 (ensure_readback phía trên); nguồn nằm trong hcb của context; cùng stream.
            self.check(unsafe {
                (self.api.dtoh_async)(
                    (self.rb_host + 128) as *mut c_void,
                    self.hcb + (rank.saturating_mul(4) as u64),
                    hc_floats.saturating_mul(4),
                    stream,
                )
            })?;
            // SAFETY: event do ensure_readback tạo.
            self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
        }
        let gu = DevMat {
            ptr: 0,
            rows: inter,
            cols: hidden,
            kind: kinds[0],
        };
        let dm = DevMat {
            ptr: 0,
            rows: hidden,
            cols: inter,
            kind: kinds[1],
        };
        if batched_shared {
            self.launch_q2_batch(gu, tg, tg + 144, tg + 288, 18)?;
        } else {
            self.launch_q2_batch(gu, tg, tg + 144, tg + 288, 16)?;
            self.launch_kind(sg, x_dev, g + (8 * inter * 4) as u64)?;
            self.launch_kind(su, x_dev, u + (8 * inter * 4) as u64)?;
        }
        self.launch_swiglu(g, u, h, i9)?;
        if batched_shared {
            self.launch_q2_batch(dm, td, td + 72, td + 144, 9)?;
        } else {
            self.launch_q2_batch(dm, td, td + 72, td + 144, 8)?;
            self.launch_kind(sd, h + (8 * inter * 4) as u64, d + (8 * hidden * 4) as u64)?;
        }
        self.launch_mix_experts(d, a, y, hidden, 9)?;
        if defer != 0 {
            return Ok(y);
        }
        // SAFETY: event vừa ghi trên stream này.
        self.event_wait(self.rb_event)?;
        // SAFETY: DtoH trước event đã xong; rb_host đủ 128 byte + `hc_floats` f32.
        let words = unsafe { std::slice::from_raw_parts(self.rb_host as *const u32, 25) };
        rb.copy_from_slice(words);
        // SAFETY: như trên.
        let hcv =
            unsafe { std::slice::from_raw_parts((self.rb_host + 128) as *const f32, hc_floats) };
        inject.copy_from_slice(&hcv[..hc]);
        mixed.copy_from_slice(&hcv[off_mixed - rank..off_mixed - rank + hidden]);
        Ok(y)
    }

    /// Kernel `moe_route` của `n` token. `p`: logits, hàng bảng expert, gate của shared, `x`,
    /// rồi các vùng gate, up, h, down, bảng gate/up, bảng down, trọng số và kết quả router.
    /// `n > 1` dùng `moe_route_n`: block `t` dời từng vùng theo bước của `moe_gpu_many`.
    fn launch_route(
        &self,
        n: usize,
        mut p: [u64; 12],
        (hidden, inter): (usize, usize),
        shared: [u64; 3],
    ) -> Result<(), GpuError> {
        let mut phid = u32::try_from(hidden).map_err(|_| GpuError::msg("hidden quá lớn"))?;
        let mut pint = u32::try_from(inter).map_err(|_| GpuError::msg("inter quá lớn"))?;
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
            let grid = u32::try_from(n).map_err(|_| GpuError::msg("lô quá lớn"))?;
            self.enqueue(self.kernels[K_MOE_ROUTE_N], grid, 32, &mut args)
        }
    }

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
    pub(crate) fn moe_gpu_many(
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
            return Err(GpuError::msg("MoE GPU theo lô lệch kích thước"));
        }
        self.bind()?;
        if !pending.is_empty() {
            self.wait_copies()?;
            for (addr, entry) in pending {
                let bytes: Vec<u8> = entry.iter().flat_map(|v| v.to_le_bytes()).collect();
                self.htod_bytes(*addr, &bytes)?;
            }
        }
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
        let batched_shared = sg.kind as u32 == kinds[0] as u32
            && su.kind as u32 == kinds[0] as u32
            && sd.kind as u32 == kinds[1] as u32
            && sg.cols == hidden
            && su.cols == hidden
            && sd.cols == inter;
        let shared_ptrs = if batched_shared {
            [sg.ptr, su.ptr, sd.ptr]
        } else {
            [0; 3]
        };
        let gu = DevMat {
            ptr: 0,
            rows: inter,
            cols: hidden,
            kind: kinds[0],
        };
        let dm = DevMat {
            ptr: 0,
            rows: hidden,
            cols: inter,
            kind: kinds[1],
        };
        let last = (8 * inter * 4) as u64;
        // Router F16/F32: một launch `gemv_rows` cho cả lô (cùng phép cộng với `gemv`).
        let rows_router = matches!(router.kind, DevKind::F16 | DevKind::F32);
        if rows_router {
            let mut pw = router.ptr;
            let mut px = xs;
            let mut py = self.y;
            let mut pcols = hidden as u32;
            let mut pesz = if matches!(router.kind, DevKind::F16) {
                2u32
            } else {
                4
            };
            let mut pxs = hidden as u32;
            let mut pys = 256u32;
            let mut args = [
                std::ptr::addr_of_mut!(pw).cast::<c_void>(),
                std::ptr::addr_of_mut!(px).cast::<c_void>(),
                std::ptr::addr_of_mut!(py).cast::<c_void>(),
                std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
                std::ptr::addr_of_mut!(pesz).cast::<c_void>(),
                std::ptr::addr_of_mut!(pxs).cast::<c_void>(),
                std::ptr::addr_of_mut!(pys).cast::<c_void>(),
            ];
            self.enqueue_2d(self.kernels[K_GEMV_ROWS], 256, n as u32, BLOCK, &mut args)?;
        } else {
            for t in 0..n {
                let x = xs + (t * hidden * 4) as u64;
                self.launch_kind(router, x, self.y + (t * 256 * 4) as u64)?;
            }
        }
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
            shared_ptrs,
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
            let tg = self.at(off_tg + t * 108);
            if batched_shared {
                self.launch_q2_batch(gu, tg, tg + 144, tg + 288, 18)?;
            } else {
                self.launch_q2_batch(gu, tg, tg + 144, tg + 288, 16)?;
                self.launch_kind(sg, x, g + last)?;
                self.launch_kind(su, x, u + last)?;
            }
        }
        self.launch_swiglu(self.at(0), self.at(off_u), self.at(off_h), n * i9)?;
        for t in 0..n {
            let (h, d) = (self.at(off_h + t * i9), self.at(off_d + t * d9));
            let (a, td) = (self.at(off_a + t * 16), self.at(off_td + t * 54));
            if batched_shared {
                self.launch_q2_batch(dm, td, td + 72, td + 144, 9)?;
            } else {
                self.launch_q2_batch(dm, td, td + 72, td + 144, 8)?;
                self.launch_kind(sd, h + last, d + (8 * hidden * 4) as u64)?;
            }
            self.launch_mix_experts(d, a, ys + (t * hidden * 4) as u64, hidden, 9)?;
        }
        self.event_wait(self.rb_event)?;
        // SAFETY: ba DtoH trước event đã xong; rb_host đủ `early.len()` f32, căn theo trang.
        let got = unsafe { std::slice::from_raw_parts(self.rb_host as *const f32, early.len()) };
        early.copy_from_slice(got);
        Ok(())
    }

    /// Bước A2: router + shared expert của cả lô prefill trên card, theo khối
    /// `ROUTE_BATCH_TILE` token. `x` là `[n, hidden]` (mixed của HC, căn 16 byte). Mỗi khối:
    /// GEMV router từng token (`gemv_rows`, cùng phép cộng với `gemv`), `moe_route_b` (cùng
    /// softmax/top-8/gain với `moe_route`, mọi expert routed báo trượt), GEMM gate/up của
    /// shared (`q4gemm8`/`q6gemm8`), SwiGLU, GEMM down thẳng vào `ys` (`[n, hidden]`), rồi
    /// `moe_gain_b` nhân gain tại chỗ. Đợi card một lần, đọc `rbs` rồi trả buffer tạm.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_route_batch(
        &mut self,
        router: DevMat,
        sgate: u64,
        shared: (DevMat, DevMat, DevMat),
        x: u64,
        hidden: usize,
        ys: u64,
        rbs: &mut [[u32; 25]],
    ) -> Result<(), GpuError> {
        let n = rbs.len();
        let (sg, su, sd) = shared;
        let inter = sg.rows;
        let quant = |m: &DevMat| matches!(m.kind, DevKind::Q4 | DevKind::Q6);
        if n == 0
            || router.rows != 256
            || router.cols != hidden
            || !matches!(router.kind, DevKind::F16 | DevKind::F32)
            || !quant(&sg)
            || !quant(&su)
            || !quant(&sd)
            || sg.cols != hidden
            || su.cols != hidden
            || su.rows != inter
            || sd.rows != hidden
            || sd.cols != inter
            || !x.is_multiple_of(16)
            || !ys.is_multiple_of(16)
            || !hidden.is_multiple_of(256)
            || !inter.is_multiple_of(256)
            || u32::try_from(n.saturating_mul(hidden.max(inter))).is_err()
        {
            return Err(GpuError::msg("router theo lô lệch kích thước"));
        }
        self.bind()?;
        let tile = n.min(ROUTE_BATCH_TILE);
        let pad = |b: usize| b.next_multiple_of(256);
        let off_gain = pad(tile * 256 * 4);
        let off_g = off_gain + pad(tile * 4);
        let off_u = off_g + pad(tile * inter * 4);
        let off_h = off_u + pad(tile * inter * 4);
        let off_rb = off_h + pad(tile * inter * 4);
        let total = off_rb + n * 128;
        let mma = (hidden, inter) == (2048, 512) && n >= 16 && super::super::dense_stage() >= 6;
        let extra = if mma {
            3 * hidden * inter * 2 + tile.next_multiple_of(16) * (hidden + inter) * 2
        } else {
            0
        };
        let (buf, expanded) = match self.alloc(total + extra) {
            Ok(p) => (p, if mma { p + total as u64 } else { 0 }),
            Err(e) if mma && e.code == CUDA_OOM => (self.alloc(total)?, 0),
            Err(e) => return Err(e),
        };
        let run = self.moe_route_batch_in(
            buf,
            [off_gain, off_g, off_u, off_h, off_rb],
            router,
            sgate,
            shared,
            (x, hidden, ys, n, expanded),
        );
        let read = run.and_then(|()| {
            let mut host = vec![0u8; n * 128];
            self.download_staged(buf + off_rb as u64, &mut host)?;
            for (t, rb) in rbs.iter_mut().enumerate() {
                for (i, w) in rb.iter_mut().enumerate() {
                    let at = t * 128 + 4 * i;
                    *w = u32::from_le_bytes([host[at], host[at + 1], host[at + 2], host[at + 3]]);
                }
            }
            Ok(())
        });
        let synced = self.stream_sync();
        self.free_ptr(buf);
        read.and(synced)
    }

    fn moe_route_batch_in(
        &self,
        buf: u64,
        offs: [usize; 5],
        router: DevMat,
        sgate: u64,
        (sg, su, sd): (DevMat, DevMat, DevMat),
        (x, hidden, ys, n, expanded): (u64, usize, u64, usize, u64),
    ) -> Result<(), GpuError> {
        let inter = sg.rows;
        let logits = buf;
        let [gain, g, u, h, rb] = offs.map(|o| buf + o as u64);
        if expanded != 0 {
            for (i, mat) in [sg, su, sd].into_iter().enumerate() {
                self.expand_dense(mat, expanded + (i * hidden * inter * 2) as u64)?;
            }
        }
        let mut t0 = 0usize;
        while t0 < n {
            let m = (n - t0).min(ROUTE_BATCH_TILE);
            let xt = x + (t0 * hidden * 4) as u64;
            let yt = ys + (t0 * hidden * 4) as u64;
            {
                let mut pw = router.ptr;
                let mut px = xt;
                let mut py = logits;
                let mut pcols = hidden as u32;
                let mut pesz = if matches!(router.kind, DevKind::F16) {
                    2u32
                } else {
                    4
                };
                let mut pxs = hidden as u32;
                let mut pys = 256u32;
                let mut args = [
                    std::ptr::addr_of_mut!(pw).cast::<c_void>(),
                    std::ptr::addr_of_mut!(px).cast::<c_void>(),
                    std::ptr::addr_of_mut!(py).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pcols).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pesz).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pxs).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pys).cast::<c_void>(),
                ];
                self.enqueue_2d(self.kernels[K_GEMV_ROWS], 256, m as u32, BLOCK, &mut args)?;
            }
            {
                let mut plog = logits;
                let mut psg = sgate;
                let mut px = xt;
                let mut prb = rb + (t0 * 128) as u64;
                let mut pgain = gain;
                let mut phid = hidden as u32;
                let mut pxs = hidden as u32;
                let mut args = [
                    std::ptr::addr_of_mut!(plog).cast::<c_void>(),
                    std::ptr::addr_of_mut!(psg).cast::<c_void>(),
                    std::ptr::addr_of_mut!(px).cast::<c_void>(),
                    std::ptr::addr_of_mut!(prb).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pgain).cast::<c_void>(),
                    std::ptr::addr_of_mut!(phid).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pxs).cast::<c_void>(),
                ];
                self.enqueue(self.kernels[K_MOE_ROUTE_B], m as u32, WARP, &mut args)?;
            }
            if expanded != 0 {
                self.dense_shared(xt, yt, expanded, m)?;
            } else {
                self.launch_q2_multi(sg, xt, g, m)?;
                self.launch_q2_multi(su, xt, u, m)?;
                self.launch_swiglu(g, u, h, m * inter)?;
                self.launch_q2_multi(sd, h, yt, m)?;
            }
            {
                let mut py = yt;
                let mut pg = gain;
                let mut phidden = hidden as u32;
                let mut args = [
                    std::ptr::addr_of_mut!(py).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pg).cast::<c_void>(),
                    std::ptr::addr_of_mut!(phidden).cast::<c_void>(),
                ];
                self.enqueue_2d(
                    self.kernels[K_MOE_GAIN_B],
                    (hidden as u32).div_ceil(VEC),
                    m as u32,
                    VEC,
                    &mut args,
                )?;
            }
            t0 += m;
        }
        Ok(())
    }

    /// M3: số byte một ô kết quả router hoãn (`route_defer`): 128 byte router + HC.
    pub(crate) fn route_slot_bytes(&self) -> usize {
        let (off_mixed, rank, _, hidden) = self.hc_shape;
        128 + (off_mixed + hidden - rank) * 4
    }

    /// M3: đặt (khác 0) hoặc bỏ (0) ô device cho kết quả router của lần `moe_gpu` kế.
    pub(crate) fn set_route_defer(&self, ptr: u64) {
        self.route_defer.set(ptr);
    }

    /// M3: đợi stream, đọc `n` ô router hoãn liền nhau từ `base` rồi tách rb, inject, mixed.
    pub(crate) fn route_slots_read(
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
            return Err(GpuError::msg("ô router lệch kích thước"));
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

    /// Prefill theo lô (M2): cấp buffer cho `rows` hàng và chép `x` (`[rows, hidden]`) lên card.
    /// Bố cục: x, gate, up, h, y. `x` phải sống tới `multi_finish`.
    pub(crate) fn multi_begin(
        &mut self,
        x: &[f32],
        hidden: usize,
        inter: usize,
    ) -> Result<u64, GpuError> {
        if hidden == 0 || !x.len().is_multiple_of(hidden) || x.is_empty() {
            return Err(GpuError::msg("expert nhiều vector lệch kích thước"));
        }
        let rows = x.len() / hidden;
        self.bind()?;
        let base = self.alloc(rows * (2 * hidden + 3 * inter) * 4)?;
        // Qua buffer ghim: bản pageable ~17 MB mỗi lớp trên WDDM chỉ ~1 GB/s.
        if let Err(err) = self.upload_staged(base, f32_bytes(x)) {
            self.free_ptr(base);
            return Err(err);
        }
        Ok(base)
    }

    /// Xếp một expert (`[gate, up, down]` trên card) cho các hàng `at .. at + k`: GEMM nhiều
    /// vector gate/up, SwiGLU, GEMM down. Không đợi.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multi_expert(
        &mut self,
        base: u64,
        rows: usize,
        mats: [DevMat; 3],
        at: usize,
        k: usize,
        hidden: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        let ok = mats[0].rows == inter
            && mats[0].cols == hidden
            && mats[1].rows == inter
            && mats[1].cols == hidden
            && mats[2].rows == hidden
            && mats[2].cols == inter
            && at + k <= rows
            && k > 0;
        if !ok {
            return Err(GpuError::msg("expert nhiều vector lệch kích thước"));
        }
        self.bind()?;
        // Expert vừa chép trên luồng copy: kernel đợi bản copy xong.
        self.wait_copies()?;
        let bx = base;
        let bg = bx + (rows * hidden * 4) as u64;
        let bu = bg + (rows * inter * 4) as u64;
        let bh = bu + (rows * inter * 4) as u64;
        let by = bh + (rows * inter * 4) as u64;
        let off_i = (at * inter * 4) as u64;
        let off_h = (at * hidden * 4) as u64;
        self.launch_q2_multi(mats[0], bx + off_h, bg + off_i, k)?;
        self.launch_q2_multi(mats[1], bx + off_h, bu + off_i, k)?;
        self.launch_swiglu(bg + off_i, bu + off_i, bh + off_i, k * inter)?;
        self.launch_q2_multi(mats[2], bh + off_i, by + off_h, k)
    }

    /// Đợi stream, đọc `y` (`[rows, hidden]`) về `out` rồi trả buffer.
    pub(crate) fn multi_finish(
        &mut self,
        base: u64,
        hidden: usize,
        inter: usize,
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let rows = out.len() / hidden.max(1);
        let by = base + (rows * (hidden + 3 * inter) * 4) as u64;
        let result = self.download_staged(by, f32_bytes_mut(out));
        // cuMemFree đồng bộ cả card; stream đã đợi ở trên.
        self.free_ptr(base);
        result
    }

    pub(super) fn launch_swiglu(
        &self,
        gate: u64,
        up: u64,
        h: u64,
        n: usize,
    ) -> Result<(), GpuError> {
        let Some(count) = u32::try_from(n).ok() else {
            return Err(GpuError::msg("SwiGLU quá dài"));
        };
        let mut pg = gate;
        let mut pu = up;
        let mut ph = h;
        let mut pn = count;
        let mut args = [
            std::ptr::addr_of_mut!(pg).cast::<c_void>(),
            std::ptr::addr_of_mut!(pu).cast::<c_void>(),
            std::ptr::addr_of_mut!(ph).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SWIGLU], count.div_ceil(VEC), VEC, &mut args)
    }

    pub(super) fn launch_mix_experts(
        &self,
        down: u64,
        weights: u64,
        y: u64,
        hidden: usize,
        n: usize,
    ) -> Result<(), GpuError> {
        let Some(hid) = u32::try_from(hidden).ok() else {
            return Err(GpuError::msg("hidden quá dài"));
        };
        let Some(count) = u32::try_from(n).ok() else {
            return Err(GpuError::msg("quá nhiều expert"));
        };
        let mut pdown = down;
        let mut pa = weights;
        let mut py = y;
        let mut phidden = hid;
        let mut pn = count;
        let mut args = [
            std::ptr::addr_of_mut!(pdown).cast::<c_void>(),
            std::ptr::addr_of_mut!(pa).cast::<c_void>(),
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(phidden).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_MOE], hid.div_ceil(VEC), VEC, &mut args)
    }
}

/// Bước B: một expert nóng của lô cho `mma_layer`: (gate, up, down) trên card, hàng token
/// (duy nhất trong expert) và trọng số router của từng hàng.
pub(crate) struct MmaJob<'a> {
    pub mats: [DevMat; 3],
    pub toks: &'a [u32],
    pub wts: &'a [f32],
}

impl Device {
    /// Bước B: đặt `bytes` byte về 0 trên stream tính.
    pub(crate) fn zero_dev(&mut self, ptr: u64, bytes: usize) -> Result<(), GpuError> {
        self.memset_zero(ptr, bytes)
    }

    pub(super) fn launch_dequant(
        &self,
        src: u64,
        dst: u64,
        blocks: u32,
        kind: u32,
    ) -> Result<(), GpuError> {
        let mut psrc = src;
        let mut pdst = dst;
        let mut pkind = kind;
        let mut args = [
            std::ptr::addr_of_mut!(psrc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pdst).cast::<c_void>(),
            std::ptr::addr_of_mut!(pkind).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_DEQUANT], blocks, DEQUANT_BLOCK, &mut args)
    }

    /// Bước B: expert nóng của một lớp trên FP16 Tensor Core. Mỗi expert: giải Q4_K/Q6_K ra
    /// scratch f16 (`dequant`), gom hàng `x` (f32 `[n, hidden]`) của token sang f16 (`mma_gath`),
    /// `mma_gu` (gate/up + SiLU, `mma.sync.m16n8k16`, cộng FP32) rồi `mma_dn` cộng
    /// `w * y` vào hàng token của `out` (`[n, hidden]`). Token trong một expert không trùng và các
    /// expert chạy nối tiếp trên một stream nên không cần atomic: kết quả tất định. Không đợi.
    pub(crate) fn mma_layer(
        &mut self,
        jobs: &[MmaJob<'_>],
        x: u64,
        out: u64,
        hidden: usize,
        inter: usize,
    ) -> Result<(), GpuError> {
        if jobs.is_empty() {
            return Ok(());
        }
        let bad = |msg: &str| GpuError::msg(format!("MoE MMA: {msg}"));
        if !hidden.is_multiple_of(256) || !inter.is_multiple_of(128) || x == 0 || out == 0 {
            return Err(bad("lệch kích thước"));
        }
        for job in jobs {
            let [g, u, d] = job.mats;
            let ok = g.rows == inter
                && g.cols == hidden
                && u.rows == inter
                && u.cols == hidden
                && d.rows == hidden
                && d.cols == inter
                && !job.toks.is_empty()
                && job.toks.len() == job.wts.len();
            if !ok {
                return Err(bad("expert lệch kích thước"));
            }
        }
        let max_m = jobs.iter().map(|job| job.toks.len()).max().unwrap_or(0);
        let m_pad = max_m.next_multiple_of(16);
        let total: usize = jobs.iter().map(|job| job.toks.len()).sum();
        let wbytes = hidden * inter * 2;
        let off_xh = 3 * wbytes;
        let off_h = off_xh + m_pad * hidden * 2;
        let off_meta = off_h + m_pad * inter * 2;
        let need = off_meta + total * 8;
        self.bind()?;
        if need > self.mma_cap {
            let old = self.mma;
            self.mma = 0;
            self.mma_cap = 0;
            self.free_ptr(old);
            self.mma = self.alloc(need)?;
            self.mma_cap = need;
        }
        let base = self.mma;
        let mut host = std::mem::take(&mut self.mma_host);
        host.clear();
        for job in jobs {
            host.extend(job.toks.iter().map(|&t| f32::from_bits(t)));
        }
        for job in jobs {
            host.extend_from_slice(job.wts);
        }
        self.htod_bytes(base + off_meta as u64, f32_bytes(&host))?;
        // Giữ bản host tới lần gọi kế (caller đợi card giữa hai lớp).
        self.mma_host = host;
        self.wait_copies()?;
        let hid32 = u32::try_from(hidden).map_err(|_| bad("hidden quá lớn"))?;
        let int32 = u32::try_from(inter).map_err(|_| bad("inter quá lớn"))?;
        let xh = base + off_xh as u64;
        let hbuf = base + off_h as u64;
        let mut at = 0usize;
        for job in jobs {
            let m = job.toks.len();
            let mp = m.next_multiple_of(16);
            let mut w = [0u64; 3];
            for (i, mat) in job.mats.iter().enumerate() {
                w[i] = match mat.kind {
                    DevKind::F16 => mat.ptr,
                    DevKind::Q4 | DevKind::Q6 => {
                        let dst = base + (i * wbytes) as u64;
                        let blocks = u32::try_from(mat.rows * mat.cols / 256)
                            .map_err(|_| bad("quá nhiều khối"))?;
                        let kind = u32::from(matches!(mat.kind, DevKind::Q6));
                        self.launch_dequant(mat.ptr, dst, blocks, kind)?;
                        dst
                    }
                    DevKind::F32 => return Err(bad("kiểu trọng số")),
                };
            }
            let mut pidx = base + (off_meta + at * 4) as u64;
            let mut pwt = base + (off_meta + (total + at) * 4) as u64;
            at += m;
            let mut pm = u32::try_from(m).map_err(|_| bad("quá nhiều token"))?;
            let mp32 = u32::try_from(mp).map_err(|_| bad("quá nhiều token"))?;
            let mut px = x;
            let mut pxh = xh;
            let mut phid = hid32;
            {
                let mut args = [
                    std::ptr::addr_of_mut!(px).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pidx).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pxh).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pm).cast::<c_void>(),
                    std::ptr::addr_of_mut!(phid).cast::<c_void>(),
                ];
                self.enqueue(self.kernels[K_MMA_GATH], mp32, 256, &mut args)?;
            }
            let mut pg = w[0];
            let mut pu = w[1];
            let mut ph = hbuf;
            let mut pint = int32;
            {
                let mut args = [
                    std::ptr::addr_of_mut!(pxh).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pg).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pu).cast::<c_void>(),
                    std::ptr::addr_of_mut!(ph).cast::<c_void>(),
                    std::ptr::addr_of_mut!(phid).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pint).cast::<c_void>(),
                ];
                self.enqueue_2d(
                    self.kernels[K_MMA_GU],
                    int32 / 128,
                    mp32 / 16,
                    128,
                    &mut args,
                )?;
            }
            let mut pd = w[2];
            let mut pout = out;
            {
                let mut args = [
                    std::ptr::addr_of_mut!(ph).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pd).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pidx).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pwt).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pout).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pint).cast::<c_void>(),
                    std::ptr::addr_of_mut!(phid).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pm).cast::<c_void>(),
                ];
                self.enqueue_2d(
                    self.kernels[K_MMA_DN],
                    hid32 / 256,
                    mp32 / 16,
                    128,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }
}
