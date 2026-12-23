//! MoE prefill theo lô: router theo lô và MMA FP16 cho expert nóng.

use super::*;

/// Vùng `self.mma` của `mma_layer`: `(off_xh, off_h, off_meta, need)` cho `max_m` token lớn nhất
/// một expert và `total` token cả lần gọi.
pub(super) fn mma_layout(
    max_m: usize,
    total: usize,
    hidden: usize,
    inter: usize,
) -> (usize, usize, usize, usize) {
    let m_pad = max_m.next_multiple_of(16);
    let off_xh = 3 * hidden * inter * 2;
    let off_h = off_xh + m_pad * hidden * 2;
    let off_meta = off_h + m_pad * inter * 2;
    (off_xh, off_h, off_meta, off_meta + total * 8)
}

/// Bước B: một expert nóng của lô cho `mma_layer`: (gate, up, down) trên card, hàng token
/// (duy nhất trong expert) và trọng số router của từng hàng.
pub(crate) struct MmaJob<'a> {
    pub mats: [DevMat; 3],
    pub toks: &'a [u32],
    pub wts: &'a [f32],
}

/// MoE theo lô của prefill (router, shared, MMA).
pub(crate) trait MoeBatchOps {
    /// Bước A2: router + shared expert của cả lô prefill trên card, theo khối
    /// `ROUTE_BATCH_TILE` token. `x` là `[n, hidden]` (mixed của HC, căn 16 byte). Mỗi khối:
    /// GEMV router từng token (`gemv_rows`, cùng phép cộng với `gemv`), `moe_route_b` (cùng
    /// softmax/top-8/gain với `moe_route`, mọi expert routed báo trượt), GEMM gate/up của
    /// shared (`q4gemm8`/`q6gemm8`), SwiGLU, GEMM down thẳng vào `ys` (`[n, hidden]`), rồi
    /// `moe_gain_b` nhân gain tại chỗ. Với SHARED_DMA, shared có thể còn chạy khi
    /// trả rbs. ys và batch_tmp chỉ được dùng tiếp theo thứ tự stream tính.
    #[allow(clippy::too_many_arguments)]
    fn moe_route_batch(
        &mut self,
        router: DevMat,
        sgate: u64,
        shared: (DevMat, DevMat, DevMat),
        x: u64,
        hidden: usize,
        ys: u64,
        rbs: &mut [[u32; 25]],
        inject: (u64, &mut [f32]),
    ) -> Result<(), GpuError>;

    /// Đọc khối router của `rbs.len()` token (128 byte mỗi token ở `rb`) và `inject` về host sau
    /// khi đã xếp `next`: card chạy tiếp `next` trong lúc host nhận và xử lý kết quả.
    fn route_read(
        &mut self,
        rb: u64,
        rbs: &mut [[u32; 25]],
        inject: (u64, &mut [f32]),
        next: impl FnOnce(&mut Self) -> Result<(), GpuError>,
    ) -> Result<(), GpuError>;

    fn moe_route_batch_in(
        &self,
        buf: u64,
        offs: [usize; 5],
        router: DevMat,
        sgate: u64,
        sg_su_sd: (DevMat, DevMat, DevMat),
        x_hidden_ys_n_expanded_early: (u64, usize, u64, usize, u64, bool),
    ) -> Result<(), GpuError>;

    /// Nhân gain đúng tile sau khi shared ghi xong đầu ra.
    fn shared_gain(&self, yt: u64, gain: u64, hidden: usize, m: usize) -> Result<(), GpuError>;

    /// Bước B: đặt `bytes` byte về 0 trên stream tính.
    fn zero_dev(&mut self, ptr: u64, bytes: usize) -> Result<(), GpuError>;

    /// Tăng `self.mma` lên `need` byte (không giữ dữ liệu cũ).
    fn mma_grow(&mut self, need: usize) -> Result<(), GpuError>;

    /// R11: cấp `self.mma` đúng như `mma_layer` với một expert `m` token sẽ cấp. Đường nhóm không
    /// dùng vùng này, nhưng gọi ở cùng chỗ để chuỗi cấp VRAM (và số expert vừa card) giữ như R8g.
    fn mma_reserve(&mut self, m: usize, hidden: usize, inter: usize) -> Result<(), GpuError>;

    fn launch_dequant(&self, src: u64, dst: u64, blocks: u32, kind: u32) -> Result<(), GpuError>;

    /// Bước B: expert nóng của một lớp trên FP16 Tensor Core. Mỗi expert: giải Q4_K/Q6_K ra
    /// scratch f16 (`dequant`), gom hàng `x` (f32 `[n, hidden]`) của token sang f16 (`mma_gath`),
    /// `mma_gu` (gate/up + SiLU, `mma.sync.m16n8k16`, cộng FP32) rồi `mma_dn` cộng
    /// `w * y` vào hàng token của `out` (`[n, hidden]`). Token trong một expert không trùng và các
    /// expert chạy nối tiếp trên một stream nên không cần atomic: kết quả tất định. Không đợi.
    fn mma_layer(
        &mut self,
        jobs: &[MmaJob<'_>],
        x: u64,
        out: u64,
        hidden: usize,
        inter: usize,
    ) -> Result<(), GpuError>;
}

impl MoeBatchOps for Device {
    #[allow(clippy::too_many_arguments)]
    fn moe_route_batch(
        &mut self,
        router: DevMat,
        sgate: u64,
        shared: (DevMat, DevMat, DevMat),
        x: u64,
        hidden: usize,
        ys: u64,
        rbs: &mut [[u32; 25]],
        inject: (u64, &mut [f32]),
    ) -> Result<(), GpuError> {
        let n = rbs.len();
        let (sg, su, sd) = shared;
        let inter = sg.rows;
        let quant = |m: &DevMat| {
            matches!(
                m.kind,
                DevKind::Q4 | DevKind::Q6 | DevKind::F16 | DevKind::Q8
            )
        };
        if n == 0
            || router.rows != 256
            || router.cols != hidden
            || !matches!(router.kind, DevKind::F16 | DevKind::F32 | DevKind::Q8)
            // Shared F16/Q8 chạy GEMV nhiều hàng theo kiểu của gate; không trộn với Q4_K/Q6_K.
            || (matches!(sg.kind, DevKind::F16 | DevKind::Q8)
                && (su.kind as u32 != sg.kind as u32 || sd.kind as u32 != sg.kind as u32))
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
        // R8: chỉ OOM của lần cấp `buf` (trước mọi launch) được caller thử lại.
        self.bind().map_err(no_retry)?;
        let tile = n.min(ROUTE_BATCH_TILE);
        let pad = |b: usize| b.next_multiple_of(256);
        let off_gain = pad(tile * 256 * 4);
        let off_g = off_gain + pad(tile * 4);
        let off_u = off_g + pad(tile * inter * 4);
        let off_h = off_u + pad(tile * inter * 4);
        let off_rb = off_h + pad(tile * inter * 4);
        let total = off_rb + n * 128;
        let mma =
            (hidden, inter) == (2048, 512) && n >= 16 && super::super::super::dense_stage() > 0;
        let extra = if mma {
            3 * hidden * inter * 2 + tile.next_multiple_of(16) * (hidden + inter) * 2
        } else {
            0
        };
        // Shared MMA không đọc g, u, h. Mượn cả khoảng tới off_rb để
        // giữ gain riêng từng tile. Cùng stream tính dùng lại vùng tạm HC.
        let reuse =
            n >= 1024 && mma && self.batch_tmp_cap >= total + extra && n <= (off_rb - off_gain) / 4;
        let (buf, expanded) = if reuse {
            (self.batch_tmp, self.batch_tmp + total as u64)
        } else {
            match self.alloc(total + extra) {
                Ok(p) => (p, if mma { p + total as u64 } else { 0 }),
                Err(e) if mma && e.code == CUDA_OOM => {
                    super::super::SHARED_MMA_FALLBACK
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    (self.alloc(total)?, 0)
                }
                Err(e) => return Err(e),
            }
        };
        let run = self.moe_route_batch_in(
            buf,
            [off_gain, off_g, off_u, off_h, off_rb],
            router,
            sgate,
            shared,
            (x, hidden, ys, n, expanded, reuse),
        );
        let read = run.and_then(|()| {
            self.route_read(buf + off_rb as u64, rbs, inject, |dev| {
                if !reuse {
                    return Ok(());
                }
                // Cùng stream đọc gain của từng tile, giữ nguyên phép cộng.
                for t0 in (0..n).step_by(tile) {
                    let m = (n - t0).min(tile);
                    let off = (t0 * hidden * 4) as u64;
                    dev.dense_shared(x + off, ys + off, expanded, m)?;
                    dev.shared_gain(ys + off, buf + (off_gain + t0 * 4) as u64, hidden, m)?;
                }
                Ok(())
            })
        });
        if reuse && read.is_ok() {
            return Ok(());
        }
        let synced = self.stream_sync();
        if !reuse {
            self.free_ptr(buf);
        }
        read.and(synced).map_err(no_retry)
    }

    fn route_read(
        &mut self,
        rb: u64,
        rbs: &mut [[u32; 25]],
        (inj, inject): (u64, &mut [f32]),
        next: impl FnOnce(&mut Self) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let head = rbs.len() * 128;
        self.ensure_readback(head + inject.len() * 4)?;
        let stream = self.stream as *mut c_void;
        for (at, src, bytes) in [(0, rb, head), (head, inj, inject.len() * 4)] {
            // `rb_host` ghim đủ hai đoạn nối nhau; nguồn là vùng của lô trên card.
            self.read_back(self.rb_host + at, src, bytes)?;
        }
        // SAFETY: event do ensure_readback tạo trong context này.
        self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
        let staged = self.up_used.get();
        let queued = next(self);
        // Đợi cả khi `next` lỗi: DMA còn ghi vào buffer ghim.
        // SAFETY: event vừa ghi ở trên.
        self.check(unsafe { (self.api.event_sync)(self.rb_event as *mut c_void) })?;
        queued?;
        if self.up_used.get() == staged {
            // Mọi lệnh chép từ vùng đệm của `htod_bytes` nằm trước event vừa đợi.
            self.up_used.set(0);
        }
        // SAFETY: DMA đã xong, buffer ghim căn trang và đủ `head + inject` byte; mọi mẫu bit đều
        // hợp lệ với u32 và f32.
        let (words, gains) = unsafe {
            (
                std::slice::from_raw_parts(self.rb_host as *const [u32; 32], rbs.len()),
                std::slice::from_raw_parts((self.rb_host + head) as *const f32, inject.len()),
            )
        };
        for (rb, row) in rbs.iter_mut().zip(words) {
            rb.copy_from_slice(&row[..25]);
        }
        inject.copy_from_slice(gains);
        Ok(())
    }

    fn moe_route_batch_in(
        &self,
        buf: u64,
        offs: [usize; 5],
        router: DevMat,
        sgate: u64,
        (sg, su, sd): (DevMat, DevMat, DevMat),
        (x, hidden, ys, n, expanded, early): (u64, usize, u64, usize, u64, bool),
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
                self.launch_rows(router, xt, logits, hidden, m)?;
            }
            {
                let mut plog = logits;
                let mut psg = sgate;
                let mut px = xt;
                let mut prb = rb + (t0 * 128) as u64;
                let mut pgain = if early { gain + (t0 * 4) as u64 } else { gain };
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
            if early {
                t0 += m;
                continue;
            }
            if expanded != 0 {
                self.dense_shared(xt, yt, expanded, m)?;
            } else if matches!(sg.kind, DevKind::F16 | DevKind::Q8) {
                // Shared Q8_0 (`qwen35moe`): GEMV nhiều hàng như FP16, trùng bit.
                self.launch_rows(sg, xt, g, hidden, m)?;
                self.launch_rows(su, xt, u, hidden, m)?;
                self.launch_swiglu(g, u, h, m * inter)?;
                self.launch_rows(sd, h, yt, inter, m)?;
            } else {
                self.launch_q2_multi(sg, xt, g, m)?;
                self.launch_q2_multi(su, xt, u, m)?;
                self.launch_swiglu(g, u, h, m * inter)?;
                self.launch_q2_multi(sd, h, yt, m)?;
            }
            self.shared_gain(yt, gain, hidden, m)?;
            t0 += m;
        }
        Ok(())
    }

    fn shared_gain(&self, yt: u64, gain: u64, hidden: usize, m: usize) -> Result<(), GpuError> {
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
        )
    }

    fn zero_dev(&mut self, ptr: u64, bytes: usize) -> Result<(), GpuError> {
        self.memset_zero(ptr, bytes)
    }

    fn mma_grow(&mut self, need: usize) -> Result<(), GpuError> {
        if need > self.mma_cap {
            let old = self.mma;
            self.mma = 0;
            self.mma_cap = 0;
            self.free_ptr(old);
            self.mma = self.alloc(need)?;
            self.mma_cap = need;
        }
        Ok(())
    }

    fn mma_reserve(&mut self, m: usize, hidden: usize, inter: usize) -> Result<(), GpuError> {
        let (_, _, _, need) = mma_layout(m, m, hidden, inter);
        self.bind()?;
        self.mma_grow(need)
    }

    fn launch_dequant(&self, src: u64, dst: u64, blocks: u32, kind: u32) -> Result<(), GpuError> {
        self.launch_dequant_fast(src, dst, blocks, kind)
    }

    fn mma_layer(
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
        let total: usize = jobs.iter().map(|job| job.toks.len()).sum();
        let wbytes = hidden * inter * 2;
        let (off_xh, off_h, off_meta, need) = mma_layout(max_m, total, hidden, inter);
        self.bind()?;
        self.mma_grow(need)?;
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
                    DevKind::Q8 => {
                        let dst = base + (i * wbytes) as u64;
                        self.launch_q8deq(mat.ptr, dst, mat.rows * mat.cols)?;
                        dst
                    }
                    DevKind::F32 => return Err(bad("kiểu trọng số")),
                };
            }
            let mut pidx = base + (off_meta + at * 4) as u64;
            let pwt = base + (off_meta + (total + at) * 4) as u64;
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
            let pg = w[0];
            let pu = w[1];
            let ph = hbuf;
            let pint = int32;
            let use_t64 = mp32 >= 192 && mp32.div_ceil(64).is_multiple_of(3);
            self.launch_mma_gu_fast(pxh, pg, pu, ph, mp32, phid, pint, use_t64)?;
            let pd = w[2];
            let pout = out;
            self.launch_mma_dn_fast(ph, pd, pidx, pwt, pout, pint, phid, pm, pm > 64)?;
        }
        Ok(())
    }
}
