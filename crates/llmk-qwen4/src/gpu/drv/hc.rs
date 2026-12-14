//! HC (hyper-connection): residual trên card, RMS, combine, mix_sig.

use super::*;

/// Bước 8: số token mỗi khối của `hc_batch` (buffer tạm ~17 MB với HC 4 × 2048).
const HC_BATCH_TILE: usize = 256;

pub(crate) struct HcLaunch<'a> {
    pub residual: &'a [f32],
    pub norm: &'a [f32],
    /// Bản ghim của `norm` trên card; 0 thì chép `norm` lên mỗi lần gọi.
    pub norm_dev: u64,
    pub down: DevMat,
    pub up: DevMat,
    pub hc: usize,
    pub hidden: usize,
    pub rank: usize,
    pub with_inject: bool,
    pub eps: f32,
    pub mixed: &'a mut [f32],
    pub inject: &'a mut [f32],
}

impl Device {
    pub(crate) fn hc(&mut self, job: &mut HcLaunch<'_>) -> Result<(), GpuError> {
        let width = job.hc.saturating_mul(job.hidden);
        let down_rows = if job.with_inject {
            job.rank + job.hc
        } else {
            job.rank
        };
        if job.residual.len() != width
            || (job.norm_dev == 0 && job.norm.len() != width)
            || job.mixed.len() != job.hidden
            || job.inject.len() != if job.with_inject { job.hc } else { 0 }
            || job.down.cols != width
            || job.down.rows != down_rows
            || job.up.cols != job.rank
            || job.up.rows != width
            || job.hidden == 0
            || job.hc == 0
        {
            return Err(GpuError::msg("HC lệch kích thước"));
        }
        // `mixed` nằm ngay sau `y`: `inject = y[rank..]` và `mixed` liền nhau,
        // nên một lần DtoH đọc cả hai.
        let off_xn = 0usize;
        let off_y = width;
        let off_mixed = off_y + down_rows;
        let off_gate = off_mixed + job.hidden;
        let off_res = off_gate + width;
        let off_norm = off_res + width;
        let need = off_norm + width;
        self.bind()?;
        self.grow_scratch(need.saturating_mul(4))?;
        self.htod_bytes(self.at(off_res), f32_bytes(job.residual))?;
        let norm_ptr = if job.norm_dev != 0 {
            job.norm_dev
        } else {
            self.htod_bytes(self.at(off_norm), f32_bytes(job.norm))?;
            self.at(off_norm)
        };
        self.launch_rms(
            self.at(off_res),
            norm_ptr,
            self.at(off_xn),
            job.hidden,
            job.hc,
            job.eps,
        )?;
        self.launch_kind(job.down, self.at(off_xn), self.at(off_y))?;
        let scale = 1.0 / job.hc as f32;
        self.launch_scale_silu(self.at(off_y), down_rows, job.rank, scale)?;
        self.launch_kind(job.up, self.at(off_y), self.at(off_gate))?;
        self.launch_mix_sig(
            self.at(off_xn),
            self.at(off_gate),
            self.at(off_mixed),
            job.hidden,
            job.hc,
            scale,
        )?;
        self.stream_sync()?;
        if job.with_inject {
            let mut both = vec![0f32; job.hc + job.hidden];
            self.dtoh_bytes(f32_bytes_mut(&mut both), self.at(off_y + job.rank))?;
            job.inject.copy_from_slice(&both[..job.hc]);
            job.mixed.copy_from_slice(&both[job.hc..]);
        } else {
            self.dtoh_bytes(f32_bytes_mut(job.mixed), self.at(off_mixed))?;
        }
        Ok(())
    }

    /// `HC_MIX` đọc residual đang nằm trên card, ghi `mixed`/`inject` vào `hcb`. Không đợi.
    /// Trả con trỏ device của `mixed` (căn 16 byte, dùng thẳng làm `x` cho GEMV v2).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_res(
        &mut self,
        norm_dev: u64,
        down: DevMat,
        up: DevMat,
        hc: usize,
        hidden: usize,
        rank: usize,
        with_inject: bool,
        eps: f32,
    ) -> Result<u64, GpuError> {
        let width = hc.saturating_mul(hidden);
        let down_rows = if with_inject { rank + hc } else { rank };
        if hidden == 0
            || hc == 0
            || norm_dev == 0
            || width.saturating_mul(4) > self.res_cap
            || down.cols != width
            || down.rows != down_rows
            || up.cols != rank
            || up.rows != width
        {
            return Err(GpuError::msg("HC trên card lệch kích thước"));
        }
        let off_mixed = down_rows.next_multiple_of(4);
        // L8: combine đang treo gộp vào rms nếu khớp hình dạng, src không chồng `xn` và
        // scratch không phải cấp lại; không thì `bind` launch nó như cũ.
        let scratch_need = width.saturating_mul(2).saturating_mul(4);
        let xn_end = self.scratch + (width.saturating_mul(4) as u64);
        let fused = match self.comb_pending.get() {
            Some((src, _, _, h, total))
                if h as usize == hidden
                    && total as usize == width
                    && scratch_need <= self.scratch_cap
                    && (src.saturating_add((hidden * 4) as u64) <= self.scratch
                        || src >= xn_end) =>
            {
                self.comb_pending.take()
            }
            _ => None,
        };
        self.bind()?;
        let need = (off_mixed + hidden).saturating_mul(4);
        if need > self.hcb_cap {
            let old = self.hcb;
            self.hcb = 0;
            self.hcb_cap = 0;
            self.free_ptr(old);
            self.hcb = self.alloc(need)?;
            self.hcb_cap = need;
        }
        // xn và gate dùng scratch: chỉ sống trong chuỗi kernel này trên cùng stream.
        self.grow_scratch(width.saturating_mul(2).saturating_mul(4))?;
        let xn = self.at(0);
        let gate = self.at(width);
        let y = self.hcb;
        let mixed = self.hcb + (off_mixed.saturating_mul(4) as u64);
        let launch = |dev: &Device| -> Result<(), GpuError> {
            match fused {
                Some((src, extra, gain, _, _)) => {
                    dev.launch_comb_rms(src, extra, gain, norm_dev, xn, hidden, hc, eps)?
                }
                None => dev.launch_rms(dev.res, norm_dev, xn, hidden, hc, eps)?,
            }
            let scale = 1.0 / hc as f32;
            // L8: GEMV down Q4_K/Q6_K mang luôn epilogue scale+silu (bớt 1 launch mỗi HC).
            if matches!(down.kind, DevKind::Q4 | DevKind::Q6)
                && xn.is_multiple_of(16)
                && down.cols.is_multiple_of(256)
            {
                dev.launch_q2_ss(down, xn, y, split_for(down.cols), rank, scale)?;
            } else {
                dev.launch_kind(down, xn, y)?;
                dev.launch_scale_silu(y, down_rows, rank, scale)?;
            }
            dev.launch_kind(up, y, gate)?;
            dev.launch_mix_sig(xn, gate, mixed, hidden, hc, scale)?;
            Ok(())
        };
        if g3_mode() & 2 != 0 && self.res_owned() {
            let (src, extra, gain, _, _) = fused.unwrap_or_default();
            let key = [
                self.res,
                xn,
                y,
                norm_dev,
                down.ptr,
                up.ptr,
                src,
                extra,
                gain,
                hc as u64,
                hidden as u64,
                rank as u64,
                down.kind as u64,
                up.kind as u64,
                u64::from(eps.to_bits()) | ((with_inject as u64) << 32),
            ];
            self.hc_graph(key, launch)?;
        } else {
            launch(self)?;
        }
        self.hc_shape = (off_mixed, rank, if with_inject { hc } else { 0 }, hidden);
        Ok(mixed)
    }

    /// Đợi stream, đọc `inject` (và `mixed` nếu cần) của lần `hc_res` gần nhất. Một DtoH.
    pub(crate) fn mix_read(
        &mut self,
        inject: &mut [f32],
        mixed: Option<&mut [f32]>,
    ) -> Result<(), GpuError> {
        let (off_mixed, rank, hc, hidden) = self.hc_shape;
        if self.hcb == 0 || inject.len() != hc || mixed.as_ref().is_some_and(|m| m.len() != hidden)
        {
            return Err(GpuError::msg("đọc HC lệch kích thước"));
        }
        self.bind()?;
        self.stream_sync()?;
        match mixed {
            Some(mixed) => {
                let mut all = vec![0f32; off_mixed + hidden - rank];
                self.dtoh_bytes(
                    f32_bytes_mut(&mut all),
                    self.hcb + (rank.saturating_mul(4) as u64),
                )?;
                inject.copy_from_slice(&all[..hc]);
                mixed.copy_from_slice(&all[off_mixed - rank..]);
            }
            None => {
                self.dtoh_bytes(
                    f32_bytes_mut(inject),
                    self.hcb + (rank.saturating_mul(4) as u64),
                )?;
            }
        }
        Ok(())
    }

    /// `R[s] += (src + extra) * gain[s]` trên card, nhân rồi cộng làm tròn riêng như CPU.
    /// `src` là con trỏ device (0 thì lấy `host` chép lên). Không đợi.
    pub(crate) fn hc_combine(
        &mut self,
        src: u64,
        host: Option<&[f32]>,
        extra: Option<&[f32]>,
        gains: &[f32],
        hidden: usize,
    ) -> Result<(), GpuError> {
        let hc = gains.len();
        let total = hc.saturating_mul(hidden);
        if hc == 0
            || total.saturating_mul(4) > self.res_cap
            || host.is_some_and(|h| h.len() != hidden)
            || extra.is_some_and(|e| e.len() != hidden)
            || (src == 0) == host.is_none()
        {
            return Err(GpuError::msg("combine lệch kích thước"));
        }
        self.bind()?;
        // comb = [gain (hc, đệm lên 4)] [host hoặc extra (hidden)]
        let off_v = hc.next_multiple_of(4);
        let need = (off_v + hidden).saturating_mul(4);
        if need > self.comb_cap {
            let old = self.comb;
            self.comb = 0;
            self.comb_cap = 0;
            self.free_ptr(old);
            self.comb = self.alloc(need)?;
            self.comb_cap = need;
        }
        let gain_ptr = self.comb;
        let v_ptr = self.comb + (off_v.saturating_mul(4) as u64);
        self.htod_bytes(gain_ptr, f32_bytes(gains))?;
        let (psrc, pextra) = match (host, extra) {
            (Some(h), _) => {
                self.htod_bytes(v_ptr, f32_bytes(h))?;
                (v_ptr, 0u64)
            }
            (None, Some(e)) => {
                self.htod_bytes(v_ptr, f32_bytes(e))?;
                (src, v_ptr)
            }
            (None, None) => (src, 0u64),
        };
        let Some(ptotal) = u32::try_from(total).ok() else {
            return Err(GpuError::msg("residual quá dài"));
        };
        let phidden = u32::try_from(hidden).unwrap_or(0);
        // L8: treo lại; `hc_res` kế gộp vào `comb_rms`, lệnh khác launch qua `bind`.
        self.comb_pending
            .set(Some((psrc, pextra, gain_ptr, phidden, ptotal)));
        Ok(())
    }

    pub(super) fn launch_rms(
        &self,
        input: u64,
        weight: u64,
        out: u64,
        hidden: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let Some(len) = u32::try_from(hidden).ok() else {
            return Err(GpuError::msg("RMS quá dài"));
        };
        let Some(grid) = u32::try_from(rows).ok() else {
            return Err(GpuError::msg("quá nhiều luồng HC"));
        };
        let mut pin = input;
        let mut pw = weight;
        let mut pout = out;
        let mut plen = len;
        let mut peps = eps;
        let mut args = [
            std::ptr::addr_of_mut!(pin).cast::<c_void>(),
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(pout).cast::<c_void>(),
            std::ptr::addr_of_mut!(plen).cast::<c_void>(),
            std::ptr::addr_of_mut!(peps).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_RMS], grid, VEC, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_comb_rms(
        &self,
        src: u64,
        extra: u64,
        gain: u64,
        weight: u64,
        out: u64,
        hidden: usize,
        rows: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let (Ok(len), Ok(grid)) = (u32::try_from(hidden), u32::try_from(rows)) else {
            return Err(GpuError::msg("RMS quá dài"));
        };
        let mut psrc = src;
        let mut pextra = extra;
        let mut pgain = gain;
        let mut pin = self.res;
        let mut pw = weight;
        let mut pout = out;
        let mut plen = len;
        let mut peps = eps;
        let mut args = [
            std::ptr::addr_of_mut!(psrc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pextra).cast::<c_void>(),
            std::ptr::addr_of_mut!(pgain).cast::<c_void>(),
            std::ptr::addr_of_mut!(pin).cast::<c_void>(),
            std::ptr::addr_of_mut!(pw).cast::<c_void>(),
            std::ptr::addr_of_mut!(pout).cast::<c_void>(),
            std::ptr::addr_of_mut!(plen).cast::<c_void>(),
            std::ptr::addr_of_mut!(peps).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_COMB_RMS], grid, VEC, &mut args)
    }

    pub(super) fn launch_scale_silu(
        &self,
        y: u64,
        n: usize,
        rank: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let Some(count) = u32::try_from(n).ok() else {
            return Err(GpuError::msg("silu quá dài"));
        };
        let Some(rank) = u32::try_from(rank).ok() else {
            return Err(GpuError::msg("rank quá dài"));
        };
        let mut py = y;
        let mut pn = count;
        let mut prank = rank;
        let mut pscale = scale;
        let mut args = [
            std::ptr::addr_of_mut!(py).cast::<c_void>(),
            std::ptr::addr_of_mut!(pn).cast::<c_void>(),
            std::ptr::addr_of_mut!(prank).cast::<c_void>(),
            std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_SCALE], count.div_ceil(VEC), VEC, &mut args)
    }

    pub(super) fn launch_mix_sig(
        &self,
        xn: u64,
        gate: u64,
        out: u64,
        hidden: usize,
        hc: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let Some(len) = u32::try_from(hidden).ok() else {
            return Err(GpuError::msg("hidden quá dài"));
        };
        let Some(streams) = u32::try_from(hc).ok() else {
            return Err(GpuError::msg("quá nhiều luồng HC"));
        };
        let mut pxn = xn;
        let mut pgate = gate;
        let mut pout = out;
        let mut phidden = len;
        let mut phc = streams;
        let mut pscale = scale;
        let mut args = [
            std::ptr::addr_of_mut!(pxn).cast::<c_void>(),
            std::ptr::addr_of_mut!(pgate).cast::<c_void>(),
            std::ptr::addr_of_mut!(pout).cast::<c_void>(),
            std::ptr::addr_of_mut!(phidden).cast::<c_void>(),
            std::ptr::addr_of_mut!(phc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
        ];
        self.enqueue(self.kernels[K_MIX], len.div_ceil(VEC), VEC, &mut args)
    }

    /// Bước 8: `HC_MIX` cho nhiều token một lần (prefill theo lô). Residual token `t` ở
    /// `res[t]`; `out = (x, x_stride, inj, inj_stride)`: `mixed` của token `t` ghi vào
    /// `x + t * x_stride` f32, inject vào `inj + t * inj_stride` f32. Mỗi khối
    /// `HC_BATCH_TILE` token: `hcb_rms`, GEMM down, `hcb_ss`, GEMM up, `hcb_mix`. Đợi card
    /// trước khi trả (buffer tạm được giải phóng).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_batch(
        &mut self,
        res: &[u64],
        norm_dev: u64,
        down: DevMat,
        up: DevMat,
        hc: usize,
        hidden: usize,
        rank: usize,
        eps: f32,
        out: (u64, usize, u64, usize),
    ) -> Result<(), GpuError> {
        let width = hc.saturating_mul(hidden);
        let drows = rank + hc;
        if res.is_empty()
            || hidden == 0
            || hc == 0
            || norm_dev == 0
            || down.cols != width
            || down.rows != drows
            || up.cols != rank
            || up.rows != width
            || !matches!(down.kind, DevKind::Q4 | DevKind::Q6)
            || !matches!(up.kind, DevKind::Q4 | DevKind::Q6)
            || u32::try_from(res.len().saturating_mul(width.max(out.1).max(out.3))).is_err()
        {
            return Err(GpuError::msg("HC theo lô lệch kích thước"));
        }
        self.bind()?;
        // Chỗ HC thường (`hcb`, `hc_shape`) như sau `hc_res`: caller chép [inject | mixed]
        // của từng token vào đó cho router.
        let off_mixed = drows.next_multiple_of(4);
        let hcb_need = (off_mixed + hidden).saturating_mul(4);
        if hcb_need > self.hcb_cap {
            let old = self.hcb;
            self.hcb = 0;
            self.hcb_cap = 0;
            self.free_ptr(old);
            self.hcb = self.alloc(hcb_need)?;
            self.hcb_cap = hcb_need;
        }
        self.hc_shape = (off_mixed, rank, hc, hidden);
        let chunk = res.len().min(HC_BATCH_TILE);
        let pad = |n: usize| (n * 4).next_multiple_of(256);
        let off_xn = pad(chunk * 2);
        let off_y = off_xn + pad(chunk * width);
        let off_pack = off_y + pad(chunk * drows);
        let off_gate = off_pack + pad(chunk * rank);
        let total = off_gate + pad(chunk * width);
        let buf = self.alloc(total)?;
        let run = self.hc_batch_in(
            buf,
            [off_xn, off_y, off_pack, off_gate],
            res,
            norm_dev,
            (down, up),
            (hc, hidden, rank),
            eps,
            out,
        );
        let synced = self.stream_sync();
        self.free_ptr(buf);
        run.and(synced)
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_batch_in(
        &self,
        buf: u64,
        offs: [usize; 4],
        res: &[u64],
        norm_dev: u64,
        (down, up): (DevMat, DevMat),
        (hc, hidden, rank): (usize, usize, usize),
        eps: f32,
        (x_out, x_stride, inj_out, inj_stride): (u64, usize, u64, usize),
    ) -> Result<(), GpuError> {
        let width = hc * hidden;
        let drows = rank + hc;
        let scale = 1.0 / hc as f32;
        let [xn, y, pack, gate] = offs.map(|o| buf + o as u64);
        for (ci, part) in res.chunks(HC_BATCH_TILE).enumerate() {
            let t0 = ci * HC_BATCH_TILE;
            let m = part.len();
            let tab: Vec<u8> = part.iter().flat_map(|p| p.to_le_bytes()).collect();
            self.htod_bytes(buf, &tab)?;
            {
                let mut ptab = buf;
                let mut pw = norm_dev;
                let mut pout = xn;
                let mut plen = hidden as u32;
                let mut peps = eps;
                let mut pwidth = width as u32;
                let mut args = [
                    std::ptr::addr_of_mut!(ptab).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pw).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pout).cast::<c_void>(),
                    std::ptr::addr_of_mut!(plen).cast::<c_void>(),
                    std::ptr::addr_of_mut!(peps).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pwidth).cast::<c_void>(),
                ];
                self.enqueue_2d(self.kernels[K_HCB_RMS], hc as u32, m as u32, 256, &mut args)?;
            }
            self.launch_q2_multi(down, xn, y, m)?;
            {
                let total = (m * drows) as u32;
                let mut py = y;
                let mut ppack = pack;
                let mut pinj = inj_out + (t0 * inj_stride * 4) as u64;
                let mut pdrows = drows as u32;
                let mut prank = rank as u32;
                let mut pinjs = inj_stride as u32;
                let mut ptotal = total;
                let mut pscale = scale;
                let mut args = [
                    std::ptr::addr_of_mut!(py).cast::<c_void>(),
                    std::ptr::addr_of_mut!(ppack).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pinj).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pdrows).cast::<c_void>(),
                    std::ptr::addr_of_mut!(prank).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pinjs).cast::<c_void>(),
                    std::ptr::addr_of_mut!(ptotal).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
                ];
                self.enqueue(self.kernels[K_HCB_SS], total.div_ceil(256), 256, &mut args)?;
            }
            self.launch_q2_multi(up, pack, gate, m)?;
            {
                let mut pxn = xn;
                let mut pgate = gate;
                let mut pout = x_out + (t0 * x_stride * 4) as u64;
                let mut phidden = hidden as u32;
                let mut phc = hc as u32;
                let mut pscale = scale;
                let mut pwidth = width as u32;
                let mut postride = x_stride as u32;
                let mut args = [
                    std::ptr::addr_of_mut!(pxn).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pgate).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pout).cast::<c_void>(),
                    std::ptr::addr_of_mut!(phidden).cast::<c_void>(),
                    std::ptr::addr_of_mut!(phc).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pscale).cast::<c_void>(),
                    std::ptr::addr_of_mut!(pwidth).cast::<c_void>(),
                    std::ptr::addr_of_mut!(postride).cast::<c_void>(),
                ];
                self.enqueue_2d(
                    self.kernels[K_HCB_MIX],
                    (hidden as u32).div_ceil(256),
                    m as u32,
                    256,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    /// Bước A: `hc_combine` của cả lô prefill trong một launch (`hcb_comb`). Token `t`:
    /// `R_t[s] += (src[t] (+ extra[t] khi flags[t] != 0)) * gains[t * hc + s]`, cùng thứ tự làm
    /// tròn như `hc_combine` nên trùng từng bit. `host`: hàng `extra` tính trên CPU, chép vào
    /// `extra + t * hidden` trước kernel. Đợi card trước khi trả (buffer tạm được giải phóng).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hcb_combine(
        &mut self,
        res: &[u64],
        src: u64,
        extra: u64,
        flags: &[u32],
        host: &[(usize, &[f32])],
        gains: &[f32],
        hidden: usize,
    ) -> Result<(), GpuError> {
        let n = res.len();
        let hc = gains.len().checked_div(n).unwrap_or(0);
        let total = hc.saturating_mul(hidden);
        if n == 0
            || hc == 0
            || src == 0
            || gains.len() != n * hc
            || flags.len() != n
            || total.saturating_mul(4) > self.res_cap
            || (extra == 0 && (flags.iter().any(|&f| f != 0) || !host.is_empty()))
            || host.iter().any(|(t, row)| *t >= n || row.len() != hidden)
            || u32::try_from(n.saturating_mul(total)).is_err()
        {
            return Err(GpuError::msg("combine theo lô lệch kích thước"));
        }
        self.bind()?;
        let pad = |b: usize| b.next_multiple_of(256);
        let off_flag = pad(n * 8);
        let off_gain = off_flag + pad(n * 4);
        let bytes = off_gain + pad(n * hc * 4);
        let mut table = vec![0u8; bytes];
        for (t, p) in res.iter().enumerate() {
            table[t * 8..t * 8 + 8].copy_from_slice(&p.to_le_bytes());
        }
        for (t, f) in flags.iter().enumerate() {
            let at = off_flag + t * 4;
            table[at..at + 4].copy_from_slice(&f.to_le_bytes());
        }
        for (i, g) in gains.iter().enumerate() {
            let at = off_gain + i * 4;
            table[at..at + 4].copy_from_slice(&g.to_le_bytes());
        }
        let buf = self.alloc(bytes)?;
        let run = self.hcb_combine_in(
            buf,
            &table,
            (off_flag, off_gain),
            (src, extra),
            host,
            (hidden, total, n),
        );
        let synced = self.stream_sync();
        self.free_ptr(buf);
        run.and(synced)
    }

    fn hcb_combine_in(
        &self,
        buf: u64,
        table: &[u8],
        (off_flag, off_gain): (usize, usize),
        (src, extra): (u64, u64),
        host: &[(usize, &[f32])],
        (hidden, total, n): (usize, usize, usize),
    ) -> Result<(), GpuError> {
        self.htod_bytes(buf, table)?;
        for &(t, row) in host {
            self.htod_bytes(extra + (t * hidden * 4) as u64, f32_bytes(row))?;
        }
        let mut ptab = buf;
        let mut psrc = src;
        let mut pextra = extra;
        let mut pflag = buf + off_flag as u64;
        let mut pgain = buf + off_gain as u64;
        let mut phidden = hidden as u32;
        let mut ptotal = total as u32;
        let mut args = [
            std::ptr::addr_of_mut!(ptab).cast::<c_void>(),
            std::ptr::addr_of_mut!(psrc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pextra).cast::<c_void>(),
            std::ptr::addr_of_mut!(pflag).cast::<c_void>(),
            std::ptr::addr_of_mut!(pgain).cast::<c_void>(),
            std::ptr::addr_of_mut!(phidden).cast::<c_void>(),
            std::ptr::addr_of_mut!(ptotal).cast::<c_void>(),
        ];
        self.enqueue_2d(
            self.kernels[K_HCB_COMB],
            (total as u32).div_ceil(128),
            n as u32,
            128,
            &mut args,
        )
    }

    /// Launch `hc_combine` đang treo (nếu có) như bình thường.
    pub(super) fn flush_combine(&self) -> Result<(), GpuError> {
        let Some((src, extra, gain, hidden, total)) = self.comb_pending.take() else {
            return Ok(());
        };
        let mut pres = self.res;
        let mut psrc = src;
        let mut pextra = extra;
        let mut pgain = gain;
        let mut phidden = hidden;
        let mut ptot = total;
        let mut args = [
            std::ptr::addr_of_mut!(pres).cast::<c_void>(),
            std::ptr::addr_of_mut!(psrc).cast::<c_void>(),
            std::ptr::addr_of_mut!(pextra).cast::<c_void>(),
            std::ptr::addr_of_mut!(pgain).cast::<c_void>(),
            std::ptr::addr_of_mut!(phidden).cast::<c_void>(),
            std::ptr::addr_of_mut!(ptot).cast::<c_void>(),
        ];
        self.enqueue(
            self.kernels[K_COMBINE],
            total.div_ceil(BLOCK),
            BLOCK,
            &mut args,
        )
    }
}
