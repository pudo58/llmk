//! HC theo lô cho prefill: `hc_batch`, vùng tạm dùng chung và combine của lô.

use super::*;

/// HC theo lô của prefill.
pub(crate) trait HcBatchOps {
    /// Bước 8: `HC_MIX` cho nhiều token một lần (prefill theo lô). Residual token `t` ở
    /// `res[t]`; `out = (x, x_stride, inj, inj_stride)`: `mixed` của token `t` ghi vào
    /// `x + t * x_stride` f32, inject vào `inj + t * inj_stride` f32. Mỗi khối
    /// `HC_BATCH_TILE` token: `hcb_rms`, GEMM down, `hcb_ss`, GEMM up, `hcb_mix`. Chỉ xếp lệnh,
    /// không đợi card (R8); vùng tạm là `batch_tmp`, trả ở cuối lô.
    #[allow(clippy::too_many_arguments)]
    fn hc_batch(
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
        mma: u8,
    ) -> Result<(), GpuError>;

    /// R8: con trỏ `batch_tmp` đủ `need` byte. Vùng chỉ chứa trung gian của một lần gọi nên
    /// khi tăng cỡ không giữ dữ liệu cũ; đợi card xong lệnh đang đọc vùng cũ rồi mới trả.
    /// Chỉ lỗi OOM của chính lần cấp mới được caller thử lại; lỗi đợi card hay trả vùng cũ thì không.
    fn reserve_batch_tmp(&mut self, need: usize) -> Result<u64, GpuError>;

    /// R8: trả `batch_tmp` ở cuối lô prefill, trước warm, để cache expert lấy lại chỗ.
    /// Trả số byte đã giải phóng. Lỗi trả kèm con trỏ caller phải cách ly:
    /// - đợi card lỗi (R8i): `0`, vùng giữ tới `Device::drop` vì có thể còn lệnh đang đọc nó;
    /// - `cuMemFree` lỗi (R11 review C2): con trỏ đã rời `Device`, không giải phóng lại lần nữa.
    fn release_batch_tmp(&mut self) -> Result<usize, (u64, GpuError)>;

    fn expand_hc(&self, mat: DevMat, dst: u64) -> Result<(), GpuError>;

    fn expand_hc_split(&self, mat: DevMat, dst_hi: u64, dst_lo: u64) -> Result<(), GpuError>;

    #[allow(clippy::too_many_arguments)]
    fn launch_hcb_ss(
        &self,
        y: u64,
        pack: u64,
        inj: u64,
        drows: usize,
        rank: usize,
        inj_stride: usize,
        total: usize,
        scale: f32,
    ) -> Result<(), GpuError>;

    #[allow(clippy::too_many_arguments)]
    fn hc_batch_in(
        &self,
        buf: u64,
        offs: [usize; 4],
        alt: Option<HcAlt>,
        res: &[u64],
        norm_dev: u64,
        down_up: (DevMat, DevMat),
        hc_hidden_rank: (usize, usize, usize),
        eps: f32,
        x_out_x_stride_inj_out_inj_stride: (u64, usize, u64, usize),
    ) -> Result<(), GpuError>;

    /// Bước A: `hc_combine` của cả lô prefill trong một launch (`hcb_comb`). Token `t`:
    /// `R_t[s] += (src[t] (+ extra[t] khi flags[t] != 0)) * gains[t * hc + s]`, cùng thứ tự làm
    /// tròn như `hc_combine` nên trùng từng bit. `host`: hàng `extra` tính trên CPU, chép vào
    /// `extra + t * hidden` trước kernel. Khi chạy bất đồng bộ, DevBufs giữ
    /// vùng extra đến khi stream tính hoàn tất.
    #[allow(clippy::too_many_arguments)]
    fn hcb_combine(
        &mut self,
        res: &[u64],
        src: u64,
        extra: u64,
        flags: &[u32],
        host: &[(usize, &[f32])],
        gains: &[f32],
        hidden: usize,
    ) -> Result<(), GpuError>;

    fn hcb_combine_in(
        &self,
        buf: u64,
        table: &[u8],
        off_flag_off_gain: (usize, usize),
        src_extra: (u64, u64),
        host: &[(usize, &[f32])],
        hidden_total_n: (usize, usize, usize),
    ) -> Result<(), GpuError>;
}

impl HcBatchOps for Device {
    #[allow(clippy::too_many_arguments)]
    fn hc_batch(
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
        mma: u8,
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
        // R8: `bind` có thể launch combine treo (L8), nên lỗi của nó không được thử lại.
        self.bind().map_err(no_retry)?;
        // Chỗ HC thường (`hcb`, `hc_shape`) như sau `hc_res`: caller chép [inject | mixed]
        // của từng token vào đó cho router.
        let off_mixed = drows.next_multiple_of(4);
        let hcb_need = (off_mixed + hidden).saturating_mul(4);
        if hcb_need > self.hcb_cap {
            let old = self.hcb;
            if old != 0 {
                self.release_graphs();
            }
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
        let kinds = (down.kind, up.kind);
        let alt = match mma {
            6..=8 => hc_fp32_reord_ok(mma, (width, rank), kinds),
            1..=5 if !self.hc_fp32_only => {
                hc_mma_layout(mma, total, chunk, (hc, width, rank), kinds).map(HcAlt::Mma)
            }
            _ => None,
        };
        let buf = match alt {
            // Để runtime đẩy expert trước. Lỗi drain/free đã qua no_retry.
            Some(HcAlt::Mma(lay)) => self.reserve_batch_tmp(lay.total).map_err(|mut err| {
                if err.code == CUDA_OOM {
                    err.kind = crate::gpu::GpuErrorKind::HcMmaOom;
                }
                err
            })?,
            _ => self.reserve_batch_tmp(total)?,
        };
        // R8: không đợi card. Mọi lệnh đọc `mixed`/`inject` chạy sau trên cùng compute stream,
        // `batch_tmp` chỉ được cấp lại sau `drain`, và `htod_bytes` đã chép bảng con trỏ ra vùng
        // đệm riêng. Lỗi sau khi đã xếp lệnh không được thử lại (xem `no_retry`).
        self.hc_batch_in(
            buf,
            [off_xn, off_y, off_pack, off_gate],
            alt,
            res,
            norm_dev,
            (down, up),
            (hc, hidden, rank),
            eps,
            out,
        )
        .map_err(no_retry)?;
        if alt.is_some() {
            super::super::HC_MMA_N.fetch_add(1, Relaxed);
        } else if mma != 0 {
            super::super::HC_MMA_FALLBACK.fetch_add(1, Relaxed);
        }
        Ok(())
    }

    fn reserve_batch_tmp(&mut self, need: usize) -> Result<u64, GpuError> {
        if need <= self.batch_tmp_cap {
            return Ok(self.batch_tmp);
        }
        let old = self.batch_tmp;
        if old != 0 {
            self.drain().map_err(no_retry)?;
            self.try_free_ptr(old).map_err(no_retry)?;
            self.batch_tmp = 0;
            self.batch_tmp_cap = 0;
        }
        self.batch_tmp = self.alloc(need)?;
        self.batch_tmp_cap = need;
        super::super::BATCH_TMP_GROW.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(self.batch_tmp)
    }

    fn release_batch_tmp(&mut self) -> Result<usize, (u64, GpuError)> {
        self.hc_fp32_only = false;
        let ptr = self.batch_tmp;
        if ptr == 0 {
            return Ok(0);
        }
        self.drain().map_err(|err| (0, err))?;
        let bytes = self.batch_tmp_cap;
        self.batch_tmp = 0;
        self.batch_tmp_cap = 0;
        self.try_free_ptr(ptr).map_err(|err| (ptr, err))?;
        Ok(bytes)
    }

    fn expand_hc(&self, mat: DevMat, dst: u64) -> Result<(), GpuError> {
        if self.kprof.is_some() {
            self.kshape
                .set((mat.rows as u32, mat.cols as u32, 1, mat_bytes(&mat)));
        }
        self.expand_dense(mat, dst)
    }

    fn expand_hc_split(&self, mat: DevMat, dst_hi: u64, dst_lo: u64) -> Result<(), GpuError> {
        if self.kprof.is_some() {
            self.kshape
                .set((mat.rows as u32, mat.cols as u32, 2, mat_bytes(&mat)));
        }
        self.expand_dense_split(mat, dst_hi, dst_lo)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hcb_ss(
        &self,
        y: u64,
        pack: u64,
        inj: u64,
        drows: usize,
        rank: usize,
        inj_stride: usize,
        total: usize,
        scale: f32,
    ) -> Result<(), GpuError> {
        let total = total as u32;
        let mut py = y;
        let mut ppack = pack;
        let mut pinj = inj;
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
        self.enqueue(self.kernels[K_HCB_SS], total.div_ceil(256), 256, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_batch_in(
        &self,
        buf: u64,
        offs: [usize; 4],
        alt: Option<HcAlt>,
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
        let down_inj = if let Some(HcAlt::Mma(lay)) = alt {
            if lay.mode == 5 {
                self.expand_hc_split(up, buf + lay.off_w_up as u64, buf + lay.off_w_up_lo as u64)?;
            } else {
                self.expand_hc(up, buf + lay.off_w_up as u64)?;
            }
            if matches!(lay.mode, 2 | 4 | 5) {
                let down_rank = DevMat {
                    ptr: down.ptr,
                    rows: rank,
                    cols: width,
                    kind: down.kind,
                };
                if lay.mode == 5 {
                    self.expand_hc_split(
                        down_rank,
                        buf + lay.off_w_down as u64,
                        buf + lay.off_w_down_lo as u64,
                    )?;
                } else {
                    self.expand_hc(down_rank, buf + lay.off_w_down as u64)?;
                }
                let block_bytes = match down.kind {
                    DevKind::Q4 => 144usize,
                    DevKind::Q6 => 210usize,
                    _ => return Err(GpuError::msg("HC MMA down cần Q4_K/Q6_K")),
                };
                let inj_off = rank * (width / 256) * block_bytes;
                Some(DevMat {
                    ptr: down.ptr + inj_off as u64,
                    rows: hc,
                    cols: width,
                    kind: down.kind,
                })
            } else {
                None
            }
        } else {
            None
        };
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
            let inj_ptr = inj_out + (t0 * inj_stride * 4) as u64;
            match (alt, down_inj) {
                (Some(HcAlt::Mma(lay)), Some(inj_mat)) => {
                    // Chế độ 2/4/5: `rank` hàng đầu của down chạy FP16 MMA; `hc` hàng `inject` giữ FP32.
                    let w_down = buf + lay.off_w_down as u64;
                    let x16 = buf + lay.off_x16 as u64;
                    if lay.mode == 2 {
                        self.dense_shaped(xn, width, w_down, y, x16, m, rank, width, false)?;
                    } else {
                        let w_down_lo = (lay.mode == 5).then_some(buf + lay.off_w_down_lo as u64);
                        let x16_lo = buf + lay.off_x16_lo as u64;
                        let split_k = (lay.down_splits > 1)
                            .then_some((buf + lay.off_part as u64, lay.down_splits));
                        self.dense_split_shaped(
                            xn,
                            width,
                            (w_down, w_down_lo),
                            y,
                            (x16, x16_lo),
                            (m, rank, width),
                            split_k,
                        )?;
                    }
                    let y_inj = y + (m * rank * 4) as u64;
                    self.launch_q2_multi(inj_mat, xn, y_inj, m)?;
                    self.launch_hcb_ss(y, pack, inj_ptr, rank, rank, inj_stride, m * rank, scale)?;
                    self.launch_hcb_ss(y_inj, pack, inj_ptr, hc, 0, inj_stride, m * hc, scale)?;
                }
                (
                    Some(HcAlt::Fp32Reord {
                        down_cap: Some(cap),
                    }),
                    _,
                ) => {
                    // Chế độ 6/8: cả `drows = rank + hc` hàng (kể cả `inject`) dùng kernel FP32 đổi thứ tự cộng.
                    self.launch_q2_reord(down, xn, y, m, cap)?;
                    self.launch_hcb_ss(
                        y,
                        pack,
                        inj_ptr,
                        drows,
                        rank,
                        inj_stride,
                        m * drows,
                        scale,
                    )?;
                }
                _ => {
                    self.launch_q2_multi(down, xn, y, m)?;
                    self.launch_hcb_ss(
                        y,
                        pack,
                        inj_ptr,
                        drows,
                        rank,
                        inj_stride,
                        m * drows,
                        scale,
                    )?;
                }
            }
            match alt {
                Some(HcAlt::Mma(lay)) => {
                    let w_up = buf + lay.off_w_up as u64;
                    let x16 = buf + lay.off_x16 as u64;
                    if lay.mode <= 2 {
                        // Chế độ 1 & 2: HC up chạy FP16 MMA đơn.
                        self.dense_shaped(pack, rank, w_up, gate, x16, m, width, rank, false)?;
                    } else {
                        // Chế độ 3/4/5: HC up chạy FP16 MMA tách hi+lo (2 hoặc 3 MMA).
                        let w_up_lo = (lay.mode == 5).then_some(buf + lay.off_w_up_lo as u64);
                        let x16_lo = buf + lay.off_x16_lo as u64;
                        self.dense_split_shaped(
                            pack,
                            rank,
                            (w_up, w_up_lo),
                            gate,
                            (x16, x16_lo),
                            (m, width, rank),
                            None,
                        )?;
                    }
                }
                Some(HcAlt::Fp32Reord { .. }) => {
                    // Chế độ 6/7/8: HC up dùng kernel FP32 đổi thứ tự cộng.
                    self.launch_q2_reord(up, pack, gate, m, 8)?;
                }
                None => {
                    self.launch_q2_multi(up, pack, gate, m)?;
                }
            }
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

    #[allow(clippy::too_many_arguments)]
    fn hcb_combine(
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
        self.bind().map_err(no_retry)?;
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
        let buf = self.reserve_batch_tmp(bytes)?;
        let run = self.hcb_combine_in(
            buf,
            &table,
            (off_flag, off_gain),
            (src, extra),
            host,
            (hidden, total, n),
        );
        // htod_bytes giữ bản sao của hàng host. Chỉ đường đồng bộ mới trả
        // cbuf ngay sau combine. Lỗi sau khi có thể ghi residual không được thử lại.
        let synced = if extra != 0 && !super::super::super::batch_async() {
            self.stream_sync()
        } else {
            Ok(())
        };
        run.and(synced).map_err(no_retry)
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
}
