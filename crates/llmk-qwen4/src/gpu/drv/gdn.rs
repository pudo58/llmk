//! Gated DeltaNet: phase 1/2, dwconv, silu, chuẩn hoá L2 theo head.

use super::*;

pub(crate) struct GdnLaunch<'a> {
    pub state: u64,
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub z: &'a [f32],
    pub g: &'a [f32],
    pub beta: &'a [f32],
    pub norm: &'a [f32],
    pub n_qk: usize,
    pub d: usize,
    pub eps: f32,
    pub out: &'a mut [f32],
}

impl Device {
    pub(crate) fn gdn_heads(&mut self, job: &mut GdnLaunch<'_>) -> Result<(), GpuError> {
        let d = job.d;
        let n_qk = job.n_qk;
        if d != 128 || n_qk == 0 || job.state == 0 {
            return Err(GpuError::msg("GDN chỉ chạy head 128"));
        }
        let n_v = job.g.len();
        if job.q.len() != n_qk * d
            || job.k.len() != n_qk * d
            || job.v.len() != n_v * d
            || job.z.len() != n_v * d
            || job.beta.len() != n_v
            || job.norm.len() != d
            || job.out.len() != n_v * d
            || n_v == 0
        {
            return Err(GpuError::msg("GDN lệch kích thước"));
        }
        let off_q = 0usize;
        let off_k = n_qk * d;
        let off_v = off_k + n_qk * d;
        let off_z = off_v + n_v * d;
        let off_g = off_z + n_v * d;
        let off_beta = off_g + n_v;
        let off_norm = off_beta + n_v;
        let off_o = off_norm + d;
        let need = off_o + n_v * d;
        self.bind()?;
        self.grow_scratch(need.saturating_mul(4))?;
        self.htod_bytes(self.at(off_q), f32_bytes(job.q))?;
        self.htod_bytes(self.at(off_k), f32_bytes(job.k))?;
        self.htod_bytes(self.at(off_v), f32_bytes(job.v))?;
        self.htod_bytes(self.at(off_z), f32_bytes(job.z))?;
        self.htod_bytes(self.at(off_g), f32_bytes(job.g))?;
        self.htod_bytes(self.at(off_beta), f32_bytes(job.beta))?;
        self.htod_bytes(self.at(off_norm), f32_bytes(job.norm))?;
        let mut ps = job.state;
        let mut pq = self.at(off_q);
        let mut pk = self.at(off_k);
        let mut pv = self.at(off_v);
        let mut pz = self.at(off_z);
        let mut pg = self.at(off_g);
        let mut pb = self.at(off_beta);
        let mut pn = self.at(off_norm);
        let mut po = self.at(off_o);
        let mut pd = u32::try_from(d).unwrap_or(0);
        let mut pnqk = u32::try_from(n_qk).unwrap_or(0);
        let mut peps = job.eps;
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
        if d == 128 {
            self.enqueue(self.kernels[K_GDN2], grid, 512, &mut args)?;
        } else {
            let block = u32::try_from(d).map_err(|_| GpuError::msg("head quá dài"))?;
            self.enqueue(self.kernels[K_GDN], grid, block, &mut args)?;
        }
        self.stream_sync()?;
        self.dtoh_bytes(f32_bytes_mut(job.out), po)
    }

    /// qkv, beta, conv, silu, L2 trên card. Chỉ kéo beta về host.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_phase1(
        &mut self,
        qkv: DevMat,
        beta: DevMat,
        x: &[f32],
        x_dev: u64,
        conv_w: &[f32],
        conv_dev: u64,
        hist: u64,
        channels: usize,
        k: usize,
        n_qk: usize,
        d: usize,
        eps: f32,
        ba: &mut [f32],
        inject: Option<&mut [f32]>,
    ) -> Result<(), GpuError> {
        let x_len = if x_dev != 0 { qkv.cols } else { x.len() };
        if k == 0
            || d != 128
            || x_len != qkv.cols
            || x_len != beta.cols
            || ba.len() != beta.rows
            || conv_w.len() != k.saturating_mul(channels)
            || qkv.rows < channels
        {
            return Err(GpuError::msg("DeltaNet phase 1 lệch kích thước"));
        }
        self.bind()?;
        self.grow_x(x_len.saturating_mul(4))?;
        self.grow_y(qkv.rows.saturating_mul(4))?;
        let conv_bytes = conv_w.len().saturating_mul(4);
        self.grow_scratch(beta.rows.saturating_mul(4).saturating_add(conv_bytes))?;
        // `x_dev` khác 0: `x` đã nằm trên card (mixed của HC), không chép lên.
        let xp = if x_dev != 0 {
            x_dev
        } else {
            self.htod_bytes(self.x, f32_bytes(x))?;
            self.x
        };
        // `conv_dev` khác 0: trọng số conv đã ghim trên card, khỏi chép 128 KB mỗi lớp.
        let conv_ptr = if conv_dev != 0 {
            conv_dev
        } else {
            let ptr = self.scratch + (beta.rows.saturating_mul(4) as u64);
            self.htod_bytes(ptr, f32_bytes(conv_w))?;
            ptr
        };
        // L2: `beta` trước, rồi đọc sớm `ba` (+ `inject` của HC) qua buffer ghim và một
        // event; GEMV qkv/conv/silu/l2 vẫn chạy trên card trong lúc host tính beta/g và
        // xếp phase 2. Các kernel độc lập nên kết quả trùng bit với thứ tự cũ.
        self.launch_kind(beta, xp, self.scratch)?;
        let (_, rank, hc, _) = self.hc_shape;
        let inj_len = inject.as_ref().map_or(0, |i| i.len());
        if inject.is_some() && (self.hcb == 0 || inj_len != hc) {
            return Err(GpuError::msg("đọc HC lệch kích thước"));
        }
        let ba_bytes = ba.len().saturating_mul(4);
        self.ensure_readback(ba_bytes.saturating_add(inj_len.saturating_mul(4)))?;
        let stream = self.stream as *mut c_void;
        // SAFETY: rb_host ghim, đủ chỗ; nguồn là bộ nhớ device của context; cùng stream.
        self.check(unsafe {
            (self.api.dtoh_async)(self.rb_host as *mut c_void, self.scratch, ba_bytes, stream)
        })?;
        if inj_len != 0 {
            // SAFETY: rb_host ghim đủ ba_bytes + inj_len * 4 byte (ensure_readback phía trên); nguồn nằm trong hcb; cùng stream.
            self.check(unsafe {
                (self.api.dtoh_async)(
                    (self.rb_host + ba_bytes) as *mut c_void,
                    self.hcb + (rank.saturating_mul(4) as u64),
                    inj_len.saturating_mul(4),
                    stream,
                )
            })?;
        }
        // SAFETY: event do ensure_readback tạo.
        self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
        self.launch_kind(qkv, xp, self.y)?;
        if g3_mode() & 1 != 0 && (channels, k, n_qk) == (8192, 4, 16) {
            self.delta_fused(self.y, hist, conv_ptr, eps)?;
        } else {
            self.launch_dwconv(self.y, hist, conv_ptr, self.y, channels, k)?;
            self.launch_silu(self.y, channels)?;
            self.launch_l2(self.y, n_qk.saturating_mul(2), eps)?;
        }
        // SAFETY: event vừa ghi trên stream này.
        self.event_wait(self.rb_event)?;
        // SAFETY: DtoH trước event đã xong; rb_host đủ `ba_bytes + inj_len * 4` byte.
        let host =
            unsafe { std::slice::from_raw_parts(self.rb_host as *const f32, ba.len() + inj_len) };
        ba.copy_from_slice(&host[..ba.len()]);
        if let Some(inject) = inject {
            inject.copy_from_slice(&host[ba.len()..]);
        }
        Ok(())
    }

    /// GDN đọc qkv đang ở trên card, rồi nhân `proj`. Một lần đợi.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_phase2(
        &mut self,
        proj: DevMat,
        state: u64,
        n_qk: usize,
        n_v: usize,
        d: usize,
        eps: f32,
        norm: &[f32],
        g: &[f32],
        beta_h: &[f32],
        y: Option<&mut [f32]>,
    ) -> Result<u64, GpuError> {
        if d != 128
            || state == 0
            || g.len() != n_v
            || beta_h.len() != n_v
            || norm.len() != d
            || proj.cols != n_v.saturating_mul(d)
            || y.as_ref().is_some_and(|y| y.len() != proj.rows)
        {
            return Err(GpuError::msg("DeltaNet phase 2 lệch kích thước"));
        }
        if proj.rows.saturating_mul(4) > self.y_cap {
            return Err(GpuError::msg("buffer qkv không đủ chỗ cho ssm_out"));
        }
        self.grow_x(n_v.saturating_mul(d).saturating_mul(4))?;
        let o = self.x;
        let q = self.y;
        let k = self.y + ((n_qk.saturating_mul(d).saturating_mul(4)) as u64);
        let v = self.y + ((n_qk.saturating_mul(2).saturating_mul(d).saturating_mul(4)) as u64);
        let z = self.y
            + (((n_qk.saturating_mul(2).saturating_add(n_v))
                .saturating_mul(d)
                .saturating_mul(4)) as u64);
        self.gdn_ptrs(state, q, k, v, z, g, beta_h, norm, n_qk, n_v, d, eps, o)?;
        let y_ptr = self.y;
        self.launch_kind(proj, o, y_ptr)?;
        // Không có `y`: kết quả ở lại card (`y_ptr`) cho `hc_combine`, không đợi.
        if let Some(y) = y {
            self.stream_sync()?;
            self.dtoh_bytes(f32_bytes_mut(y), y_ptr)?;
        }
        Ok(y_ptr)
    }

    /// M4: phần còn lại của phase 1 (qkv, conv, silu, L2) rồi phase 2, không readback:
    /// `beta`/`g` đã tính sẵn cho cả lô. Cùng kernel, cùng thứ tự với phase 1 + 2.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_tail(
        &mut self,
        qkv: DevMat,
        xp: u64,
        conv_ptr: u64,
        hist: u64,
        channels: usize,
        k: usize,
        n_qk: usize,
        d: usize,
        eps: f32,
        proj: DevMat,
        state: u64,
        n_v: usize,
        norm: &[f32],
        g: &[f32],
        beta_h: &[f32],
        qkv_pre: u64,
        o_out: u64,
    ) -> Result<u64, GpuError> {
        if k == 0 || d != 128 || xp == 0 || conv_ptr == 0 || qkv.rows < channels {
            return Err(GpuError::msg("DeltaNet tail lệch kích thước"));
        }
        self.bind()?;
        self.grow_y(qkv.rows.saturating_mul(4))?;
        if qkv_pre != 0 {
            // D5: `qkv · x` của token đã tính trong GEMM cả lô (`gemm_dev`), chỉ chép hàng.
            self.dtod(self.y, qkv_pre, qkv.rows.saturating_mul(4))?;
        } else {
            self.launch_kind(qkv, xp, self.y)?;
        }
        self.launch_dwconv(self.y, hist, conv_ptr, self.y, channels, k)?;
        self.launch_silu(self.y, channels)?;
        self.launch_l2(self.y, n_qk.saturating_mul(2), eps)?;
        if o_out != 0 {
            // D5: đầu vào của `proj` vào hàng riêng của token; caller chạy `proj` một GEMM
            // cho cả lô (`gemm_dev`), nên không có launch `proj` và không trả con trỏ.
            if state == 0
                || g.len() != n_v
                || beta_h.len() != n_v
                || norm.len() != d
                || proj.cols != n_v.saturating_mul(d)
                || !o_out.is_multiple_of(16)
            {
                return Err(GpuError::msg("DeltaNet tail hoãn proj lệch kích thước"));
            }
            let unit = d.saturating_mul(4);
            let at = |heads: usize| self.y + (heads.saturating_mul(unit) as u64);
            let (q, kp, v, z) = (at(0), at(n_qk), at(n_qk * 2), at(n_qk * 2 + n_v));
            self.gdn_ptrs(
                state, q, kp, v, z, g, beta_h, norm, n_qk, n_v, d, eps, o_out,
            )?;
            return Ok(0);
        }
        self.delta_phase2(proj, state, n_qk, n_v, d, eps, norm, g, beta_h, None)
    }

    /// D5: phần tuần tự của `n` token DeltaNet trong một lượt xếp lệnh, không đợi. Token `t`
    /// có hàng `qkv · x` ở `qpre + t · qstride` (`gemm_dev`), xử lý tại chỗ; đầu vào của
    /// `proj` ghi vào `o_out + t · ostride`. `gates` là `[g (n_v) | beta (n_v)]` mỗi token.
    /// Cùng kernel và cùng thứ tự token với `delta_tail`, nên state và đầu ra trùng bit;
    /// khác ở chỗ không chép hàng qkv và chỉ chép `gates` lên card một lần.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn delta_tails(
        &mut self,
        (qpre, qstride): (u64, usize),
        qkv_rows: usize,
        conv_ptr: u64,
        hist: u64,
        (channels, k, n_qk, n_v, d): (usize, usize, usize, usize, usize),
        eps: f32,
        state: u64,
        norm: &[f32],
        gates: &[f32],
        (o_out, ostride): (u64, usize),
        n: usize,
    ) -> Result<(), GpuError> {
        let unit = d.saturating_mul(4);
        if k == 0
            || d != 128
            || n == 0
            || state == 0
            || conv_ptr == 0
            || qkv_rows < channels
            || qkv_rows < (n_qk * 2 + n_v * 2) * d
            || qstride < qkv_rows * 4
            || ostride < n_v * unit
            || norm.len() != d
            || gates.len() != n * n_v * 2
            || [qpre, o_out]
                .iter()
                .any(|p| *p == 0 || !p.is_multiple_of(16))
            || !qstride.is_multiple_of(16)
            || !ostride.is_multiple_of(16)
        {
            return Err(GpuError::msg("DeltaNet tail theo lô lệch kích thước"));
        }
        self.bind()?;
        // [gates của n token | norm] trong buffer `x` (không dùng khi `proj` hoãn): một HtoD.
        let off_norm = gates.len();
        self.grow_x((off_norm + d).saturating_mul(4))?;
        let mut packed = Vec::with_capacity(off_norm + d);
        packed.extend_from_slice(gates);
        packed.extend_from_slice(norm);
        self.htod_bytes(self.x, f32_bytes(&packed))?;
        let norm_ptr = self.x + (off_norm * 4) as u64;
        let fused = (channels, k, n_qk) == (8192, 4, 16);
        for t in 0..n {
            let row = qpre + (t * qstride) as u64;
            if fused {
                // G3: một kernel thay cho dwconv + silu + l2, đã kiểm trùng bit.
                self.delta_fused(row, hist, conv_ptr, eps)?;
            } else {
                self.launch_dwconv(row, hist, conv_ptr, row, channels, k)?;
                self.launch_silu(row, channels)?;
                self.launch_l2(row, n_qk.saturating_mul(2), eps)?;
            }
            let at = |heads: usize| row + (heads * unit) as u64;
            let g = self.x + (t * n_v * 2 * 4) as u64;
            self.gdn_prepared(
                state,
                at(0),
                at(n_qk),
                at(n_qk * 2),
                at(n_qk * 2 + n_v),
                g,
                g + (n_v * 4) as u64,
                norm_ptr,
                n_qk,
                n_v,
                d,
                eps,
                o_out + (t * ostride) as u64,
            )?;
        }
        Ok(())
    }

    /// D5: `y` (`[m, rows]`) = `mat` nhân `m` vector liền nhau ở `x` (`[m, cols]`), không đợi.
    /// Q4_K/Q6_K đọc mỗi khối lượng tử một lần cho cả lô, từng hàng trùng bit với `gemv_dev`.
    /// `false`: kiểu ma trận không có GEMM, caller chạy GEMV từng vector.
    pub(crate) fn gemm_dev(
        &mut self,
        mat: DevMat,
        x: u64,
        y: u64,
        m: usize,
    ) -> Result<bool, GpuError> {
        if !matches!(mat.kind, DevKind::Q4 | DevKind::Q6) || !mat.cols.is_multiple_of(256) {
            return Ok(false);
        }
        self.bind()?;
        self.launch_q2_multi(mat, x, y, m)?;
        Ok(true)
    }

    /// GEMV đầu vào/đầu ra đều trên card, không đợi.
    pub(crate) fn gemv_dev(&mut self, mat: DevMat, x: u64, y: u64) -> Result<(), GpuError> {
        self.bind()?;
        self.launch_kind(mat, x, y)
    }

    /// Con trỏ device của `inject` từ lần HC gần nhất (0 khi chưa có HC).
    pub(crate) fn hc_inject(&self) -> u64 {
        if self.hcb == 0 {
            return 0;
        }
        self.hcb + (self.hc_shape.1.saturating_mul(4) as u64)
    }

    /// Đọc f32 từ card qua buffer ghim (đợi stream).
    pub(crate) fn read_f32(&mut self, src: u64, out: &mut [f32]) -> Result<(), GpuError> {
        self.download_staged(src, f32_bytes_mut(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn_ptrs(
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
    pub(super) fn gdn_prepared(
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
        self.enqueue(self.kernels[K_GDN2], grid, 512, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_dwconv(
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

    pub(super) fn delta_fused(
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

    pub(super) fn launch_silu(&self, x: u64, n: usize) -> Result<(), GpuError> {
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

    pub(super) fn launch_l2(&self, x: u64, heads: usize, eps: f32) -> Result<(), GpuError> {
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
