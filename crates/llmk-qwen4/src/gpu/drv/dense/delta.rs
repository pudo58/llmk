//! DeltaNet của đường dense theo lô: beta và inject, chia cửa sổ activation, hồi quy.

use super::*;

/// DeltaNet của đường dense theo lô.
pub(crate) trait DenseDeltaOps {
    #[allow(clippy::too_many_arguments)]
    fn dense_ba(
        &mut self,
        beta: DevMat,
        x: u64,
        ba: u64,
        n: usize,
        host: &mut [f32],
        plan: &DenseBatch,
        qkv_proj: [DevMat; 2],
    ) -> Result<(), GpuError>;

    /// Chỉ chia activation theo cửa sổ. Giải lượng tử hai ma trận một lần mỗi lớp.
    /// `gb(t0, dst)` ghi gate/beta của `dst.len() / 64` token từ `t0`; gọi một lần mỗi cửa sổ,
    /// sau khi chiếu cửa sổ đó, để host tính cửa sổ kế trong lúc card chạy cửa sổ trước.
    #[allow(clippy::too_many_arguments)]
    fn dense_delta(
        &mut self,
        plan: &DenseBatch,
        qkv_proj: [DevMat; 2],
        x: u64,
        ba: u64,
        n: usize,
        gb: &mut dyn FnMut(usize, &mut [f32]),
        conv: u64,
        hist: u64,
        state: u64,
        norm: u64,
        eps: f32,
        out: u64,
    ) -> Result<(), GpuError>;

    /// r chứa [M,4096] đầu ra và [M,8192] tạm cho QK/V.
    #[allow(clippy::too_many_arguments)]
    fn delta_window(
        &self,
        stage: u8,
        m: usize,
        raw: u64,
        ba: u64,
        conv: u64,
        hist: u64,
        state: u64,
        norm: u64,
        eps: f32,
        r: u64,
    ) -> Result<(), GpuError>;
}

impl DenseDeltaOps for Device {
    #[allow(clippy::too_many_arguments)]
    fn dense_ba(
        &mut self,
        beta: DevMat,
        x: u64,
        ba: u64,
        n: usize,
        host: &mut [f32],
        plan: &DenseBatch,
        [qkv, proj]: [DevMat; 2],
    ) -> Result<(), GpuError> {
        let stage = plan.stage;
        self.bind()?;
        if matches!(beta.kind, DevKind::F16) {
            // `qwen35moe`: beta/alpha Q8_0 đã giải FP16 khi ghim, GEMV nhiều hàng FP16.
            self.launch_rows(beta, x, ba, 2048, n)?;
        } else if stage >= 3 {
            self.launch_q2_multi(beta, x, ba, n)?;
        } else {
            for t in 0..n as u64 {
                self.launch_kind(beta, x + t * 8192, ba + t * 256)?;
            }
        }
        // R9: DtoH cả beta và inject. Trong lúc host tính gb, card đã có
        // hai lần giải lượng tử và projection cửa sổ đầu tiên để chạy.
        let bytes = std::mem::size_of_val(host);
        self.ensure_readback(bytes)?;
        let stream = self.stream as *mut c_void;
        // SAFETY: rb_host của Device đủ bytes, ba và inject liền nhau, cùng stream.
        self.check(unsafe {
            (self.api.dtoh_async)(self.rb_host as *mut c_void, ba, bytes, stream)
        })?;
        let run = (|| {
            // SAFETY: ensure_readback đã tạo event trên context hiện hành.
            self.check(unsafe { (self.api.event_record)(self.rb_event as *mut c_void, stream) })?;
            let wi = plan.ptr;
            let wo = wi + QKVZ_W as u64;
            let raw = wo + PROJ_W as u64;
            let tmp = raw + plan.window as u64 * 12288 * 4;
            self.expand_dense(qkv, wi)?;
            if stage >= 2 {
                self.expand_dense(proj, wo)?;
            }
            self.dense(
                x,
                2048,
                wi,
                raw,
                tmp,
                n.min(plan.window),
                12288,
                2048,
                plan.wide,
            )?;
            self.event_wait(self.rb_event)
        })();
        run.inspect_err(|_| {
            let _ = self.stream_sync();
        })?;
        // SAFETY: event sau DtoH đã xong, rb_host đủ số f32 và không trùng host.
        unsafe {
            std::ptr::copy_nonoverlapping(self.rb_host as *const f32, host.as_mut_ptr(), host.len())
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dense_delta(
        &mut self,
        plan: &DenseBatch,
        [_, proj]: [DevMat; 2],
        x: u64,
        ba: u64,
        n: usize,
        gb: &mut dyn FnMut(usize, &mut [f32]),
        conv: u64,
        hist: u64,
        state: u64,
        norm: u64,
        eps: f32,
        out: u64,
    ) -> Result<(), GpuError> {
        let cap = plan.window as u64;
        let wi = plan.ptr;
        let wo = wi + QKVZ_W as u64;
        let raw = wo + PROJ_W as u64;
        let tmp = raw + cap * 12288 * 4;
        let r = tmp + cap * 4096 * 2;
        let mut win = vec![0f32; plan.window.min(n) * 64];
        // `dense_ba` đã bung hai ma trận và chiếu cửa sổ đầu. gb của cửa sổ ghi đè `ba` của
        // chính nó; htod_bytes giữ bản sao, mọi vùng còn lại sống hết lô.
        let run = (|| {
            for t0 in (0..n).step_by(plan.window) {
                let m = (n - t0).min(plan.window);
                let x0 = x + t0 as u64 * 8192;
                let y0 = out + t0 as u64 * 8192;
                if t0 != 0 {
                    self.dense(x0, 2048, wi, raw, tmp, m, 12288, 2048, plan.wide)?;
                }
                gb(t0, &mut win[..m * 64]);
                self.htod_bytes(ba + t0 as u64 * 256, f32_bytes(&win[..m * 64]))?;
                self.delta_window(
                    plan.stage,
                    m,
                    raw,
                    ba + t0 as u64 * 256,
                    conv,
                    hist,
                    state,
                    norm,
                    eps,
                    r,
                )?;
                if plan.stage == 1 {
                    for t in 0..m as u64 {
                        self.launch_kind(proj, r + t * 16384, y0 + t * 8192)?;
                    }
                }
                if plan.stage >= 2 {
                    self.dense(r, 4096, wo, y0, tmp, m, 2048, 4096, plan.wide)?;
                }
            }
            Ok(())
        })();
        if run.is_err() {
            // Lỗi giữa chừng: đợi stream trước khi trả vùng tạm cho caller.
            let _ = self.stream_sync();
        }
        run
    }

    #[allow(clippy::too_many_arguments)]
    fn delta_window(
        &self,
        stage: u8,
        m: usize,
        mut raw: u64,
        ba: u64,
        mut conv: u64,
        mut hist: u64,
        mut state: u64,
        mut norm: u64,
        mut eps: f32,
        mut r: u64,
    ) -> Result<(), GpuError> {
        let mut count = m as u32;
        let mut qk = r + m as u64 * 4096 * 4;
        let mut v = qk + m as u64 * 4096 * 4;
        let mut g0 = ba;
        if stage >= 3 {
            self.enqueue_2d(
                self.kernels[K_CONV_ROWS],
                64,
                count,
                128,
                &mut args![raw, hist, conv, qk, count],
            )?;
            self.enqueue(
                self.kernels[K_CONV_COMMIT],
                64,
                128,
                &mut args![raw, hist, count],
            )?;
            self.launch_l2(qk, m * 32, eps)?;
        }
        if stage >= 4 {
            // `recur_rows_fast` trùng bit với `recur_rows` (test `recur_fast_matches_old_bits`).
            self.enqueue(
                self.kernels[K_RECUR_FAST],
                128,
                64,
                &mut args![state, qk, v, g0, r, count],
            )?;
            let mut z = raw + 32768;
            self.enqueue_2d(
                self.kernels[if self.silu_gate {
                    K_RMS_GATE_SILU
                } else {
                    K_RMS_GATE
                }],
                32,
                count,
                128,
                &mut args![r, z, norm, eps],
            )?;
        } else {
            for t in 0..m as u64 {
                let row = raw + t * 12288 * 4;
                let g = g0 + t * 256;
                let o = r + t * 4096 * 4;
                let (q, vt) = if stage >= 3 {
                    (qk + t * 16384, v + t * 16384)
                } else {
                    self.launch_dwconv(row, hist, conv, row, 8192, 4)?;
                    self.launch_silu(row, 8192)?;
                    self.launch_l2(row, 32, eps)?;
                    (row, row + 16384)
                };
                self.gdn_prepared(
                    state,
                    q,
                    q + 8192,
                    vt,
                    row + 32768,
                    g,
                    g + 128,
                    norm,
                    16,
                    32,
                    128,
                    eps,
                    o,
                )?;
            }
        }

        Ok(())
    }
}
