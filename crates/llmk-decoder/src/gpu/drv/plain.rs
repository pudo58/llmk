//! HC không trộn của model một luồng (`qwen35moe`): chỉ RMSNorm residual, inject bằng 0.
//! Gain của combine là `2·sigmoid(0) = 1`, nên combine trên card thành phép cộng residual.

use super::ops::*;
use super::{Device, GpuError, K_HCB_RMS};
use llmk_consts::decoder::gpu::drv::plain::{MIXED_AT, STEP_MAX};
use llmk_consts::decoder::gpu::kernel::K_PLAIN_STEP;

pub(crate) trait PlainOps {
    /// Như `hc_res` với `hc = 1` và không trộn: `mixed = RMSNorm(residual) · norm` vào `hcb`,
    /// inject 0. Trả con trỏ `mixed`; `mix_read` và `hc_inject` đọc như sau `hc_res`. Không đợi.
    fn plain_res(
        &mut self,
        norm_dev: u64,
        hidden: usize,
        with_inject: bool,
        eps: f32,
    ) -> Result<u64, GpuError>;

    /// Như `hc_batch` với `hc = 1` và không trộn: token `t` (residual ở `res[t]`) ghi
    /// `RMSNorm · norm` vào `x_out + t * x_stride` và 0 vào `inj_out + t * inj_stride` (f32).
    /// Vùng inject được xoá trước, `x` ghi sau nên hai vùng xen kẽ vẫn đúng. Không đợi.
    fn plain_batch(
        &mut self,
        res: &[u64],
        norm_dev: u64,
        hidden: usize,
        eps: f32,
        out: (u64, usize, u64, usize),
    ) -> Result<(), GpuError>;
}

impl PlainOps for Device {
    fn plain_res(
        &mut self,
        norm_dev: u64,
        hidden: usize,
        with_inject: bool,
        eps: f32,
    ) -> Result<u64, GpuError> {
        if hidden == 0 || norm_dev == 0 || hidden.saturating_mul(4) > self.res_cap {
            return Err(GpuError::msg(llmk_env::tr!(
                "HC một luồng lệch kích thước",
                "single-stream HC size mismatch"
            )));
        }
        // Combine đang treo gộp vào bước chuẩn hoá nếu khớp hình dạng; không thì `bind` chạy nó trước.
        let fused = match self.comb_pending.get() {
            Some((_, _, _, h, total)) if h as usize == hidden && total as usize == hidden => {
                self.comb_pending.take()
            }
            _ => None,
        };
        self.bind()?;
        plain_hcb(self, hidden)?;
        let mixed = self.hcb + (MIXED_AT * 4) as u64;
        if self.hcb_zero != self.hcb {
            self.memset_zero(self.hcb, MIXED_AT * 4)?;
            self.hcb_zero = self.hcb;
        }
        match fused {
            // Gain là hằng 1 và chỉ có một nguồn: cộng và chuẩn hoá trong một lượt đọc.
            Some((src, 0, gain, _, _))
                if self.flow_one() == gain && hidden.is_multiple_of(256) && hidden <= STEP_MAX =>
            {
                let (mut psrc, mut pres, mut pw, mut pout) = (src, self.res, norm_dev, mixed);
                let (mut plen, mut peps) = (hidden as u32, eps);
                let mut args = args![psrc, pres, pw, pout, plen, peps];
                self.enqueue(self.kernels[K_PLAIN_STEP], 1, 256, &mut args)?
            }
            Some((src, extra, gain, _, _)) => {
                self.launch_comb_rms(src, extra, gain, norm_dev, mixed, hidden, 1, eps)?
            }
            None => self.launch_rms(self.res, norm_dev, mixed, hidden, 1, eps)?,
        }
        self.hc_shape = (MIXED_AT, 0, usize::from(with_inject), hidden);
        Ok(mixed)
    }

    fn plain_batch(
        &mut self,
        res: &[u64],
        norm_dev: u64,
        hidden: usize,
        eps: f32,
        (x_out, x_stride, inj_out, inj_stride): (u64, usize, u64, usize),
    ) -> Result<(), GpuError> {
        let n = res.len();
        if n == 0
            || hidden == 0
            || norm_dev == 0
            || x_stride < hidden
            || inj_stride == 0
            || u32::try_from(n.saturating_mul(x_stride.max(inj_stride))).is_err()
            || u32::try_from(n).map_or(true, |n| n > 65535)
        {
            return Err(GpuError::msg(llmk_env::tr!(
                "HC một luồng theo lô lệch kích thước",
                "batched single-stream HC size mismatch"
            )));
        }
        self.bind()?;
        // Như `hc_batch`: chỗ HC thường sẵn cho đường từng token đọc sau lô.
        plain_hcb(self, hidden)?;
        self.hc_shape = (MIXED_AT, 0, 1, hidden);
        let tab: Vec<u8> = res.iter().flat_map(|p| p.to_le_bytes()).collect();
        let buf = self.reserve_batch_tmp(tab.len())?;
        self.htod_bytes(buf, &tab)?;
        self.memset_zero(inj_out, n * inj_stride * 4)?;
        // `hcb_rms` với một luồng: hàng `t` ra `out + t * width`, ở đây `width = x_stride`.
        let mut ptab = buf;
        let mut pw = norm_dev;
        let mut pout = x_out;
        let mut plen = hidden as u32;
        let mut peps = eps;
        let mut pwidth = x_stride as u32;
        let mut args = args![ptab, pw, pout, plen, peps, pwidth];
        self.enqueue_2d(self.kernels[K_HCB_RMS], 1, n as u32, 256, &mut args)
    }
}

/// Cấp `hcb` đủ `[inject | đệm | mixed]` của một luồng.
fn plain_hcb(dev: &mut Device, hidden: usize) -> Result<(), GpuError> {
    let need = (MIXED_AT + hidden).saturating_mul(4);
    if need > dev.hcb_cap {
        let old = dev.hcb;
        dev.hcb = 0;
        dev.hcb_cap = 0;
        dev.hcb_zero = 0;
        dev.free_ptr(old);
        dev.hcb = dev.alloc(need)?;
        dev.hcb_cap = need;
    }
    Ok(())
}
