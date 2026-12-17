//! PLE lớp 1 của prefill theo lô trên card (`ple.ptx`): cổng, norm, conv + SiLU, vá ca khó.
//! Phép tính và thứ tự cộng như `exp/ple.rs`; xem `gen_ple.py`.

use std::ffi::c_void;

use super::{Device, GpuError};
use llmk_consts::decoder::gpu::kernel::{K_PLE_CONV, K_PLE_FIX, K_PLE_GATE, K_PLE_NORM};

/// Con trỏ device và kích thước của một đoạn PLE.
#[derive(Clone, Copy)]
pub(crate) struct PleLaunch {
    /// Key `[m, hc * hidden]`; sau `ple_norm` là `gated` cùng chỗ.
    pub keys: u64,
    /// Value `[m, hidden]`.
    pub values: u64,
    /// Residual của token đầu đoạn, `[m, hc * hidden]` liền nhau.
    pub res: u64,
    /// Vòng `normed` `[hist + m, hc * hidden]`: `hist` hàng trước đoạn rồi tới hàng của đoạn.
    pub ring: u64,
    /// Cổng `[m * hc]`.
    pub gate: u64,
    /// Danh sách khó: số ca (u32) ở byte 0, chỉ số từ byte 16, giá trị sau `cap` chỉ số.
    pub hard: u64,
    pub norm_key: u64,
    pub norm_query: u64,
    pub norm_conv: u64,
    /// Trọng số conv `[kern * width]`, phần tử `k + kern * c`.
    pub conv: u64,
    pub m: u32,
    pub hc: u32,
    pub hidden: u32,
    pub kern: u32,
    pub dil: u32,
    pub hist: u32,
    pub cap: u32,
    pub eps: f32,
    pub scale: f32,
}

impl PleLaunch {
    fn width(&self) -> u32 {
        self.hc * self.hidden
    }
}

fn arg<T>(v: &mut T) -> *mut c_void {
    std::ptr::addr_of_mut!(*v).cast()
}

/// Lệnh PLE trên compute stream.
pub(crate) trait PleOps {
    /// Cổng từng (token, luồng HC); ca khó ghi vào `hard` (đã đặt 0 trước).
    fn ple_gate(&self, l: &PleLaunch) -> Result<(), GpuError>;

    /// `gated` (ghi đè `keys`) và hàng `normed` của đoạn trong vòng.
    fn ple_norm(&self, l: &PleLaunch) -> Result<(), GpuError>;

    /// Conv nhân quả, SiLU, cộng vào residual; ca khó ghi vào `hard` và bỏ qua.
    fn ple_conv(&self, l: &PleLaunch) -> Result<(), GpuError>;

    /// Cộng `n` ca khó của `ple_conv` với SiLU host đã ghi vào phần giá trị của `hard`.
    fn ple_fix(&self, l: &PleLaunch, n: u32) -> Result<(), GpuError>;

    /// Đợi compute stream rồi chép `dst.len()` byte từ `src` về host.
    fn ple_read(&self, src: u64, dst: &mut [u8]) -> Result<(), GpuError>;
}

impl PleOps for Device {
    fn ple_gate(&self, l: &PleLaunch) -> Result<(), GpuError> {
        self.bind()?;
        let (mut k, mut r, mut wk, mut wq, mut g, mut h) =
            (l.keys, l.res, l.norm_key, l.norm_query, l.gate, l.hard);
        let (mut m, mut hc, mut hid, mut eps, mut sc, mut cap) =
            (l.m, l.hc, l.hidden, l.eps, l.scale, l.cap);
        let mut args = [
            arg(&mut k),
            arg(&mut r),
            arg(&mut wk),
            arg(&mut wq),
            arg(&mut g),
            arg(&mut h),
            arg(&mut m),
            arg(&mut hc),
            arg(&mut hid),
            arg(&mut eps),
            arg(&mut sc),
            arg(&mut cap),
        ];
        let grid = (l.m * l.hc).div_ceil(128);
        self.enqueue(self.kernels[K_PLE_GATE], grid, 128, &mut args)
    }

    fn ple_norm(&self, l: &PleLaunch) -> Result<(), GpuError> {
        self.bind()?;
        let rows = u64::from(l.hist) * u64::from(l.width()) * 4;
        let (mut v, mut g, mut wc, mut out, mut n) =
            (l.values, l.gate, l.norm_conv, l.keys, l.ring + rows);
        let (mut m, mut hc, mut hid, mut eps) = (l.m, l.hc, l.hidden, l.eps);
        let mut args = [
            arg(&mut v),
            arg(&mut g),
            arg(&mut wc),
            arg(&mut out),
            arg(&mut n),
            arg(&mut m),
            arg(&mut hc),
            arg(&mut hid),
            arg(&mut eps),
        ];
        let grid = (l.m * l.hc).div_ceil(128);
        self.enqueue(self.kernels[K_PLE_NORM], grid, 128, &mut args)
    }

    fn ple_conv(&self, l: &PleLaunch) -> Result<(), GpuError> {
        self.bind()?;
        let (mut n, mut w, mut g, mut res, mut h) = (l.ring, l.conv, l.keys, l.res, l.hard);
        let (mut m, mut width, mut kern, mut dil, mut hist, mut cap) =
            (l.m, l.width(), l.kern, l.dil, l.hist, l.cap);
        let mut args = [
            arg(&mut n),
            arg(&mut w),
            arg(&mut g),
            arg(&mut res),
            arg(&mut h),
            arg(&mut m),
            arg(&mut width),
            arg(&mut kern),
            arg(&mut dil),
            arg(&mut hist),
            arg(&mut cap),
        ];
        let grid = (l.m * l.width()).div_ceil(128);
        self.enqueue(self.kernels[K_PLE_CONV], grid, 128, &mut args)
    }

    fn ple_fix(&self, l: &PleLaunch, n: u32) -> Result<(), GpuError> {
        self.bind()?;
        let (mut g, mut res, mut h, mut count, mut cap) = (l.keys, l.res, l.hard, n, l.cap);
        let mut args = [
            arg(&mut g),
            arg(&mut res),
            arg(&mut h),
            arg(&mut count),
            arg(&mut cap),
        ];
        self.enqueue(self.kernels[K_PLE_FIX], n.div_ceil(128), 128, &mut args)
    }

    fn ple_read(&self, src: u64, dst: &mut [u8]) -> Result<(), GpuError> {
        self.bind()?;
        self.stream_sync()?;
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: dst đủ dài; src là bộ nhớ device của context này, compute stream đã xong.
        self.check(unsafe { (self.api.dtoh)(dst.as_mut_ptr().cast(), src, dst.len()) })
    }
}
