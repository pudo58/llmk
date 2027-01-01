//! PLE lớp 1 của prefill theo lô trên card (xem `rt/ple.rs`, `gen_ple.py`).

#[cfg(any(windows, target_os = "linux"))]
use super::rt;
use llmk_cpu::GemvError;

/// Mô tả lô PLE phía host: ma trận key/value resident, norm, conv và lịch sử conv.
pub(crate) struct PleSpec<'a> {
    pub key_w: &'a [u8],
    pub value_w: &'a [u8],
    /// Độ dài vector PLE của một token.
    pub cols: usize,
    pub hc: usize,
    pub hidden: usize,
    pub eps: f32,
    pub kern: usize,
    pub dil: usize,
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    pub conv: &'a [f32],
    /// Lịch sử conv trước lô, `(kern - 1) * dil` hàng.
    pub init: &'a [f32],
    /// Residual liền nhau `[n, hc * hidden]` của cả lô trên card.
    pub base: u64,
    pub n: usize,
    /// Số token lớn nhất của một đoạn.
    pub part_max: usize,
}

/// Lô PLE đang tính trên card. Residual của lô được sửa tại chỗ trên card.
pub(crate) struct PleDev {
    #[cfg(any(windows, target_os = "linux"))]
    bufs: rt::PleBufs,
}

/// `None` khi không chạy được trên card: caller tính trên CPU như cũ.
pub(crate) fn ple_dev_begin(spec: &PleSpec<'_>) -> Result<Option<PleDev>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        Ok(rt::ple_begin(spec)?.map(|bufs| PleDev { bufs }))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = spec;
        Ok(None)
    }
}

impl PleDev {
    /// PLE của `m` token kế tiếp (`xs` là `[m, cols]`), cộng vào residual trên card. `sigmoid`
    /// và `silu` là hàm CPU cho các ca `exp` mà card không tính trùng bit được.
    pub(crate) fn part(
        &mut self,
        xs: &[f32],
        m: usize,
        sigmoid: fn(f32) -> f32,
        silu: fn(f32) -> f32,
    ) -> Result<(), GemvError> {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.bufs.part(xs, m, sigmoid, silu)
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = (xs, m, sigmoid, silu);
            Err(GemvError::Device(
                llmk_env::tr!("không có GPU", "no GPU").into(),
            ))
        }
    }

    /// Lịch sử conv mới (`hist` hàng normed cuối) và thả vùng device.
    pub(crate) fn finish(self) -> Result<Vec<f32>, GemvError> {
        #[cfg(any(windows, target_os = "linux"))]
        {
            self.bufs.finish()
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            Err(GemvError::Device(
                llmk_env::tr!("không có GPU", "no GPU").into(),
            ))
        }
    }
}
