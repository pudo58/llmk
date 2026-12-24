//! Lối vào prefill dense: tuỳ chọn lô, DeltaNet và attention theo lô trên card.

use super::*;

/// Mức prefill dense: `0` tắt, còn lại là `7` (DeltaNet, attention, shared expert MMA và
/// activation MoE gọn trên card).
pub(crate) fn dense_stage() -> u8 {
    static STAGE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| match llmk_env::GPU_DENSE_STAGE.parse::<u8>() {
        Some(0) => 0,
        _ => 7,
    })
}

/// Workspace dùng chung cho các lớp, giải phóng trước khi làm nóng cache decode.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct DenseBatch {
    pub stage: u8,
    pub window: usize,
    pub(super) ptr: u64,
}

pub(crate) struct DenseOptions {
    pub stage: u8,
    pub window: usize,
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct DenseAttention<'a> {
    pub weights: [&'a [u8]; 4],
    pub norms: [&'a [u8]; 2],
    pub slot: usize,
    pub x: u64,
    pub out: u64,
    pub table: &'a [f32],
    pub eps: f32,
    pub selected: &'a [Vec<u32>],
    pub keys: &'a [f32],
    pub values: &'a [f32],
    /// K/V cũ đã được `long_load` đưa lên card, `keys` và `values` để trống.
    pub long: bool,
    /// Lần gọi đầu của lớp: kiểm trọng số, cấp KV và bung trọng số chiếu.
    pub fresh: bool,
    /// Hàng bắt đầu, bội số cỡ tile (lấy từ kết quả lần gọi trước).
    pub from: usize,
    /// Chỉ xếp các tile kết thúc trước `upto`; `upto == n` xếp hết, xếp lệnh đọc KV mới về host
    /// (lấy bằng `attention_kv_take`) và chốt độ dài KV trên card.
    pub upto: usize,
}

/// Xếp attention của các hàng `[from, upto)` lên card. `Some(r)`: đã xếp xong hàng `< r`;
/// `None`: trọng số không ở card (chỉ khi `fresh`).
pub(crate) fn attention_dense(
    plan: &mut DenseBatch,
    job: &mut DenseAttention<'_>,
) -> Result<Option<usize>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::attention_dense(plan, job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (plan, job);
        Ok(None)
    }
}

/// Đợi K, V mới của lớp attention vừa xếp rồi nối vào cuối `k` và `v`.
pub(crate) fn attention_kv_take(k: &mut Vec<f32>, v: &mut Vec<f32>) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::attention_kv_take(k, v)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (k, v);
        Ok(())
    }
}

/// Residual đầu của cả lô: `embeds[t]` (`hidden` f32) lặp `hc` lần ở hàng `t` của `dst`. Chỉ
/// chép embedding qua PCIe một lần (vào `tmp`, `[n, hidden]`), card tự lặp.
pub(crate) fn residual_start(
    dst: u64,
    tmp: u64,
    embeds: &[Vec<f32>],
    hc: usize,
) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::residual_start(dst, tmp, embeds, hc)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (dst, tmp, embeds, hc);
        Err(GemvError::Device("GPU cần Windows".into()))
    }
}

pub(crate) fn delta_dense(
    plan: &mut DenseBatch,
    job: &DeltaJob<'_>,
    n: usize,
    bab: u64,
    host: &mut [f32],
    out: u64,
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::delta_dense(plan, job, n, bab, host, out)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (plan, job, n, bab, host, out);
        Ok(false)
    }
}

pub(crate) fn delta_ready(job: &DeltaJob<'_>) -> bool {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::delta_ready(job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = job;
        false
    }
}

pub(crate) fn delta_ba(job: &DeltaJob<'_>, out: u64) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::delta_ba(job, out)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (job, out);
        Ok(false)
    }
}

pub(crate) fn delta_tail(
    job: &DeltaJob<'_>,
    ba: &[f32],
    qkv_pre: u64,
    o_out: u64,
) -> Result<Option<u64>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::delta_tail(job, ba, qkv_pre, o_out)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (job, ba, qkv_pre, o_out);
        Ok(None)
    }
}

pub(crate) fn delta_tails(
    job: &DeltaJob<'_>,
    ba: &[f32],
    n: usize,
    qkv_pre: u64,
    o_out: u64,
    save: bool,
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::delta_tails(job, ba, n, qkv_pre, o_out, save)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (job, ba, n, qkv_pre, o_out, save);
        Ok(false)
    }
}

pub(crate) fn delta_proj_ready(job: &DeltaJob<'_>) -> bool {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::delta_proj_ready(job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = job;
        false
    }
}

pub(crate) fn delta_proj(job: &DeltaJob<'_>, n: usize, o: u64, ys: u64) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::delta_proj(job, n, o, ys)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (job, n, o, ys);
        Ok(false)
    }
}

pub(crate) fn delta_pre(
    job: &DeltaJob<'_>,
    n: usize,
    ba_out: u64,
    qkv_out: u64,
    host: &mut [f32],
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::delta_pre(job, n, ba_out, qkv_out, host)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (job, n, ba_out, qkv_out, host);
        Ok(false)
    }
}
