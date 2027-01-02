//! Lối vào prefill dense: tuỳ chọn lô, DeltaNet và attention theo lô trên card.

use super::*;

/// Số token mỗi đoạn GEMM của lô, trong khoảng 64–4096.
pub(crate) fn dense_window() -> usize {
    let window = llmk_env::GPU_DENSE_WINDOW.parse::<usize>();
    window.unwrap_or(512).clamp(64, 4096)
}

/// Workspace dùng chung cho các lớp, giải phóng trước khi làm nóng cache decode.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct DenseBatch {
    /// Lô đủ cỡ cho kernel dense và card còn chỗ cho vùng tạm.
    pub on: bool,
    pub window: usize,
    pub(super) ptr: u64,
    /// Attention nhìn cả prefix ngoài Qwen3-30B: vùng tạm cấp theo hình dạng này.
    pub(super) span: Option<FullShape>,
}

/// Hình dạng attention mà `attn_full.ptx` nhận: head 128 hoặc 64, nhìn cả prefix, không cổng.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FullShape {
    pub n_q: usize,
    pub n_kv: usize,
    pub head: usize,
    pub hidden: usize,
    /// RoPE xoay cặp chiều liền nhau (`llama`).
    pub pairs: bool,
    /// q, k, v cộng bias sau phép chiếu (`qwen2`), khi đó không có norm q/k.
    pub bias: bool,
    /// Mỗi hàng chỉ nhìn chừng này vị trí cuối, kể cả vị trí của nó; 0 là mọi vị trí.
    pub window: usize,
    /// `gpt-oss`: norm thứ hai là sink của từng head, rồi bias của phép chiếu ra (dành cho lô).
    pub sinks: bool,
}

impl FullShape {
    pub(crate) fn of(
        (n_q, n_kv, head): (usize, usize, usize),
        hidden: usize,
        pairs: bool,
        bias: bool,
    ) -> Option<Self> {
        use llmk_consts::decoder::gpu::drv::attn_full::{GROUP_MAX, HEADS};
        let fits = HEADS.contains(&head)
            && n_kv > 0
            && n_q > 0
            && n_q.is_multiple_of(n_kv)
            && n_q / n_kv <= GROUP_MAX
            && (n_q * head).is_multiple_of(256)
            && hidden > 0
            && hidden.is_multiple_of(256);
        fits.then_some(Self {
            n_q,
            n_kv,
            head,
            hidden,
            pairs,
            bias,
            window: 0,
            sinks: false,
        })
    }

    /// Như `of` cho `gpt-oss`: có sink, và hidden chỉ cần là bội của 64 (phép nhân đệm thêm cột 0).
    pub(crate) fn with_sinks(
        heads: (usize, usize, usize),
        hidden: usize,
        window: Option<usize>,
    ) -> Option<Self> {
        let shape = Self::of(heads, hidden.next_multiple_of(256), false, true)?;
        hidden.is_multiple_of(64).then_some(Self {
            hidden,
            window: window.unwrap_or(0),
            sinks: true,
            ..shape
        })
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct DenseAttention<'a> {
    pub weights: [&'a [u8]; 4],
    pub norms: [&'a [u8]; 2],
    pub slot: usize,
    /// Số lớp attention của model: nấc nới K/V tính theo K/V của mọi lớp.
    pub slots: usize,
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

/// Attention nhìn cả prefix của một lô `n` token (`attn_full.ptx`).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct FullAttention<'a> {
    /// q, k, v, output.
    pub weights: [&'a [u8]; 4],
    /// Norm q, k. Có `shape.bias`: phần đầu là bias của q, k, v nối liền, phần sau xem `shape.sinks`. Rỗng khi
    /// model không có cả hai.
    pub norms: [&'a [u8]; 2],
    pub slot: usize,
    /// Số lớp attention của model và số vị trí nên chừa: K/V của mọi lớp được cấp cùng lúc.
    pub slots: usize,
    pub room: usize,
    /// `[n, hidden]` vào và ra, trên card.
    pub x: u64,
    pub out: u64,
    pub n: usize,
    pub shape: FullShape,
    /// `[n, head / 2]` cặp `(sin, cos)`.
    pub table: &'a [f32],
    pub eps: f32,
    /// K, V của mọi vị trí trước lô.
    pub keys: &'a [f32],
    pub values: &'a [f32],
}

/// Xếp attention của cả lô lên card và lệnh đọc K/V mới (lấy bằng `attention_kv_take`). `false`: card
/// không nhận, chưa xếp gì.
pub(crate) fn attention_full(
    plan: &mut DenseBatch,
    job: &FullAttention<'_>,
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::attention_full(plan, job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (plan, job);
        Ok(false)
    }
}

/// Xem `rt::layers_grow`.
pub(crate) fn layers_grow(session: &llmk_core::Session) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::layers_grow(session)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = session;
        Ok(())
    }
}

/// Xem `rt::layer_enter`. `room`: (số vị trí K/V cần chỗ, số giá trị K của một vị trí).
pub(crate) fn layer_enter(
    session: &llmk_core::Session,
    layer: usize,
    room: (usize, usize),
) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::layer_enter(session, layer, room)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (session, layer, room);
        Ok(())
    }
}

/// Xem `rt::layer_leave`.
pub(crate) fn layer_leave(
    session: &llmk_core::Session,
    layer: usize,
    next: bool,
) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::layer_leave(session, layer, next)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (session, layer, next);
        Ok(())
    }
}

/// Đợi K, V mới của lớp attention vừa xếp rồi nối vào cuối `k` và `v`.
pub(crate) fn attention_kv_take(
    k: &mut Vec<f32>,
    v: &mut Vec<f32>,
    later: usize,
) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::attention_kv_take(k, v, later)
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
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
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
) -> Result<Option<u64>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::delta_tail(job, ba, qkv_pre)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (job, ba, qkv_pre);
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
