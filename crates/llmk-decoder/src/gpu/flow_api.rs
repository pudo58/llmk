//! Lối vào decode chạy liền (`LLMK_GPU_FLOW`), xem `rt/flow.rs`.

use super::*;

/// Phần nào của token chạy không đợi host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FlowMode {
    /// DeltaNet và attention.
    pub block: bool,
    /// MoE. Mọi expert router chọn phải đang trên card.
    pub moe: bool,
}

impl FlowMode {
    /// Mặc định DeltaNet và attention chạy liền trên mọi card, MoE chỉ khi card giữ đủ expert
    /// (`full`). `1` không bao giờ bật MoE; `2` bật MoE dù thiếu expert, chỉ để kiểm: expert trượt
    /// thì token báo lỗi.
    pub(crate) fn pick(level: Option<u8>, full: bool) -> Self {
        let (block, moe) = match level {
            Some(0) => (false, false),
            Some(1) => (true, false),
            Some(2) => (true, true),
            _ => (true, full),
        };
        Self { block, moe }
    }
}

/// Cổng `beta` của DeltaNet và gain của HC: `1 / (1 + e^-x)`, tách nhánh theo dấu để không tràn.
pub(crate) fn sigmoid_exact(x: f32) -> f32 {
    if x >= 0.0 {
        let z = exp32(-x);
        1.0 / (1.0 + z)
    } else {
        let z = exp32(x);
        z / (1.0 + z)
    }
}

/// Cổng `g` của DeltaNet trước khi nhân `a`.
pub(crate) fn softplus_exact(x: f32) -> f32 {
    if x > 20.0 { x } else { ln32(1.0 + exp32(x)) }
}

/// Windows: `expf` của UCRT bằng `exp` f64 làm tròn về f32 trên mọi f32 dùng tới, nên giữ
/// `x.exp()`. Nền khác: `expf` của glibc lệch 1 ulp ở khoảng 0,7% giá trị, nên tính như
/// `flow.ptx` (f64 rồi làm tròn) để token chạy liền trùng bit với đường đợi host.
#[cfg(windows)]
fn exp32(x: f32) -> f32 {
    x.exp()
}

#[cfg(not(windows))]
fn exp32(x: f32) -> f32 {
    f64::from(x).exp() as f32
}

/// Như `exp32`, cho `ln`.
#[cfg(windows)]
fn ln32(x: f32) -> f32 {
    x.ln()
}

#[cfg(not(windows))]
fn ln32(x: f32) -> f32 {
    f64::from(x).ln() as f32
}

/// 25 từ router mỗi lớp, và `(slot, K | V | khoá indexer)` của từng lớp attention.
pub(crate) type FlowRead = (Vec<[u32; 25]>, Vec<(usize, Vec<f32>)>);

macro_rules! on_card {
    ($card:expr, $other:expr) => {{
        #[cfg(any(windows, target_os = "linux"))]
        {
            $card
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            $other
        }
    }};
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn flow_begin(
    layers: usize,
    total: usize,
    kv_floats: usize,
) -> Result<FlowMode, GemvError> {
    on_card!(
        rt::flow_begin(layers, total, kv_floats),
        Ok(FlowMode::default())
    )
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn flow_delta(job: &DeltaJob<'_>) -> Result<Option<u64>, GemvError> {
    on_card!(rt::flow_delta(job), Ok(None))
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn flow_combine(src: u64, hidden: usize) -> Result<(), GemvError> {
    on_card!(rt::flow_combine(src, hidden), Ok(()))
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn flow_route(layer: Option<usize>) -> Result<(), GemvError> {
    on_card!(rt::flow_route(layer), Ok(()))
}

pub(crate) fn flow_close() -> Result<(), GemvError> {
    on_card!(rt::flow_close(), Ok(()))
}

pub(crate) fn flow_take() -> FlowRead {
    on_card!(rt::flow_take(), Default::default())
}

/// Số expert nên nạp thêm để card giữ đủ `total`; 0 khi card không chứa hết.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn card_missing(total: usize) -> usize {
    on_card!(rt::card_missing(total), 0)
}

#[test]
fn moe_flows_only_when_the_card_holds_every_expert() {
    let mode = |block, moe| FlowMode { block, moe };
    assert_eq!(FlowMode::pick(None, false), mode(true, false));
    assert_eq!(FlowMode::pick(None, true), mode(true, true));
    assert_eq!(FlowMode::pick(Some(0), true), mode(false, false));
    assert_eq!(FlowMode::pick(Some(1), false), mode(true, false));
    assert_eq!(FlowMode::pick(Some(1), true), mode(true, false));
    assert_eq!(FlowMode::pick(Some(2), false), mode(true, true));
}
