//! Lối vào decode chạy liền (`LLMK_GPU_FLOW`), xem `rt/flow.rs`.

use super::*;
use crate::exp::math::{exp32, ln32};

/// Phần nào của token chạy không đợi host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FlowMode {
    /// DeltaNet và attention.
    pub block: bool,
    /// MoE. Mọi expert router chọn phải đang trên card, trừ khi `relay`.
    pub moe: bool,
    /// Card giữ đủ expert: không tiếp sức được thì MoE vẫn chạy liền.
    pub full: bool,
    /// MoE chạy liền nhờ CPU tính expert trượt qua hộp thư (`RelayPort`) trong lúc card chạy.
    pub relay: bool,
}

impl FlowMode {
    /// Mặc định mọi khối chạy liền và có tiếp sức: CPU tính expert trượt và chọn khối cho attention,
    /// lệnh của token được phát lại bằng graph. Caller tắt `relay` khi model hay RAM không hợp; khi đó
    /// MoE chỉ chạy liền nếu card giữ đủ expert (`full`). `1` không bao giờ bật MoE; `2` bật MoE dù
    /// thiếu expert và không tiếp sức, chỉ để kiểm: expert trượt thì token báo lỗi.
    pub(crate) fn pick(level: Option<u8>, full: bool) -> Self {
        let (block, moe, relay) = match level {
            Some(0) => (false, false, false),
            Some(1) => (true, false, false),
            Some(2) => (true, true, false),
            _ => (true, true, true),
        };
        Self {
            block,
            moe,
            full,
            relay,
        }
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
    kv: (usize, usize, usize),
) -> Result<FlowMode, GemvError> {
    on_card!(
        rt::flow_begin(layers, total, kv_floats, kv),
        Ok(FlowMode::default())
    )
}

#[cfg(any(windows, target_os = "linux"))]
pub(crate) use super::drv::RelayPort;

/// Nền không có card: không bao giờ có hộp thư.
#[cfg(not(any(windows, target_os = "linux")))]
#[derive(Clone, Copy)]
pub(crate) enum RelayPort {}

#[cfg(not(any(windows, target_os = "linux")))]
impl RelayPort {
    pub(crate) fn wait(
        &self,
        _: usize,
        _: &std::sync::atomic::AtomicBool,
    ) -> Option<([u32; 25], &[f32])> {
        match *self {}
    }

    pub(crate) fn reply(&self, _: usize, _: &[f32]) {
        match *self {}
    }

    pub(crate) fn wait_pick(&self, _: usize, _: &std::sync::atomic::AtomicBool) -> Option<&[f32]> {
        match *self {}
    }

    pub(crate) fn reply_pick(&self, _: usize, _: usize, _: Vec<u32>) -> Result<(), String> {
        match *self {}
    }

    pub(crate) fn late(&self) -> bool {
        match *self {}
    }

    pub(crate) fn fill_box(&self, _: usize) -> Option<FillBox> {
        match *self {}
    }
}

#[cfg(any(windows, target_os = "linux"))]
pub(crate) use super::drv::{FillBox, KeyLanes, PackedRows, ScanBox, ScanRow};

/// Nền không có card: không bao giờ có chuỗi dài.
#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) type PackedRow<'a> = (&'a [i8], &'a [f32]);

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) struct PackedRows<'a> {
    pub count: usize,
    pub row: &'a (dyn Fn(usize) -> PackedRow<'a> + Sync),
}

#[cfg(not(any(windows, target_os = "linux")))]
#[derive(Clone, Copy)]
pub(crate) enum FillBox {}

#[cfg(not(any(windows, target_os = "linux")))]
impl FillBox {
    pub(crate) fn write<'a>(
        &self,
        _: &[(u32, u32)],
        _: impl Fn(usize) -> PackedRow<'a>,
    ) -> Result<(), String> {
        match *self {}
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) struct KeyLanes<'a> {
    pub count: usize,
    pub lane: &'a (dyn Fn(usize) -> (&'a [u8], &'a [f32]) + Sync),
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) struct ScanRow {
    pub packed: [[i32; 32]; 4],
    pub bias: [i32; 4],
    pub least: f32,
    pub blocks: u32,
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) struct Hit {
    pub score: f32,
    pub tag: u32,
}

#[cfg(not(any(windows, target_os = "linux")))]
#[derive(Clone, Copy)]
pub(crate) enum ScanBox {}

#[cfg(not(any(windows, target_os = "linux")))]
impl ScanBox {
    pub(crate) fn tile(&self, _: usize) -> Option<&[Hit]> {
        match *self {}
    }
}

/// Xem `rt::scan_start`.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn scan_start(keys: KeyLanes<'_>) -> Result<bool, GemvError> {
    on_card!(rt::scan_start(keys), Ok(false))
}

/// Xem `rt::scan_part`.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn scan_part(part: usize, rows: &[ScanRow]) -> Result<(), GemvError> {
    on_card!(
        rt::scan_part(part, rows),
        Err(GemvError::Device(
            llmk_env::tr!("nền này không có card", "this platform has no card").into()
        ))
    )
}

/// Xem `rt::scan_wait`.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn scan_wait(part: usize) -> Result<ScanBox, GemvError> {
    on_card!(
        rt::scan_wait(part),
        Err(GemvError::Device(
            llmk_env::tr!("nền này không có card", "this platform has no card").into()
        ))
    )
}

/// Xem `rt::long_ready`.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn long_ready(slots: usize, rows: usize) -> Result<Option<u64>, GemvError> {
    on_card!(rt::long_ready(slots, rows), Ok(None))
}

/// Xem `rt::long_load`.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn long_load(slot: usize, rows: PackedRows<'_>, more: usize) -> Result<(), GemvError> {
    on_card!(
        rt::long_load(slot, rows, more),
        Err(GemvError::Device(
            llmk_env::tr!("nền này không có card", "this platform has no card").into()
        ))
    )
}

/// Hộp chép thêm K/V của lớp attention `slot`.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn long_box(slot: usize) -> Option<FillBox> {
    on_card!(rt::long_box(slot), None)
}

/// Bật tiếp sức cho token vừa `flow_begin`. `None` khi card không nhận.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn relay_begin(layers: usize) -> Option<RelayPort> {
    on_card!(rt::relay_begin(layers), None)
}

/// Attention không đợi host. `None` khi trọng số không ở card: chưa xếp gì.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn attn_relay(job: &AttnRelayJob<'_>) -> Result<Option<u64>, GemvError> {
    on_card!(rt::attn_relay(job), Ok(None))
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn lot_begin(n: usize, shape: (usize, usize, usize)) -> Result<Option<u64>, GemvError> {
    on_card!(rt::lot_begin(n, shape), Ok(None))
}

macro_rules! lot_api {
    ($($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),*) -> $out:ty;)*) => {$(
        $(#[$doc])*
        #[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
        pub(crate) fn $name($($arg: $ty),*) -> Result<$out, GemvError> {
            on_card!(
                rt::$name($($arg),*),
                Err(GemvError::Device(llmk_env::tr!("nền này không có card", "this platform has no card").into()))
            )
        }
    )*};
}

// Các bước của lô tiếp sức, xem `rt/lot.rs`. Chỉ gọi sau `lot_begin` thành công.
lot_api! {
    fn lot_x() -> u64;
    fn lot_hc(job: &HcResJob<'_>) -> ();
    fn lot_delta(job: &DeltaJob<'_>, n: usize) -> ();
    fn lot_attn(job: &AttnRelayJob<'_>, tables: &[Vec<f32>], slots: usize) -> ();
    fn lot_moe(router: &[u8], layer: usize, hidden: usize, shared: SharedMats, sgate: &[f32], types: [GemvDType; 3]) -> ();
    fn lot_read(out: &mut [f32]) -> ();
}

/// Hết phần xếp lệnh và ghi sổ của token tiếp sức.
pub(crate) fn relay_end() {
    on_card!(rt::relay_end(), ())
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn flow_delta(job: &DeltaJob<'_>) -> Result<Option<u64>, GemvError> {
    on_card!(rt::flow_delta(job), Ok(None))
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn flow_combine(
    src: u64,
    extra: Option<&[f32]>,
    hidden: usize,
) -> Result<(), GemvError> {
    on_card!(rt::flow_combine(src, extra, hidden), Ok(()))
}

#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn flow_route(layer: Option<usize>) -> Result<(), GemvError> {
    on_card!(rt::flow_route(layer), Ok(()))
}

pub(crate) fn mix_ahead(mixed: &mut [f32]) -> Result<(), GemvError> {
    on_card!(
        rt::mix_ahead(mixed),
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows hoặc Linux", "GPU needs Windows or Linux").into()
        ))
    )
}

/// Giao ngay cho card các lệnh đã xếp của token, không đợi.
pub(crate) fn flow_push() -> Result<(), GemvError> {
    on_card!(rt::flow_push(), Ok(()))
}

pub(crate) fn flow_close() -> Result<(), GemvError> {
    on_card!(rt::flow_close(), Ok(()))
}

pub(crate) fn flow_take() -> FlowRead {
    on_card!(rt::flow_take(), Default::default())
}

/// Card đang giữ ít nhất `total` expert.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn card_holds(total: usize) -> bool {
    on_card!(rt::card_holds(total), false)
}

/// Card đủ chỗ giữ cả `total` expert, nên `fill_card` nạp đủ chúng.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn card_fits(total: usize) -> bool {
    on_card!(rt::card_fits(total), false)
}

/// Số expert nên nạp thêm để card giữ đủ `total`; 0 khi card không chứa hết.
#[cfg_attr(not(any(windows, target_os = "linux")), allow(unused_variables))]
pub(crate) fn card_missing(total: usize) -> usize {
    on_card!(rt::card_missing(total), 0)
}

#[test]
fn moe_relays_on_every_card_unless_told_otherwise() {
    let mode = |block, moe, relay, full| FlowMode {
        block,
        moe,
        full,
        relay,
    };
    for full in [false, true] {
        assert_eq!(FlowMode::pick(None, full), mode(true, true, true, full));
        assert_eq!(
            FlowMode::pick(Some(0), full),
            mode(false, false, false, full)
        );
        assert_eq!(
            FlowMode::pick(Some(1), full),
            mode(true, false, false, full)
        );
        assert_eq!(FlowMode::pick(Some(2), full), mode(true, true, false, full));
    }
}
