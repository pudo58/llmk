//! GPU: ghim resident một lần, expert LRU sau router, bảng n-gram ở lại RAM.
//!
//! Ma trận f32 giữ nguyên bit. Q4_K và Q6_K giữ byte lượng tử, nhân bằng công thức
//! rút gọn `(d·s)·Σqx − (dmin·m)·Σx` ngay trên card. Expert không giải ra f16.
//! Không nạp lại phần đã nằm trên card. Không đoán expert trước router.

mod pack;

mod fp4_api;
mod moe_api;
mod ram_api;
pub(crate) use fp4_api::*;
pub(crate) use moe_api::*;
pub(crate) use ram_api::*;
mod dense_api;
pub(crate) use dense_api::*;
mod dev_api;
pub use dev_api::*;
mod ple_api;
pub(crate) use ple_api::*;
mod flow_api;
pub(crate) use flow_api::*;
mod layout;
pub use layout::kv_step_of;
pub(crate) use layout::*;
mod weight_plan;
pub(crate) use weight_plan::*;

#[cfg(any(windows, target_os = "linux"))]
mod drv;
#[cfg(any(windows, target_os = "linux"))]
mod rt;
#[cfg(any(windows, target_os = "linux"))]
pub(crate) use rt::{lm_plan, try_greedy, try_greedy_many, try_leaders};

mod owner;
pub(crate) use owner::Owner;

pub(crate) use llmk_consts::decoder::gpu::{
    ATTN_MAX_POS, DENSE_DELTA_SHAPE, GROUP_MAX, GROUP_ROWS, JOIN_SUFFIXES, MIN_ARCH, RESERVE,
};
use llmk_core::{
    ExpertKey, ExpertMode, GgmlType, GgufIndex, MemoryNeed, TensorClass, TensorInfo, block_layer,
    decide,
};
use llmk_cpu::{GemvDType, GemvError, gemv};

/// Loại lỗi GPU có cấu trúc, để test và caller không phải so chuỗi thông báo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GpuErrorKind {
    /// Máy không chạy được CUDA: thiếu `nvcuda.dll`, thiếu hàm driver, `cuInit` lỗi hoặc không có GPU.
    Unavailable,
    /// Chưa gửi HC. Chỉ vùng tạm mở rộng này có thể thay bằng vùng FP32 nhỏ hơn.
    #[cfg(any(windows, target_os = "linux"))]
    HcMmaOom,
    /// Lỗi driver CUDA hoặc lỗi kiểm tra kích thước của runtime.
    Other,
}

#[derive(Debug)]
pub(crate) struct GpuError {
    pub kind: GpuErrorKind,
    pub code: i32,
    pub msg: String,
}

impl GpuError {
    fn msg(text: impl Into<String>) -> Self {
        Self::cuda(0, text)
    }

    fn cuda(code: i32, text: impl Into<String>) -> Self {
        Self {
            kind: GpuErrorKind::Other,
            code,
            msg: text.into(),
        }
    }

    fn unavailable(code: i32, text: impl Into<String>) -> Self {
        Self {
            kind: GpuErrorKind::Unavailable,
            code,
            msg: text.into(),
        }
    }

    /// Máy không có CUDA dùng được (test GPU tự bỏ qua thay vì panic).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_unavailable(&self) -> bool {
        self.kind == GpuErrorKind::Unavailable
    }
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

pub struct VramReport {
    pub name: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub pinned_bytes: u64,
    pub expert_slot_bytes: u64,
    pub mode: ExpertMode,
    pub slots: u64,
    pub shortfall_bytes: u64,
    pub expert_shortfall_bytes: u64,
    /// Bảng n-gram không lên device.
    pub ngram_cache_bytes: u64,
    /// Kiến trúc card như `sm_XY`; `None` khi driver không báo.
    pub arch: Option<u32>,
    /// Byte K/V trên card của mỗi vị trí, 0 khi model có expert nhường chỗ được.
    pub kv_row: u64,
    /// Byte bản phác LM head của model FFN thường (`rt::sketch`), 0 khi không dựng được.
    pub sketch_bytes: u64,
    /// Card không chứa hết model FFN thường.
    pub split: Option<Split>,
}

/// Phần của model FFN thường nằm trên card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    /// Số lớp có attention trên card, và số lớp có FFN trên card.
    pub home: [usize; 2],
    pub layers: usize,
    pub bytes: u64,
}

impl VramReport {
    /// Số token ngữ cảnh card chứa được cùng model FFN thường. Vượt quá thì Windows đẩy VRAM sang RAM
    /// và chậm đi hàng chục lần.
    /// `None` khi model chia lớp với CPU: K/V dài ra thì card giữ ít lớp đi.
    pub fn context_limit(&self) -> Option<u32> {
        if self.split.is_some() {
            return None;
        }
        // Vùng tạm của lô prefill và của trọng số FP16 đang giải.
        const WORK: u64 = 1 << 30;
        let room = self
            .free_bytes
            .saturating_sub(self.pinned_bytes + self.sketch_bytes + RESERVE + WORK);
        let rows = room.checked_div(self.kv_row)? / 256 * 256;
        Some(u32::try_from(rows).unwrap_or(u32::MAX))
    }

    /// Byte trọng số nằm trên card.
    pub fn on_card_bytes(&self) -> u64 {
        self.split.map_or(self.pinned_bytes, |split| split.bytes)
    }

    pub fn pinned_fits(&self) -> bool {
        self.shortfall_bytes == 0
    }

    /// Lý do card này không chạy được model. `None` là chạy được, kể cả khi không giữ hết expert.
    pub fn refusal(&self) -> Option<String> {
        let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
        if let Some(arch) = self.arch.filter(|arch| *arch < MIN_ARCH) {
            return Some(llmk_env::text!(
                "{} đời cũ (sm_{arch}), llmk cần từ RTX 30xx (sm_{MIN_ARCH})",
                "{} is an older generation (sm_{arch}), llmk needs RTX 30xx or newer (sm_{MIN_ARCH})",
                self.name
            ));
        }
        (!self.pinned_fits() && self.split.is_none()).then(|| {
            llmk_env::text!(
                "{} còn trống {:.2} GiB VRAM, model cần hơn {:.2} GiB",
                "{} has {:.2} GiB of VRAM free, the model needs more than {:.2} GiB",
                self.name,
                gib(self.free_bytes),
                gib(self.pinned_bytes + RESERVE)
            )
        })
    }
}

pub fn vram_report(index: &GgufIndex) -> Result<VramReport, String> {
    let (name, free, total, arch) = probe_device()?;
    let layout = vram_layout(index)?;
    let mut report = report_from(name, free, total, &layout);
    report.arch = arch;
    report.kv_row = crate::exp::dense_kv_row(index);
    if report.kv_row > 0 {
        report.sketch_bytes = layout::sketch_bytes(index);
    }
    if let Some(plan) = layer_plan(index)?
        && !(report.pinned_fits() && plan.whole(free))
        && let Some(home) = plan.home(free)
    {
        report.split = Some(Split {
            home,
            layers: plan.layers.len(),
            bytes: plan.bytes(home),
        });
    }
    Ok(report)
}

/// D6: thông tin nhận diện card, dùng làm khoá cấu hình của `llmk tune`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuIdentity {
    pub name: String,
    pub total_bytes: u64,
    /// Phiên bản driver theo NVML, `unknown` khi không đọc được.
    pub driver: String,
}

pub fn gpu_identity() -> Result<GpuIdentity, String> {
    let (name, _, total_bytes, _) = probe_device()?;
    #[cfg(any(windows, target_os = "linux"))]
    let driver = drv::nvml_driver_version();
    #[cfg(not(any(windows, target_os = "linux")))]
    let driver: Option<String> = None;
    Ok(GpuIdentity {
        name,
        total_bytes,
        driver: driver.unwrap_or_else(|| "unknown".into()),
    })
}

pub(crate) struct ExpertJob<'a> {
    pub key: ExpertKey,
    pub blob: &'a [u8],
    pub part_lens: &'a [usize],
    pub types: [GemvDType; 3],
    pub hidden: usize,
    pub intermediate: usize,
}

pub(crate) struct ExpertHold {
    key: ExpertKey,
}

/// G2: chạy trên CPU khi đang giữ runtime GPU. Không được gọi CUDA từ đây.
pub(crate) type PickBlocks<'a> = &'a mut dyn FnMut(&[f32], &[f32]) -> Result<Vec<u32>, String>;

/// L11: attention decode trên card cho một lớp (xem `rt::try_attn_dev`).
pub(crate) struct AttnJob<'a> {
    /// q, k, v, khoá indexer: byte trọng số resident và số hàng.
    pub proj: [(&'a [u8], usize); 4],
    pub out: &'a [u8],
    pub hidden: usize,
    pub x_dev: u64,
    /// Rỗng khi model không chuẩn hoá q/k.
    pub q_norm: &'a [u8],
    pub k_norm: &'a [u8],
    /// Có khi lõi đi `attn_full.ptx`.
    pub full: Option<FullShape>,
    pub table: &'a [f32],
    pub slot: usize,
    /// Số lớp attention của model: nấc nới K/V tính theo K/V của mọi lớp.
    pub slots: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head: usize,
    pub eps: f32,
    /// KV cache trên host (mọi vị trí trước vị trí mới).
    pub k_cache: &'a [f32],
    pub v_cache: &'a [f32],
    pub kv_new: &'a mut [f32],
    pub inject: &'a mut [f32],
    /// Bước 3B: vị trí được indexer chọn (tăng dần, gồm vị trí mới); rỗng = mọi vị trí.
    pub sel: &'a [u32],
    pub direct: bool,
    pub index: Option<(&'a [u8], PickBlocks<'a>)>,
    /// Token chạy liền: K/V mới và `inject` không về host ở bước này.
    pub flow: bool,
    /// Chuỗi dài (`exp/long.rs`): K/V nằm trong vùng nhỏ của lớp, hàng mới ghi vào ô này. `index` trả ô thay
    /// vì vị trí.
    pub put: Option<usize>,
}

/// Attention của token tiếp sức, xem `Device::attn_relay`.
pub(crate) struct AttnRelayJob<'a> {
    pub proj: [(&'a [u8], usize); 4],
    pub out: &'a [u8],
    /// Query của indexer khi CPU phải chọn khối.
    pub pick: Option<&'a [u8]>,
    pub hidden: usize,
    pub x_dev: u64,
    pub q_norm: &'a [u8],
    pub k_norm: &'a [u8],
    pub table: &'a [f32],
    pub slot: usize,
    pub eps: f32,
    pub k_cache: &'a [f32],
    pub v_cache: &'a [f32],
    /// Xem `AttnJob::put`.
    pub put: Option<usize>,
}

pub(crate) struct DeltaJob<'a> {
    pub qkv: &'a [u8],
    pub qkv_rows: usize,
    pub beta: &'a [u8],
    pub beta_rows: usize,
    pub proj: &'a [u8],
    pub proj_rows: usize,
    pub x: &'a [f32],
    pub conv: &'a [f32],
    pub conv_k: usize,
    pub channels: usize,
    pub norm: &'a [f32],
    pub dt: &'a [f32],
    pub ssm_a: &'a [f32],
    pub n_qk: usize,
    pub n_v: usize,
    pub d: usize,
    pub eps: f32,
    pub slot: usize,
    pub slots: usize,
    pub y: &'a mut [f32],
    /// Khác 0: `x` đã nằm trên card ở địa chỉ này (bỏ qua `x`), kết quả ở lại card.
    pub x_dev: u64,
    /// Đọc kèm `inject` của HC ở lần đợi phase 1.
    pub inject: Option<&'a mut [f32]>,
    /// `conv` sống suốt model (địa chỉ không đổi): runtime ghim nó lên card một lần
    /// thay vì chép 128 KB mỗi lớp mỗi token. Slice tạm phải đặt `false`.
    pub stable: bool,
    /// Cổng gated RMSNorm `z * sigmoid(z)` (`qwen35moe`) thay vì `sigmoid(z)`.
    pub silu: bool,
}

pub(crate) struct GdnJob<'a> {
    pub slot: usize,
    pub slots: usize,
    pub n_qk: usize,
    pub d: usize,
    pub eps: f32,
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub z: &'a [f32],
    pub g: &'a [f32],
    pub beta: &'a [f32],
    pub norm: &'a [f32],
    pub out: &'a mut [f32],
}

pub(crate) struct HcResJob<'a> {
    pub norm_raw: &'a [u8],
    pub down: &'a [u8],
    pub up: &'a [u8],
    pub hc: usize,
    pub hidden: usize,
    pub rank: usize,
    pub with_inject: bool,
    pub eps: f32,
}

pub(crate) struct HcJob<'a> {
    pub residual: &'a [f32],
    /// Byte f32 little-endian của trọng số RMS, ghim lên card một lần theo con trỏ host.
    pub norm_raw: &'a [u8],
    pub down: &'a [u8],
    pub up: &'a [u8],
    pub hc: usize,
    pub hidden: usize,
    pub rank: usize,
    pub with_inject: bool,
    pub eps: f32,
    pub mixed: &'a mut [f32],
    pub inject: &'a mut [f32],
}

impl Drop for ExpertHold {
    fn drop(&mut self) {
        release_expert(self.key);
    }
}

pub(crate) fn gemv_or_cpu(
    ty: GemvDType,
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), GemvError> {
    if weight_on_device(weight, rows, cols, x, y)? {
        return Ok(());
    }
    gemv(ty, weight, rows, cols, x, y)
}

/// Giữ expert trên card đến hết SwiGLU. `_hold` phải sống đến sau GEMV.
pub(crate) fn hold_expert(job: ExpertJob<'_>) -> Result<Option<ExpertHold>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::hold_expert(job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = job;
        Ok(None)
    }
}

pub(crate) fn gpu_on() -> bool {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::gpu_is_on()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        false
    }
}

#[cfg(any(windows, target_os = "linux"))]
pub(crate) type SharedMats = (drv::DevMat, drv::DevMat, drv::DevMat);
#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) type SharedMats = ();

// Residual HC sống trên card (L1). Mỗi hàm chỉ có nghĩa khi `gpu_on()`; ngoài Windows
// `res_write` trả `false` nên forward không bao giờ vào đường này.

impl DenseBatch {
    pub fn new(n: usize, window: usize) -> Self {
        Self {
            on: (16..=32768).contains(&n),
            window: window.min(n).next_multiple_of(64),
            ptr: 0,
            span: None,
        }
    }
}

impl Drop for DenseBatch {
    fn drop(&mut self) {
        #[cfg(any(windows, target_os = "linux"))]
        if self.ptr != 0 {
            rt::free_dense(self.ptr);
        }
    }
}

#[cfg(test)]
mod tests;
