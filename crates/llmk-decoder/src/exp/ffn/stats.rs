//! Bộ đếm profile MoE, chính sách nhận expert (ghost) và cỡ nhóm expert.

use super::*;

/// MoE với `x` đã nằm trên card: router trên card, một lần đợi đọc logits, `x` và
/// `inject`; expert trúng cache cùng shared xếp lên card, expert trượt tính trên CPU
/// cùng lúc. Không đợi kết quả: caller cộng thẳng vào residual trên card.
/// Thời gian các pha MoE trên đường GPU (µs, cộng dồn tới lần `moe_note` kế):
/// router+đợi, chọn+giữ expert, xếp kernel, expert CPU, chép expert mới.
pub(super) static MOE_US: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Số expert chạy CPU (trượt thật) và số expert chép lên card, cộng dồn tới `moe_note`.
pub(super) static MOE_N: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// D4: bộ đếm MoE theo lớp khi `LLMK_PROFILE=1`, cộng dồn tới `moe_layers_take`:
/// lượt chọn trúng card, expert tính trên CPU, expert chép lên card, µs CPU tính, µs chép.
pub(super) static MOE_LAYER: [[std::sync::atomic::AtomicU64; 5]; MOE_LAYER_MAX] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; MOE_LAYER_MAX];

pub(super) fn layer_stats() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PROFILE.on())
}

pub(super) fn layer_add(layer: usize, field: usize, value: u64) {
    if let Some(row) = MOE_LAYER.get(layer) {
        row[field].fetch_add(value, std::sync::atomic::Ordering::Relaxed);
    }
}

/// D4: lấy rồi đặt lại bộ đếm theo lớp của `layers` lớp đầu.
pub(crate) fn moe_layers_take(layers: usize) -> Vec<[u64; 5]> {
    MOE_LAYER
        .iter()
        .take(layers)
        .map(|row| std::array::from_fn(|i| row[i].swap(0, std::sync::atomic::Ordering::Relaxed)))
        .collect()
}

/// Lịch sử trượt chỉ thuộc chuỗi đang chạy, độc lập với các slot expert đã nạp.
#[derive(Default)]
pub(crate) struct Admission {
    pub(super) clock: u64,
    pub(super) ghosts: std::collections::HashMap<ExpertKey, u64>,
}

/// Cửa sổ (token) của bộ lọc nhận: expert trượt chỉ được chép lên card nếu đã trượt một
/// lần trong `LLMK_GPU_ADMIT` token gần nhất. 0 = nhận mọi expert trượt (như trước).
pub(super) fn admit_window() -> u64 {
    static WINDOW: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *WINDOW.get_or_init(|| llmk_env::GPU_ADMIT.parse().unwrap_or(ADMIT_DEFAULT))
}

/// `try_admit`: có nhận `key` không (xoá khỏi danh sách ma khi nhận). Không thử thì chỉ ghi.
pub(super) fn ghost(
    admission: &mut Admission,
    key: ExpertKey,
    window: u64,
    try_admit: bool,
) -> bool {
    let now = admission.clock;
    let map = &mut admission.ghosts;
    let recent = map
        .get(&key)
        .is_some_and(|&seen| now.saturating_sub(seen) <= window);
    if try_admit && recent {
        map.remove(&key);
        return true;
    }
    map.insert(key, now);
    if map.len() > 1 << 16 {
        map.retain(|_, seen| now.saturating_sub(*seen) <= window);
    }
    false
}

pub(super) fn moe_tick(phase: usize, since: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    MOE_US[phase].fetch_add(
        now.duration_since(*since).as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    *since = now;
}

/// `moe_wait_ms=.. moe_route_ms=.. moe_enq_ms=.. moe_cpu_ms=.. moe_ins_ms=..`, rồi đặt lại.
pub fn moe_note() -> String {
    let take = |i: usize| MOE_US[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
    let count = |i: usize| MOE_N[i].swap(0, std::sync::atomic::Ordering::Relaxed);
    format!(
        "moe_wait_ms={:.1} moe_route_ms={:.1} moe_enq_ms={:.1} moe_cpu_ms={:.1} moe_ins_ms={:.1} moe_cpu_n={} moe_ins_n={}",
        take(0),
        take(1),
        take(2),
        take(3),
        take(4),
        count(0),
        count(1)
    )
}

/// Bước 2: thời gian (µs) vòng chép expert trượt lên card của prefill theo lô, gồm cả lúc đợi
/// luồng đọc SSD đưa expert tới (`pcie_upload_ms`).
pub(super) static PCIE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `LLMK_PROFILE`: thời gian (µs) bốn pha của vòng chồng (mục 5): giữ expert nguội, xếp lô
/// nguội, giữ expert nóng, xếp GEMM expert nóng. Cho biết host bị chặn ở đâu trong vòng chép.
pub(super) static OVERLAP_US: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// R8: đường chồng đã qua `expert_room` mà vẫn có expert không giữ được trên card (VRAM đổi
/// sau lần hỏi): `[số expert, số lớp]`. Khác 0 thì tập expert chạy GPU có thể lệch đường cũ.
pub(super) static OVERLAP_SHORT: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// R11: nhóm expert nóng đã xếp theo cỡ 1/2/3, expert nóng chạy đường cũ khi đường nhóm bật
/// (quá `GROUP_ROWS` hàng), lớp không dùng được đường nhóm (vùng tạm thiếu, cỡ khác).
pub(super) static GROUP_N: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub(crate) fn group_note() -> String {
    let n: [u64; 5] = std::array::from_fn(|i| GROUP_N[i].swap(0, Ordering::Relaxed));
    format!(
        "group_1={} group_2={} group_3={} group_legacy_n={} group_skip={}",
        n[0], n[1], n[2], n[3], n[4]
    )
}

/// R11: `LLMK_GPU_MOE_GROUP` số expert nóng tối đa mỗi nhóm (2..=3); `0`/`1` tắt.
pub(super) fn moe_group_size() -> usize {
    use std::sync::OnceLock;
    static SIZE: OnceLock<usize> = OnceLock::new();
    *SIZE.get_or_init(|| group_size(llmk_env::GPU_MOE_GROUP.parse::<usize>()))
}

/// Cỡ nhóm từ giá trị đã phân tích. `parse` trả `None` khi chưa đặt (giá trị mặc định trong
/// registry chỉ để hiển thị), nên mặc định thật nằm ở đây: `GROUP_MAX`.
pub(super) fn group_size(parsed: Option<usize>) -> usize {
    parsed
        .unwrap_or(crate::gpu::GROUP_MAX)
        .min(crate::gpu::GROUP_MAX)
}

pub(crate) fn take_overlap_short() -> [u64; 2] {
    std::array::from_fn(|i| OVERLAP_SHORT[i].swap(0, Ordering::Relaxed))
}

/// Lấy rồi đặt lại `OVERLAP_US` (ms).
pub(crate) fn take_overlap_ms() -> [f64; 4] {
    std::array::from_fn(|i| OVERLAP_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0)
}

/// Lấy rồi đặt lại `PCIE_US` (ms).
pub(crate) fn take_pcie_ms() -> f64 {
    PCIE_US.swap(0, Ordering::Relaxed) as f64 / 1000.0
}
