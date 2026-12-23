//! Chép trước expert khi card và PCIe rảnh: PF48 (lớp kế, trong lúc tính attention) và nạp
//! sẵn (các lớp đầu, trong lúc gom PLE). Chỉ quyết định khoá nào và có chạy không; giữ slot RAM,
//! giao DMA và đợi nằm ở `ffn::{prefetch, prewarm}`.

use llmk_core::ExpertKey;

/// Lô prefill đủ lớn và đường DMA có mốc cố định: điều kiện chung của PF48 và nạp sẵn. Các
/// điều kiện sau chỉ đọc khi điều kiện trước đúng.
pub(in crate::exp) fn fixed_copy(
    n: usize,
    gpu_miss: impl FnOnce() -> bool,
    stage: impl FnOnce() -> u8,
) -> bool {
    n >= 1024 && gpu_miss() && stage() > 0
}

/// Khoá PF48 của `layer` theo ID tăng: card chưa có (hỏi trước) và RAM đã có, tối đa `max`.
pub(in crate::exp) fn prefetch_keys(
    layer: usize,
    experts: usize,
    max: usize,
    on_card: impl Fn(ExpertKey) -> bool,
    in_ram: impl Fn(ExpertKey) -> bool,
) -> Vec<ExpertKey> {
    (0..experts as u32)
        .map(|expert| ExpertKey {
            layer: layer as u32,
            expert,
        })
        .filter(|&k| !on_card(k) && in_ram(k))
        .take(max)
        .collect()
}

/// Ứng viên nạp sẵn: lớp `first`, `first + 1`, ... (`count` lớp), mỗi lớp theo ID tăng.
pub(in crate::exp) fn layer_keys(
    first: usize,
    count: usize,
    experts: usize,
) -> impl Iterator<Item = ExpertKey> {
    (0..count).flat_map(move |i| {
        (0..experts as u32).map(move |expert| ExpertKey {
            layer: (first + i) as u32,
            expert,
        })
    })
}

/// Khoá cần đóng dấu LRU mới trước khi nạp thêm: mọi expert từ lớp `next`, lớp xa trước để lớp
/// gần bị đẩy sau cùng. Khoá chưa có trên card thì đóng dấu không làm gì.
pub(in crate::exp) fn ahead_stamps(next: usize, layers: usize, experts: usize) -> Vec<ExpertKey> {
    (next..layers)
        .rev()
        .flat_map(|layer| layer_keys(layer, 1, experts))
        .collect()
}

/// Bước kế của vòng chọn nạp sẵn sau khi giữ thêm một slot (`held` slot, card còn `room` ô).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::exp) enum PickStep {
    More,
    Stop,
    /// Giữ quá số ô: thả slot vừa giữ rồi dừng.
    UndoLastAndStop,
}

pub(in crate::exp) fn pick_step(held: usize, room: usize) -> PickStep {
    if held < room {
        PickStep::More
    } else if held > room {
        PickStep::UndoLastAndStop
    } else {
        PickStep::Stop
    }
}

#[cfg(test)]
mod tests;
