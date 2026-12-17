//! Đường cho expert trượt của một lớp trong lô prefill: tính trên CPU, chép rồi tính trên card
//! (`Plain`), hay chép gối với GEMM expert nóng (`Overlap`). Giữ ô, xếp kernel và thứ tự cộng
//! nằm ở `ffn::{miss, miss_card}`.

/// Cách xử lý expert trượt của một lớp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::exp) enum MissPath {
    Cpu,
    Plain,
    Overlap,
}

/// Chọn đường. `room` (hỏi VRAM) chỉ chạy khi mọi điều kiện rẻ hơn đã đúng.
pub(in crate::exp) fn miss_path(
    gpu_miss: bool,
    mma_min: usize,
    contiguous: bool,
    fenced: bool,
    room: impl FnOnce() -> bool,
) -> MissPath {
    if !gpu_miss {
        MissPath::Cpu
    } else if mma_min > 0 && contiguous && fenced && room() {
        MissPath::Overlap
    } else {
        MissPath::Plain
    }
}

/// `x` của các token nằm liền nhau trên card, mỗi hàng `row` byte, bắt đầu khác 0.
pub(in crate::exp) fn x_contiguous(mut xs: impl Iterator<Item = u64>, row: usize) -> bool {
    let Some(base) = xs.next() else {
        return false;
    };
    base != 0
        && xs
            .enumerate()
            .all(|(t, x)| x == base + ((t + 1) * row) as u64)
}

/// Expert trượt đủ `mma_min` token thì chạy GEMM trên card (expert nóng).
pub(in crate::exp) fn is_hot(tokens: usize, mma_min: usize) -> bool {
    tokens >= mma_min
}

#[cfg(test)]
mod tests;
