//! Đầu decode: đưa cache expert trên card về trạng thái chỉ phụ thuộc đầu vào.

use super::*;

/// Đầu decode, trước `warm`: hạ sức chứa cache card về `decode_cap` và chỉ giữ `n` expert cuối
/// của `keep` (xếp từ nguội tới nóng), `n` = min(độ dài, sức chứa). Trả `n`.
///
/// Trong prefill, số ô cache dừng ở lúc VRAM chạm sàn và expert còn trên card tuỳ thời điểm
/// chép xong, nên khác nhau giữa các lần chạy. Expert trúng card và trượt về CPU cộng theo thứ
/// tự khác nhau, nên decode lệch bit theo. Sau hàm này card chỉ còn expert của đuôi `keep`,
/// và `decode_cap` chừa đủ VRAM để decode không chạm sàn. `warm` chạm hoặc nạp đuôi đó theo
/// thứ tự, nên tập và thứ tự LRU trên card chỉ còn phụ thuộc `keep`. Làm nóng cả `keep` cũng ra
/// đúng trạng thái này (LRU giữ `n` khoá cuối), nhưng chép thừa phần đầu rồi đẩy ra.
///
/// Khi sức chứa decode đủ cho cả `total` expert của model thì prefill không đẩy expert nào,
/// nên tập trên card đã chỉ phụ thuộc đầu vào: giữ nguyên, không gỡ gì. Card nhỏ hơn đi đường cũ.
pub(crate) fn settle_decode(keep: &[ExpertKey], total: usize) -> Result<usize, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(keep.len());
    };
    let err = |e: GpuError| GemvError::Device(e.msg);
    rt.ensure_healthy().map_err(err)?;
    long::stage_done(rt).map_err(err)?;
    if total > 0 && rt.decode_cap >= total && rt.cap >= total {
        return Ok(keep.len());
    }
    // Gỡ expert phải đợi mọi kernel và DMA đang dùng ô của nó.
    rt.dev.drain().map_err(err)?;
    if rt.decode_cap < rt.cap {
        rt.prefill_cap = rt.cap;
        rt.cap = rt.decode_cap;
    }
    // Bản duy nhất ở lại dù không nằm trong phần giữ: RAM không có để chép lại.
    let tail: std::collections::HashSet<_> =
        keep[keep.len().saturating_sub(rt.cap)..].iter().collect();
    let extra = rt
        .experts
        .iter()
        .filter(|(key, slot)| slot.sole && !tail.contains(key));
    let n = keep.len().min(rt.cap.saturating_sub(extra.count()));
    let wanted: std::collections::HashSet<ExpertKey> =
        keep[keep.len() - n..].iter().copied().collect();
    let stray: Vec<ExpertKey> = rt
        .experts
        .iter()
        .filter(|(key, slot)| slot.users == 0 && !slot.sole && !wanted.contains(key))
        .map(|(key, _)| *key)
        .collect();
    for key in stray {
        rt.evict_key(key).map_err(err)?;
    }
    if rt.experts.len() < rt.cap {
        rt.full = false;
    }
    // Cấp đủ ô ngay từ đây. Để tới lúc `warm` mới thiếu ô thì mỗi lần nạp lại đẩy đúng expert
    // nóng kế tiếp chưa tới lượt chạm, và cả phần sau của danh sách phải chép lại.
    if rt.arena.is_some() {
        let soles = rt
            .experts
            .iter()
            .filter(|(key, slot)| slot.sole && !wanted.contains(key));
        let soles = soles.count();
        while rt.expert_places() < n + soles && rt.grow_arena().map_err(err)? {}
        let fit = n.min(rt.expert_places().saturating_sub(soles));
        for key in &keep[keep.len() - n..keep.len() - fit] {
            if rt.experts.get(key).is_some_and(|slot| !slot.sole) {
                rt.evict_key(*key).map_err(err)?;
            }
        }
        return Ok(fit);
    }
    Ok(n)
}
