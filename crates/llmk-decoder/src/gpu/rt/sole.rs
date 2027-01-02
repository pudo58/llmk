//! Expert mà RAM đã trả, chỉ còn bản trên card (`Slot::sole`). Chúng bị đẩy sau mọi expert khác, vì lấy lại
//! phải đọc từ đĩa.

use super::*;

/// Đánh dấu, hoặc bỏ dấu, các expert đang có trên card.
fn mark(rt: &mut Runtime, keys: &[ExpertKey], on: bool) {
    for key in keys {
        if let Some(slot) = rt.experts.get_mut(key) {
            slot.sole = on;
        }
    }
    rt.victims.clear();
}

/// Đợi card xong mọi lệnh chép, rồi trả các expert card đang giữ, nóng nhất trước.
pub(crate) fn cached_by_heat() -> Result<Vec<ExpertKey>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(Vec::new());
    };
    rt.dev
        .drain()
        .inspect_err(|_| rt.broken = true)
        .map_err(|err| GemvError::Device(err.msg))?;
    let mut held: Vec<_> = rt.experts.iter().map(|(k, s)| (s.last, *k)).collect();
    held.sort_unstable_by(|a, b| b.cmp(a));
    Ok(held.into_iter().map(|(_, key)| key).collect())
}

/// Các vùng RAM đang ghim: (địa chỉ, số byte), địa chỉ tăng dần.
pub(crate) fn pinned_spans() -> Vec<(usize, usize)> {
    access()
        .as_ref()
        .map_or(Vec::new(), |rt| rt.dev.host_spans())
}

/// Bỏ ghim vùng ghim sau cùng. `false` khi không còn vùng nào.
pub(crate) fn loosen_ram() -> Result<bool, GemvError> {
    access().as_mut().map_or(Ok(false), |rt| {
        rt.dev
            .loosen_hosts()
            .map_err(|err| GemvError::Device(err.msg))
    })
}

/// RAM vừa trả bản của `keys`.
pub(crate) fn keep_sole(keys: &[ExpertKey]) {
    if let Some(rt) = access().as_mut() {
        mark(rt, keys, true);
    }
}

/// RAM sẽ có lại mọi expert.
pub(crate) fn forget_sole() {
    if let Some(rt) = access().as_mut() {
        let keys: Vec<_> = rt.experts.keys().copied().collect();
        mark(rt, &keys, false);
    }
}

/// Giữ expert đang có trên card mà không cần byte của nó. `None` khi card không có.
pub(crate) fn hold_cached(key: ExpertKey) -> Option<ExpertHold> {
    let mut slot = access();
    let rt = slot.as_mut()?;
    if rt.broken || !rt.experts.contains_key(&key) {
        return None;
    }
    rt.acquire_cached(key);
    Some(ExpertHold { key })
}
