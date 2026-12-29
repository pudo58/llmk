//! Tần suất expert của cửa sổ cuối lô prefill và các danh sách làm nóng suy ra từ đó.

use llmk_core::ExpertKey;

/// Đếm (lớp, ID) trong `warm` token cuối lô: (số lần, vị trí gần nhất `t * n_layers + layer`).
#[derive(Default)]
pub(in crate::exp) struct Heat {
    map: std::collections::HashMap<ExpertKey, (u32, usize)>,
}

/// Danh sách cuối lô: `keys` xếp nguội tới nóng, tối đa `cap` khoá cho cache card; `all` mọi
/// khoá theo lần dùng gần nhất cho cache RAM.
#[derive(Default)]
pub(in crate::exp) struct WarmLists {
    pub(in crate::exp) keys: Vec<ExpertKey>,
    pub(in crate::exp) all: Vec<ExpertKey>,
}

impl Heat {
    /// Ghi mọi ID router chọn (trúng lẫn trượt) của token `t` ở lớp `layer`.
    pub(in crate::exp) fn record(&mut self, layer: usize, t: usize, n_layers: usize, ids: &[u32]) {
        for &id in ids {
            let key = ExpertKey {
                layer: layer as u32,
                expert: id,
            };
            let e = self.map.entry(key).or_insert((0, 0));
            e.0 += 1;
            e.1 = t * n_layers + layer;
        }
    }

    /// Chỉ điều chỉnh LRU khi warm cuối lô sẽ ghi lại đủ `cap` khoá. Giữ `per_layer` ô cho lớp
    /// tiếp theo. Cùng quy tắc phá hoà với warm cuối lô; đuôi trả về chưa sắp.
    pub(in crate::exp) fn candidates(&self, cap: usize, per_layer: usize) -> Vec<ExpertKey> {
        if self.map.len() < cap || cap <= per_layer {
            return Vec::new();
        }
        let mut ranked: Vec<_> = self.map.iter().map(|(&k, &score)| (k, score)).collect();
        let skip = ranked.len() - (cap - per_layer);
        ranked.select_nth_unstable_by_key(skip, warm_order);
        ranked[skip..].iter().map(|&(k, _)| k).collect()
    }

    /// `keep` khoá nóng nhất tới lúc này, nguội trước nóng sau. Thứ hạng của một khoá chỉ giảm khi
    /// thêm lớp, nên khoá thuộc danh sách cuối lô có mặt ở đây từ lớp của nó.
    pub(in crate::exp) fn hottest(&self, keep: usize) -> Vec<ExpertKey> {
        let mut ranked: Vec<_> = self.map.iter().map(|(&k, &score)| (k, score)).collect();
        ranked.sort_unstable_by_key(warm_order);
        let skip = ranked.len().saturating_sub(keep);
        ranked[skip..].iter().map(|&(k, _)| k).collect()
    }

    pub(in crate::exp) fn counts(&self) -> impl Iterator<Item = (ExpertKey, u32)> {
        self.map.iter().map(|(&key, &(count, _))| (key, count))
    }

    /// Kết lô: lấy hết số đếm, trả danh sách cho cache card và cache RAM.
    pub(in crate::exp) fn finish(&mut self, cap: usize) -> WarmLists {
        let mut hot: Vec<(ExpertKey, (u32, usize))> =
            std::mem::take(&mut self.map).into_iter().collect();
        // Nguội trước, nóng sau; hoà thì token gần cuối sau (giống thứ tự LRU).
        hot.sort_unstable_by_key(warm_order);
        let skip = hot.len().saturating_sub(cap);
        let keys = hot[skip..].iter().map(|&(k, _)| k).collect();
        // Cache RAM: theo lần dùng gần nhất (đúng thứ tự LRU mà đuôi từng token để lại).
        hot.sort_unstable_by_key(|&(_, (_, last))| last);
        let all = hot.into_iter().map(|(k, _)| k).collect();
        WarmLists { keys, all }
    }
}

fn warm_order(&(k, (count, last)): &(ExpertKey, (u32, usize))) -> (u32, usize, u32, u32) {
    (count, last, k.layer, k.expert)
}

/// Làm nóng cuối lô và chép trước chỉ khi đúng loại lô (`before_warm`), có cửa sổ, card chứa hơn một lớp, router chạy
/// theo lô, expert trượt tính trên card và RAM ở chế độ preload. `gpu_miss` chỉ đọc khi các
/// điều kiện trước đã đúng.
pub(in crate::exp) fn keep_warm(
    before_warm: bool,
    window: usize,
    cap: usize,
    experts: usize,
    route_batch: bool,
    gpu_miss: impl FnOnce() -> bool,
    preload: bool,
) -> bool {
    before_warm && window > 0 && cap > experts && route_batch && gpu_miss() && preload
}

/// Xếp `keys` theo thứ tự nguội tới nóng của `order`. Khoá `order` không có thì đứng đầu, giữ thứ tự cũ.
pub(in crate::exp) fn follow(keys: &mut [ExpertKey], order: &[ExpertKey]) {
    let place: std::collections::HashMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(i, key)| (key, i + 1))
        .collect();
    keys.sort_by_key(|key| place.get(key).copied().unwrap_or(0));
}

/// Đuôi nóng nhất vừa `fit` ô card (`fit` ≤ `keys.len()`).
pub(in crate::exp) fn hot_tail(keys: &[ExpertKey], fit: usize) -> &[ExpertKey] {
    &keys[keys.len() - fit..]
}

/// Đuôi gần nhất vừa cache RAM, chừa 64 slot.
pub(in crate::exp) fn ram_tail(keys: &[ExpertKey], capacity: usize) -> &[ExpertKey] {
    let cap = capacity.saturating_sub(64);
    &keys[keys.len().saturating_sub(cap)..]
}

#[cfg(test)]
mod tests;
