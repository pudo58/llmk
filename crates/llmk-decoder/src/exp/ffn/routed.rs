//! Đọc khối kết quả router trên card theo đúng `k` expert của model. Khối giữ định dạng cố định
//! `[id; ROUTE_SLOTS] [trọng số; ROUTE_SLOTS] [trúng; ROUTE_SLOTS] [..]`; chỉ `k` ô đầu có nghĩa.

use super::*;

/// Lát mượn `k` ô đầu của một khối kết quả router. Mọi chỗ đọc ID, trọng số hay cờ trúng đi qua
/// đây theo thứ tự ô, nên thứ tự trượt, thứ tự cộng và dấu LRU giữ nguyên như khi đọc trực tiếp.
#[derive(Clone, Copy)]
pub(crate) struct Routed<'a> {
    ids: &'a [u32],
    weights: &'a [u32],
    hits: &'a [u32],
}

impl<'a> Routed<'a> {
    /// `k` là `top_k` của model, 1 ≤ `k` ≤ `ROUTE_SLOTS` (cấu hình đã kiểm). Ba lát cùng dài `k`
    /// ở mốc 0, `ROUTE_SLOTS`, `2 * ROUTE_SLOTS`, nên đọc quá `k` là lỗi biên chứ không đọc đuôi.
    pub(crate) fn new(rb: &'a [u32; ROUTE_WORDS], k: usize) -> Self {
        assert!(
            (1..=ROUTE_SLOTS).contains(&k),
            "top_k {k} ngoài 1..={ROUTE_SLOTS}"
        );
        Self {
            ids: &rb[..k],
            weights: &rb[ROUTE_SLOTS..ROUTE_SLOTS + k],
            hits: &rb[2 * ROUTE_SLOTS..2 * ROUTE_SLOTS + k],
        }
    }

    /// ID expert theo thứ tự ô.
    pub(crate) fn ids(self) -> &'a [u32] {
        self.ids
    }

    /// Trọng số của ô `slot`.
    pub(crate) fn weight(self, slot: usize) -> f32 {
        f32::from_bits(self.weights[slot])
    }

    /// Expert ở ô `slot` đã có trên card.
    pub(crate) fn hit(self, slot: usize) -> bool {
        self.hits[slot] != 0
    }

    /// Các ô trượt, theo thứ tự ô.
    pub(crate) fn miss_slots(self) -> impl Iterator<Item = usize> + 'a {
        (0..self.ids.len()).filter(move |&i| !self.hit(i))
    }

    /// Khoá các expert trúng của lớp `layer`, theo thứ tự ô.
    pub(crate) fn hit_keys(self, layer: usize) -> impl Iterator<Item = ExpertKey> + 'a {
        (0..self.ids.len())
            .filter(move |&i| self.hit(i))
            .map(move |i| ExpertKey {
                layer: layer as u32,
                expert: self.ids[i],
            })
    }

    /// Số expert trúng.
    pub(crate) fn hit_count(self) -> usize {
        self.hits.iter().filter(|&&h| h != 0).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block() -> [u32; ROUTE_WORDS] {
        let mut rb = [0u32; ROUTE_WORDS];
        for i in 0..ROUTE_SLOTS {
            rb[i] = 10 + i as u32;
            rb[ROUTE_SLOTS + i] = (0.5 + i as f32).to_bits();
            rb[2 * ROUTE_SLOTS + i] = u32::from(i % 3 == 0);
        }
        rb
    }

    #[test]
    fn eight_slots_read_like_the_raw_block() {
        let rb = block();
        let r = Routed::new(&rb, 8);
        assert_eq!(r.ids(), &rb[..8]);
        assert_eq!(r.weight(5), 5.5);
        assert_eq!(r.miss_slots().collect::<Vec<_>>(), vec![1, 2, 4, 5, 7]);
        let hits: Vec<u32> = r.hit_keys(3).map(|k| k.expert).collect();
        assert_eq!(hits, vec![10, 13, 16]);
        assert!(r.hit_keys(3).all(|k| k.layer == 3));
        assert_eq!(r.hit_count(), 3);
    }

    #[test]
    fn fewer_slots_ignore_the_tail() {
        let rb = block();
        let r = Routed::new(&rb, 4);
        assert_eq!(r.ids(), &[10, 11, 12, 13]);
        assert_eq!(r.miss_slots().collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(r.hit_count(), 2);
        assert_eq!(r.weight(3).to_bits(), 3.5f32.to_bits());
        let hits: Vec<u32> = r.hit_keys(0).map(|k| k.expert).collect();
        assert_eq!(hits, vec![10, 13]);
    }

    #[test]
    #[should_panic]
    fn reading_past_k_is_a_bounds_error() {
        let rb = block();
        let _ = Routed::new(&rb, 4).hit(4);
    }

    #[test]
    #[should_panic]
    fn zero_k_is_refused() {
        let rb = block();
        let _ = Routed::new(&rb, 0);
    }
}
