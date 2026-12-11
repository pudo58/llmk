/// Số khối RAM tối thiểu để mọi nhóm top-k gặp ít nhất `guaranteed` khối.
pub fn blocks_to_guarantee(experts: u64, top_k: u64, guaranteed: u64) -> Option<u64> {
    if top_k == 0 || experts < top_k {
        return None;
    }
    Some(guaranteed + (experts - top_k) * guaranteed.div_ceil(top_k))
}

/// Số khối một token chắc chắn gặp khi `pinned` khối được rải tối ưu.
pub fn guaranteed_blocks(experts: u64, top_k: u64, pinned: u64) -> Option<u64> {
    if top_k == 0 || experts < top_k {
        return None;
    }
    let rounds = pinned / experts;
    let remainder = pinned % experts;
    let extra = remainder.saturating_sub(experts - top_k);
    Some(top_k * rounds + extra)
}

/// Byte expert phải đọc trong trường hợp xấu nhất sau khi ghim `pinned_blocks` khối.
pub fn worst_case_read_bytes(
    layers: u64,
    experts: u64,
    top_k: u64,
    blocks_per_expert: u64,
    block_bytes: u64,
    pinned_blocks: u64,
) -> Option<u64> {
    let cap = layers
        .checked_mul(experts)?
        .checked_mul(blocks_per_expert)?;
    let pinned = pinned_blocks.min(cap);
    let guaranteed = guaranteed_blocks(experts, top_k, pinned)?
        .min(layers.checked_mul(top_k)?.checked_mul(blocks_per_expert)?);
    let total = layers.checked_mul(top_k)?.checked_mul(blocks_per_expert)?;
    total.checked_sub(guaranteed)?.checked_mul(block_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn theorem_matches_the_80b_figures() {
        assert_eq!(blocks_to_guarantee(512, 10, 420).unwrap(), 21_504);
        assert_eq!(guaranteed_blocks(512, 10, 21_504).unwrap(), 420);
        assert_eq!(
            guaranteed_blocks(512, 10, 512).unwrap(),
            guaranteed_blocks(512, 10, 768).unwrap()
        );
        assert_eq!(guaranteed_blocks(512, 10, 512 + 503).unwrap(), 11);
        assert_eq!(guaranteed_blocks(512, 10, 256).unwrap(), 0);
        let bytes = worst_case_read_bytes(42, 512, 10, 4, 432 * 1024, 21_504).unwrap();
        assert_eq!(bytes, 1_260 * 432 * 1024);
    }

    #[test]
    fn every_small_layout_meets_the_lower_bound() {
        for n in 1..=5 {
            for t in 0..=3 {
                let mut cur = vec![0u64; n];
                loop {
                    for k in 1..=n {
                        let g = worst_k_sum(&cur, k);
                        let bound = blocks_to_guarantee(n as u64, k as u64, g).unwrap();
                        let sum: u64 = cur.iter().sum();
                        assert!(sum >= bound, "n={n} k={k} blocks={cur:?}");
                    }
                    if !bump(&mut cur, t) {
                        break;
                    }
                }
            }
        }
    }

    fn bump(cur: &mut [u64], t: u64) -> bool {
        for value in cur.iter_mut() {
            if *value < t {
                *value += 1;
                return true;
            }
            *value = 0;
        }
        false
    }

    fn worst_k_sum(blocks: &[u64], k: usize) -> u64 {
        fn rec(blocks: &[u64], start: usize, left: usize, acc: u64, best: &mut u64) {
            if left == 0 {
                *best = (*best).min(acc);
                return;
            }
            for i in start..=blocks.len() - left {
                rec(blocks, i + 1, left - 1, acc + blocks[i], best);
            }
        }
        let mut best = u64::MAX;
        rec(blocks, 0, k, 0, &mut best);
        best
    }
}
