use super::error::PlanError;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryNeed {
    /// Trọng số đọc trọn mỗi token, cộng trạng thái phiên. Bảng gather không nằm ở đây.
    pub pinned_bytes: u64,
    pub expert_bytes: u64,
    pub expert_count: u64,
    pub ngram_bytes: u64,
    /// Byte của expert lớn nhất. 0 thì slot LRU dùng trung bình `expert_bytes / expert_count`.
    pub max_expert_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertMode {
    Preload,
    Lru,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decision {
    pub mode: ExpertMode,
    pub slots: u64,
    pub ngram_cache_bytes: u64,
    pub shortfall_bytes: u64,
    pub expert_shortfall_bytes: u64,
    pub ngram_bytes: u64,
}

impl Decision {
    pub fn can_run(&self) -> bool {
        self.shortfall_bytes == 0 && self.expert_shortfall_bytes == 0
    }
}

pub fn decide(need: &MemoryNeed, ram: u64) -> Result<Decision, PlanError> {
    if need.expert_bytes > 0 && need.expert_count == 0 {
        return Err(PlanError::ExpertCount);
    }
    if need.pinned_bytes > ram {
        return Ok(Decision {
            mode: ExpertMode::Lru,
            slots: 0,
            ngram_cache_bytes: 0,
            shortfall_bytes: need.pinned_bytes - ram,
            expert_shortfall_bytes: 0,
            ngram_bytes: need.ngram_bytes,
        });
    }
    let spare = ram - need.pinned_bytes;
    // Slot LRU luôn dành chỗ cho expert lớn nhất vì Q4_K và Q6_K khác số byte. Preload giữ đúng
    // byte của từng expert, nên chỉ cần tổng thật còn nằm trong phần trống.
    let padded = if need.max_expert_bytes > 0 {
        need.max_expert_bytes.saturating_mul(need.expert_count)
    } else {
        need.expert_bytes
    };
    if need.expert_bytes <= spare {
        return Ok(Decision {
            mode: ExpertMode::Preload,
            slots: need.expert_count,
            ngram_cache_bytes: spare.saturating_sub(padded),
            shortfall_bytes: 0,
            expert_shortfall_bytes: 0,
            ngram_bytes: need.ngram_bytes,
        });
    }
    let one = if need.max_expert_bytes > 0 {
        need.max_expert_bytes
    } else {
        need.expert_bytes / need.expert_count
    };
    if one == 0 {
        return Err(PlanError::ExpertCount);
    }
    let slots = spare / one;
    let expert_shortfall_bytes = if slots == 0 { one - spare } else { 0 };
    Ok(Decision {
        mode: ExpertMode::Lru,
        slots,
        ngram_cache_bytes: spare - slots * one,
        shortfall_bytes: 0,
        expert_shortfall_bytes,
        ngram_bytes: need.ngram_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::bytes::GIB;

    fn gib(n: u64) -> u64 {
        n * GIB
    }

    #[test]
    fn budget_24_preloads_and_16_uses_lru() {
        let resident = 219 * GIB / 10;
        let pinned = gib(4);
        let need = MemoryNeed {
            pinned_bytes: pinned,
            expert_bytes: resident - pinned,
            expert_count: 1024,
            ngram_bytes: gib(14),
            max_expert_bytes: 0,
        };
        let wide = decide(&need, gib(24)).unwrap();
        assert_eq!(wide.mode, ExpertMode::Preload);
        assert_eq!(wide.shortfall_bytes, 0);
        assert!(wide.can_run());
        assert_eq!(wide.ngram_bytes, gib(14));

        let tight = decide(&need, gib(16)).unwrap();
        assert_eq!(tight.mode, ExpertMode::Lru);
        assert_eq!(tight.shortfall_bytes, 0);
        assert!(tight.slots > 0);
        assert!(tight.can_run());

        let too_small = decide(&need, gib(3)).unwrap();
        assert_eq!(too_small.shortfall_bytes, gib(1));
        assert!(!too_small.can_run());
    }

    #[test]
    fn mixed_expert_sizes_preload_by_their_real_total() {
        let need = MemoryNeed {
            pinned_bytes: 0,
            expert_bytes: 300,
            expert_count: 2,
            ngram_bytes: 0,
            max_expert_bytes: 200,
        };
        // LRU dành chỗ cho expert lớn nhất.
        let tight = decide(&need, 299).unwrap();
        assert_eq!(tight.mode, ExpertMode::Lru);
        assert_eq!(tight.slots, 1);
        let exact = decide(&need, 300).unwrap();
        assert_eq!(exact.mode, ExpertMode::Preload);
        assert_eq!(exact.ngram_cache_bytes, 0);
        let wide = decide(&need, 400).unwrap();
        assert_eq!(wide.mode, ExpertMode::Preload);
        assert_eq!(wide.slots, 2);
        assert_eq!(wide.ngram_cache_bytes, 0);
    }
}
