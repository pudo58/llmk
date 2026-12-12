//! Thời gian một token theo byte RAM, byte SSD và băng thông đã đo.
//!
//! Các hàm là dạng tính được của các định lý trong `docs/DINH_LY_THOI_GIAN_TOKEN.md`.

use std::cmp::Ordering;

use super::theorem::worst_case_read_bytes;

const NANOS: u128 = 1_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenTraffic {
    pub ram_bytes: u64,
    pub ssd_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bandwidths {
    pub ram_bytes_per_sec: u64,
    pub ssd_bytes_per_sec: u64,
}

/// Expert đã định tuyến. `hot_ram_bytes` là mọi thứ đọc từ RAM ngoài các expert này.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedLoad {
    pub hot_ram_bytes: u64,
    pub expert_bytes: u64,
    pub accesses: u64,
    pub ngram_ssd_bytes: u64,
}

impl RoutedLoad {
    pub fn at_misses(self, misses: u64) -> Option<TokenTraffic> {
        if misses > self.accesses {
            return None;
        }
        let hits = self.accesses - misses;
        let ram = self
            .hot_ram_bytes
            .checked_add(hits.checked_mul(self.expert_bytes)?)?;
        let ssd = self
            .ngram_ssd_bytes
            .checked_add(misses.checked_mul(self.expert_bytes)?)?;
        Some(TokenTraffic {
            ram_bytes: ram,
            ssd_bytes: ssd,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreloadRank {
    /// Mọi chính sách còn miss đều chậm hơn.
    UniqueMinimum,
    /// SSD cùng tốc độ RAM: miss không đổi thời gian.
    Tied,
    DoesNotFit,
    /// Đọc từ SSD nhanh hơn đọc bản đã nạp trong RAM.
    SsdFaster,
}

/// Byte một token đọc từ bảng tra theo hàng. Trục cuối là chiều được gather, đúng layout ggml.
pub fn gathered_bytes(nbytes: u64, axis_len: u64, rows: u64) -> Option<u64> {
    if rows == 0 || axis_len == 0 {
        return Some(0);
    }
    if !nbytes.is_multiple_of(axis_len) {
        return None;
    }
    let row = nbytes / axis_len;
    row.checked_mul(rows.min(axis_len))
}

/// Lõi chỉ nạp từ RAM. Byte chưa nằm sẵn phải đi thêm một chặng SSD trước khi lõi đọc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HierarchyTransfer {
    pub cpu_bytes: u64,
    pub ssd_fill_bytes: u64,
}

/// `|S|` byte lõi phải đọc, và byte SSD phải nạp trước đó. Miss không thay RAM, nó cộng thêm một chặng.
pub fn hierarchy_transfer(
    hot_bytes: u64,
    row_bytes: u64,
    expert_bytes: u64,
    accesses: u64,
    misses: u64,
) -> Option<HierarchyTransfer> {
    if misses > accesses {
        return None;
    }
    let experts = accesses.checked_mul(expert_bytes)?;
    let cpu = hot_bytes.checked_add(experts)?.checked_add(row_bytes)?;
    let ssd = row_bytes.checked_add(misses.checked_mul(expert_bytes)?)?;
    Some(HierarchyTransfer {
        cpu_bytes: cpu,
        ssd_fill_bytes: ssd,
    })
}

pub fn support_bytes(hot_bytes: u64, row_bytes: u64, selected_expert_bytes: u64) -> Option<u64> {
    hot_bytes
        .checked_add(row_bytes)?
        .checked_add(selected_expert_bytes)
}

/// Cận dưới: lõi đọc hết giá, và chặng SSD không được ngắn hơn thời gian nạp.
pub fn hierarchy_lower_nanos(transfer: HierarchyTransfer, bw: Bandwidths) -> Option<u128> {
    let cpu = ceil_nanos(transfer.cpu_bytes, bw.ram_bytes_per_sec)?;
    let ssd = ceil_nanos(transfer.ssd_fill_bytes, bw.ssd_bytes_per_sec)?;
    Some(cpu.max(ssd))
}

pub fn hierarchy_sequential_nanos(transfer: HierarchyTransfer, bw: Bandwidths) -> Option<u128> {
    let cpu = ceil_nanos(transfer.cpu_bytes, bw.ram_bytes_per_sec)?;
    let ssd = ceil_nanos(transfer.ssd_fill_bytes, bw.ssd_bytes_per_sec)?;
    cpu.checked_add(ssd)
}

/// Mô hình thay thiết bị: hit đọc RAM, miss đọc SSD thay vì RAM. Dùng khi so sánh slot, không phải cận của lõi.
pub fn token_traffic(
    hot_bytes: u64,
    row_bytes: u64,
    expert_bytes: u64,
    hits: u64,
    misses: u64,
) -> Option<TokenTraffic> {
    let ram = hot_bytes.checked_add(hits.checked_mul(expert_bytes)?)?;
    let ssd = row_bytes.checked_add(misses.checked_mul(expert_bytes)?)?;
    Some(TokenTraffic {
        ram_bytes: ram,
        ssd_bytes: ssd,
    })
}

pub fn moe_expert_bytes(
    matrices: u64,
    rows: u64,
    cols: u64,
    block_weights: u64,
    block_bytes: u64,
) -> Option<u64> {
    if block_weights == 0 {
        return None;
    }
    let weights = matrices.checked_mul(rows)?.checked_mul(cols)?;
    if !weights.is_multiple_of(block_weights) {
        return None;
    }
    (weights / block_weights).checked_mul(block_bytes)
}

/// `T ≤ budget` theo số hữu tỉ, không làm tròn.
pub fn finishes_within(traffic: TokenTraffic, bw: Bandwidths, budget_nanos: u128) -> Option<bool> {
    device_leq(
        traffic.ram_bytes,
        bw.ram_bytes_per_sec,
        traffic.ssd_bytes,
        bw.ssd_bytes_per_sec,
        budget_nanos,
    )
}

fn device_leq(
    ram_bytes: u64,
    ram_bps: u64,
    ssd_bytes: u64,
    ssd_bps: u64,
    budget_nanos: u128,
) -> Option<bool> {
    match (ram_bytes == 0, ssd_bytes == 0) {
        (true, true) => Some(true),
        (false, true) => leq_one(ram_bytes, ram_bps, budget_nanos),
        (true, false) => leq_one(ssd_bytes, ssd_bps, budget_nanos),
        (false, false) => {
            if ram_bps == 0 || ssd_bps == 0 {
                return None;
            }
            let left_ram = mul3(ram_bytes as u128, NANOS, ssd_bps as u128)?;
            let left_ssd = mul3(ssd_bytes as u128, NANOS, ram_bps as u128)?;
            let right = mul3(budget_nanos, ram_bps as u128, ssd_bps as u128)?;
            Some(left_ram.checked_add(left_ssd)? <= right)
        }
    }
}

fn leq_one(bytes: u64, bps: u64, budget_nanos: u128) -> Option<bool> {
    if bps == 0 {
        return None;
    }
    let left = (bytes as u128).checked_mul(NANOS)?;
    let right = budget_nanos.checked_mul(bps as u128)?;
    Some(left <= right)
}

/// Nano giây, làm tròn lên từng thiết bị. Dùng để in, không dùng để so ngân sách.
pub fn token_nanos(traffic: TokenTraffic, bw: Bandwidths) -> Option<u128> {
    let ram = ceil_nanos(traffic.ram_bytes, bw.ram_bytes_per_sec)?;
    let ssd = ceil_nanos(traffic.ssd_bytes, bw.ssd_bytes_per_sec)?;
    ram.checked_add(ssd)
}

fn ceil_nanos(bytes: u64, bps: u64) -> Option<u128> {
    if bytes == 0 {
        return Some(0);
    }
    if bps == 0 {
        return None;
    }
    Some((bytes as u128).checked_mul(NANOS)?.div_ceil(bps as u128))
}

/// Khoảng miss còn kịp `budget_nanos`. `None` khi không có miss nào kịp.
///
/// SSD chậm hơn hoặc bằng RAM thì khoảng là `0..=max`. SSD nhanh hơn thì khoảng là `min..=accesses`.
pub fn feasible_misses(load: RoutedLoad, bw: Bandwidths, budget_nanos: u128) -> Option<(u64, u64)> {
    let ok = |misses: u64| finishes_within(load.at_misses(misses)?, bw, budget_nanos);
    if bw.ssd_bytes_per_sec <= bw.ram_bytes_per_sec {
        if !ok(0)? {
            return None;
        }
        let mut lo = 0;
        let mut hi = load.accesses;
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if ok(mid)? {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Some((0, lo))
    } else {
        if !ok(load.accesses)? {
            return None;
        }
        let mut lo = 0;
        let mut hi = load.accesses;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if ok(mid)? {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some((lo, load.accesses))
    }
}

pub fn hits_to_beat_ngram(expert_bytes: u64, ngram_token_bytes: u64) -> Option<(u64, u64)> {
    if expert_bytes == 0 {
        return None;
    }
    Some(reduce(ngram_token_bytes, expert_bytes))
}

/// So `hits_num/hits_den * expert_bytes` với byte n-gram của một token.
pub fn compare_slot_to_ngram(
    hits_num: u64,
    hits_den: u64,
    expert_bytes: u64,
    ngram_token_bytes: u64,
) -> Option<Ordering> {
    if hits_den == 0 {
        return None;
    }
    let slot = (hits_num as u128).checked_mul(expert_bytes as u128)?;
    let ngram = (ngram_token_bytes as u128).checked_mul(hits_den as u128)?;
    Some(slot.cmp(&ngram))
}

pub fn ssd_fully_hidden(traffic: TokenTraffic, bw: Bandwidths) -> Option<bool> {
    if traffic.ssd_bytes == 0 {
        return Some(true);
    }
    if bw.ram_bytes_per_sec == 0 || bw.ssd_bytes_per_sec == 0 {
        return None;
    }
    let left = (traffic.ssd_bytes as u128).checked_mul(bw.ram_bytes_per_sec as u128)?;
    let right = (traffic.ram_bytes as u128).checked_mul(bw.ssd_bytes_per_sec as u128)?;
    Some(left <= right)
}

/// Byte RAM phải đang được đọc cùng lúc thì thời gian SSD mới biến mất khỏi đồng hồ.
pub fn ram_bytes_to_hide(ssd_bytes: u64, bw: Bandwidths) -> Option<u64> {
    if ssd_bytes == 0 {
        return Some(0);
    }
    if bw.ram_bytes_per_sec == 0 || bw.ssd_bytes_per_sec == 0 {
        return None;
    }
    let num = (ssd_bytes as u128).checked_mul(bw.ram_bytes_per_sec as u128)?;
    u64::try_from(num.div_ceil(bw.ssd_bytes_per_sec as u128)).ok()
}

/// Miss lớn nhất mà thời gian chồng vẫn không vượt thời gian đọc hết expert từ RAM.
///
/// \((N + ME) / B_{ssd} \le (W_{hot} + AE) / B_{ram}\).
pub fn misses_matching_preload(load: RoutedLoad, bw: Bandwidths) -> Option<u64> {
    if bw.ram_bytes_per_sec == 0 || bw.ssd_bytes_per_sec == 0 {
        return None;
    }
    if load.expert_bytes == 0 {
        return Some(load.accesses);
    }
    let ram_bytes = (load.hot_ram_bytes as u128)
        .checked_add((load.accesses as u128).checked_mul(load.expert_bytes as u128)?)?;
    let cap = ram_bytes.checked_mul(bw.ssd_bytes_per_sec as u128)?;
    let ngram = (load.ngram_ssd_bytes as u128).checked_mul(bw.ram_bytes_per_sec as u128)?;
    if cap <= ngram {
        return Some(0);
    }
    let denom = (load.expert_bytes as u128).checked_mul(bw.ram_bytes_per_sec as u128)?;
    let misses = u64::try_from((cap - ngram) / denom).ok()?;
    Some(misses.min(load.accesses))
}

/// Byte expert còn phải nằm trong RAM để thời gian chồng bằng lúc nạp hết.
pub fn expert_ram_matching_preload(load: RoutedLoad, bw: Bandwidths) -> Option<u64> {
    let hits = load
        .accesses
        .checked_sub(misses_matching_preload(load, bw)?)?;
    hits.checked_mul(load.expert_bytes)
}

pub fn preload_rank(expert_total: u64, spare: u64, bw: Bandwidths) -> Option<PreloadRank> {
    if bw.ram_bytes_per_sec == 0 || bw.ssd_bytes_per_sec == 0 {
        return None;
    }
    if expert_total > spare {
        return Some(PreloadRank::DoesNotFit);
    }
    Some(match bw.ram_bytes_per_sec.cmp(&bw.ssd_bytes_per_sec) {
        Ordering::Greater => PreloadRank::UniqueMinimum,
        Ordering::Equal => PreloadRank::Tied,
        Ordering::Less => PreloadRank::SsdFaster,
    })
}

/// GEMV kẹt băng thông khi `2 * B_ram / byte_mỗi_trọng_số < đỉnh FLOP/s`.
pub fn bandwidth_bound(
    peak_flops: u64,
    ram_bytes_per_sec: u64,
    block_weights: u64,
    block_bytes: u64,
) -> Option<bool> {
    if block_bytes == 0 {
        return None;
    }
    let left = mul3(2, block_weights as u128, ram_bytes_per_sec as u128)?;
    let right = (peak_flops as u128).checked_mul(block_bytes as u128)?;
    Some(left < right)
}

/// Token/giây của kiểu `a` chia cho kiểu `b`, khi cả hai kẹt cùng một thiết bị.
pub fn quant_speed_ratio(
    block_bytes_a: u64,
    block_weights_a: u64,
    block_bytes_b: u64,
    block_weights_b: u64,
) -> Option<(u64, u64)> {
    if block_bytes_a == 0 || block_weights_a == 0 || block_bytes_b == 0 || block_weights_b == 0 {
        return None;
    }
    let num = block_bytes_b.checked_mul(block_weights_a)?;
    let den = block_weights_b.checked_mul(block_bytes_a)?;
    Some(reduce(num, den))
}

/// `single` đạt ít nhất `1 - slack_ppm/1_000_000` lần thông lượng của `best`.
pub fn one_reader_covers(single_bps: u64, best_bps: u64, slack_ppm: u64) -> Option<bool> {
    if slack_ppm > 1_000_000 || best_bps == 0 {
        return None;
    }
    let left = (single_bps as u128).checked_mul(1_000_000)?;
    let keep = u128::from(1_000_000 - slack_ppm);
    let right = (best_bps as u128).checked_mul(keep)?;
    Some(left >= right)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinLayout {
    pub layers: u64,
    pub experts: u64,
    pub top_k: u64,
    pub blocks_per_expert: u64,
    pub block_bytes: u64,
    pub pinned_blocks: u64,
}

/// Byte RAM và byte SSD khi chỉ các khối đã ghim được tính là có sẵn.
pub fn pinned_traffic(
    hot_ram_bytes: u64,
    ngram_ssd_bytes: u64,
    pin: PinLayout,
) -> Option<TokenTraffic> {
    let miss = worst_case_read_bytes(
        pin.layers,
        pin.experts,
        pin.top_k,
        pin.blocks_per_expert,
        pin.block_bytes,
        pin.pinned_blocks,
    )?;
    let touched = pin
        .layers
        .checked_mul(pin.top_k)?
        .checked_mul(pin.blocks_per_expert)?
        .checked_mul(pin.block_bytes)?;
    let hit = touched.checked_sub(miss)?;
    Some(TokenTraffic {
        ram_bytes: hot_ram_bytes.checked_add(hit)?,
        ssd_bytes: ngram_ssd_bytes.checked_add(miss)?,
    })
}

/// Chia `spare` tối đa slot expert cỡ `expert_unit_bytes`, dư cho cache n-gram (Định lý 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpareSplit {
    pub expert_slots: u64,
    pub ngram_cache_bytes: u64,
    pub expert_shortfall_bytes: u64,
}

pub fn optimal_spare_split(spare: u64, expert_unit_bytes: u64) -> SpareSplit {
    if expert_unit_bytes == 0 {
        return SpareSplit {
            expert_slots: 0,
            ngram_cache_bytes: spare,
            expert_shortfall_bytes: 0,
        };
    }
    let slots = spare / expert_unit_bytes;
    let used = slots.checked_mul(expert_unit_bytes).unwrap_or(spare);
    let shortfall = if slots == 0 {
        expert_unit_bytes.saturating_sub(spare)
    } else {
        0
    };
    SpareSplit {
        expert_slots: slots,
        ngram_cache_bytes: spare.saturating_sub(used),
        expert_shortfall_bytes: shortfall,
    }
}

/// Phần thời gian có thể tiết kiệm nếu chồng RAM và SSD đạt cận `max` (Định lý 3).
pub fn hierarchy_overlap_gain_nanos(transfer: HierarchyTransfer, bw: Bandwidths) -> Option<u128> {
    hierarchy_sequential_nanos(transfer, bw)?.checked_sub(hierarchy_lower_nanos(transfer, bw)?)
}

/// Miss khả thi theo cận `hierarchy_lower_nanos`. Đây là **cận lạc quan**: nó cho
/// nhiều miss nhất trong ba mô hình (`lower` ≤ thay thiết bị ≤ `sequential`), vì giả
/// sử SSD chồng hoàn toàn với RAM trên cả token. Dùng để in trần, không dùng lập ngân sách.
pub fn feasible_misses_hierarchy(
    hot_bytes: u64,
    row_bytes: u64,
    expert_bytes: u64,
    accesses: u64,
    bw: Bandwidths,
    budget_nanos: u128,
) -> Option<(u64, u64)> {
    feasible_misses_hierarchy_by(
        hot_bytes,
        row_bytes,
        expert_bytes,
        accesses,
        budget_nanos,
        |transfer| hierarchy_lower_nanos(transfer, bw),
    )
}

/// Miss khả thi theo `hierarchy_sequential_nanos`: SSD và RAM xếp nối tiếp, không chồng.
/// Đây là mô hình **thận trọng** để lập ngân sách token/giây cho tới khi runtime có
/// overlap I/O thật và mô hình theo từng lớp (router lớp ℓ → miss lớp ℓ → GEMV lớp ℓ).
pub fn feasible_misses_sequential(
    hot_bytes: u64,
    row_bytes: u64,
    expert_bytes: u64,
    accesses: u64,
    bw: Bandwidths,
    budget_nanos: u128,
) -> Option<(u64, u64)> {
    feasible_misses_hierarchy_by(
        hot_bytes,
        row_bytes,
        expert_bytes,
        accesses,
        budget_nanos,
        |transfer| hierarchy_sequential_nanos(transfer, bw),
    )
}

/// Trong mô hình phân cấp, lõi luôn đọc đủ `|S|` từ RAM và mỗi miss chỉ cộng thêm byte
/// SSD. Thời gian vì vậy không giảm theo số miss, với **mọi** cặp băng thông, nên tập
/// miss khả thi luôn là tiền tố `0..=m`.
fn feasible_misses_hierarchy_by(
    hot_bytes: u64,
    row_bytes: u64,
    expert_bytes: u64,
    accesses: u64,
    budget_nanos: u128,
    nanos: impl Fn(HierarchyTransfer) -> Option<u128>,
) -> Option<(u64, u64)> {
    if expert_bytes == 0 && accesses > 0 {
        return None;
    }
    let ok = |misses: u64| -> Option<bool> {
        let transfer = hierarchy_transfer(hot_bytes, row_bytes, expert_bytes, accesses, misses)?;
        Some(nanos(transfer)? <= budget_nanos)
    };
    if !ok(0)? {
        return None;
    }
    let mut lo = 0;
    let mut hi = accesses;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if ok(mid)? {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some((0, lo))
}

/// Byte expert prefetch vượt phần nằm trong giá đã chọn — không đổi logits (Định lý 2).
pub fn wasted_prefetch_bytes(prefetched_bytes: u64, in_support_bytes: u64) -> u64 {
    prefetched_bytes.saturating_sub(in_support_bytes)
}

fn mul3(a: u128, b: u128, c: u128) -> Option<u128> {
    a.checked_mul(b)?.checked_mul(c)
}

fn reduce(mut a: u64, mut b: u64) -> (u64, u64) {
    let g = gcd(a, b);
    a /= g;
    b /= g;
    (a, b)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q4k_expert() -> u64 {
        moe_expert_bytes(3, 512, 2048, 256, 144).unwrap()
    }

    #[test]
    fn qwen4_expert_is_27_ngram_tokens() {
        let expert = q4k_expert();
        let ngram = 16 * 2048 * 2;
        assert_eq!(expert, 1_769_472);
        assert_eq!(ngram, 65_536);
        assert_eq!(hits_to_beat_ngram(expert, ngram), Some((1, 27)));
        assert_eq!(
            compare_slot_to_ngram(1, 27, expert, ngram),
            Some(Ordering::Equal)
        );
        assert_eq!(
            compare_slot_to_ngram(1, 26, expert, ngram),
            Some(Ordering::Greater)
        );
        assert_eq!(40 * 8 * expert, 566_231_040);
    }

    #[test]
    fn optimal_spare_split_matches_decide_lru() {
        use crate::plan::decide::{MemoryNeed, decide};
        let pinned = 4 * 1024;
        let one = 1024u64;
        let count = 100u64;
        let need = MemoryNeed {
            pinned_bytes: pinned,
            expert_bytes: one * count,
            expert_count: count,
            ngram_bytes: 0,
            max_expert_bytes: 0,
        };
        let ram = pinned + one * 3 + 500;
        let d = decide(&need, ram).unwrap();
        let split = optimal_spare_split(ram - pinned, one);
        assert_eq!(split.expert_slots, d.slots);
        assert_eq!(split.ngram_cache_bytes, d.ngram_cache_bytes);
        assert_eq!(split.expert_shortfall_bytes, d.expert_shortfall_bytes);
    }

    #[test]
    fn hierarchy_feasible_misses_covers_at_least_device_swap_model() {
        let load = RoutedLoad {
            hot_ram_bytes: 1000,
            expert_bytes: 100,
            accesses: 4,
            ngram_ssd_bytes: 50,
        };
        let bw = Bandwidths {
            ram_bytes_per_sec: 1000,
            ssd_bytes_per_sec: 100,
        };
        let budget = 3 * NANOS;
        let swap = feasible_misses(load, bw, budget).unwrap();
        let hier = feasible_misses_hierarchy(
            load.hot_ram_bytes,
            load.ngram_ssd_bytes,
            load.expert_bytes,
            load.accesses,
            bw,
            budget,
        )
        .unwrap();
        assert!(hier.1 >= swap.1);
    }

    #[test]
    fn sequential_budget_is_never_more_permissive_than_swap_or_lower() {
        let bw = Bandwidths {
            ram_bytes_per_sec: 1000,
            ssd_bytes_per_sec: 100,
        };
        for budget_tenths in 10..=60u128 {
            let budget = budget_tenths * NANOS / 10;
            let load = RoutedLoad {
                hot_ram_bytes: 1000,
                expert_bytes: 100,
                accesses: 4,
                ngram_ssd_bytes: 50,
            };
            let args = (
                load.hot_ram_bytes,
                load.ngram_ssd_bytes,
                load.expert_bytes,
                4,
            );
            let seq = feasible_misses_sequential(args.0, args.1, args.2, args.3, bw, budget);
            let lower = feasible_misses_hierarchy(args.0, args.1, args.2, args.3, bw, budget);
            let swap = feasible_misses(load, bw, budget);
            if let Some(seq) = seq {
                assert!(swap.unwrap().1 >= seq.1, "budget {budget}");
                assert!(lower.unwrap().1 >= seq.1, "budget {budget}");
            }
        }
    }

    #[test]
    fn hierarchy_misses_are_a_prefix_even_when_ssd_is_faster() {
        // Lõi vẫn đọc mọi expert từ RAM, nên miss không bao giờ làm token nhanh hơn.
        let bw = Bandwidths {
            ram_bytes_per_sec: 100,
            ssd_bytes_per_sec: 1000,
        };
        // Lõi: (1000 + 4·100 + 50) / 100 = 14,5 s. SSD: (50 + 100·M) / 1000 s.
        let budget = 14_700_000_000;
        let lower = feasible_misses_hierarchy(1000, 50, 100, 4, bw, budget).unwrap();
        let seq = feasible_misses_sequential(1000, 50, 100, 4, bw, budget).unwrap();
        assert_eq!(lower, (0, 4));
        // 14,5 + 0,05 + 0,1·M ≤ 14,7 ⇔ M ≤ 1. Trước đây nhánh "SSD nhanh hơn" trả `None`.
        assert_eq!(seq, (0, 1));
    }

    #[test]
    fn overlap_gain_non_negative() {
        let expert = 100u64;
        let miss = hierarchy_transfer(1000, 50, expert, 4, 2).unwrap();
        let bw = Bandwidths {
            ram_bytes_per_sec: 1000,
            ssd_bytes_per_sec: 100,
        };
        assert!(hierarchy_overlap_gain_nanos(miss, bw).unwrap() > 0);
    }

    #[test]
    fn miss_budget_is_a_prefix_when_ram_is_faster() {
        let load = RoutedLoad {
            hot_ram_bytes: 1000,
            expert_bytes: 100,
            accesses: 4,
            ngram_ssd_bytes: 0,
        };
        let bw = Bandwidths {
            ram_bytes_per_sec: 1000,
            ssd_bytes_per_sec: 100,
        };
        let budget = |secs: u128| secs * 1_000_000_000;
        assert_eq!(feasible_misses(load, bw, budget(2)), Some((0, 0)));
        assert_eq!(feasible_misses(load, bw, budget(3)), Some((0, 1)));
        assert_eq!(feasible_misses(load, bw, budget(1)), None);
    }

    #[test]
    fn faster_ssd_makes_the_feasible_set_a_suffix() {
        let load = RoutedLoad {
            hot_ram_bytes: 0,
            expert_bytes: 100,
            accesses: 4,
            ngram_ssd_bytes: 0,
        };
        let bw = Bandwidths {
            ram_bytes_per_sec: 100,
            ssd_bytes_per_sec: 1000,
        };
        let budget = 2 * 1_000_000_000;
        assert_eq!(feasible_misses(load, bw, budget), Some((3, 4)));
    }

    #[test]
    fn all_miss_experts_cap_qwen4_near_three_tokens() {
        let bw = Bandwidths {
            ram_bytes_per_sec: 15 << 30,
            ssd_bytes_per_sec: 1742 << 20,
        };
        let traffic = TokenTraffic {
            ram_bytes: 0,
            ssd_bytes: 566_231_040,
        };
        let nanos = token_nanos(traffic, bw).unwrap();
        assert_eq!(
            nanos,
            (566_231_040u128 * 1_000_000_000).div_ceil(1742u128 << 20)
        );
        assert_eq!(1_000_000_000_000 / nanos, 3225);
        let hide = ram_bytes_to_hide(traffic.ssd_bytes, bw).unwrap();
        assert_eq!(hide, 4_992_714_567);
        assert!(
            !ssd_fully_hidden(
                TokenTraffic {
                    ram_bytes: hide - 1,
                    ssd_bytes: traffic.ssd_bytes
                },
                bw
            )
            .unwrap()
        );
        assert!(
            ssd_fully_hidden(
                TokenTraffic {
                    ram_bytes: hide,
                    ssd_bytes: traffic.ssd_bytes
                },
                bw
            )
            .unwrap()
        );
    }

    #[test]
    fn preload_and_quant_and_pin_match_the_statements() {
        let bw = Bandwidths {
            ram_bytes_per_sec: 15 << 30,
            ssd_bytes_per_sec: 1742 << 20,
        };
        assert_eq!(preload_rank(100, 100, bw), Some(PreloadRank::UniqueMinimum));
        assert_eq!(preload_rank(101, 100, bw), Some(PreloadRank::DoesNotFit));
        assert_eq!(quant_speed_ratio(144, 256, 34, 32), Some((17, 9)));
        assert_eq!(quant_speed_ratio(144, 256, 210, 256), Some((35, 24)));
        assert_eq!(quant_speed_ratio(144, 256, 22, 32), Some((11, 9)));
        assert_eq!(quant_speed_ratio(144, 256, 2, 1), Some((32, 9)));
        assert!(bandwidth_bound(400_000_000_000, 15 << 30, 256, 144).unwrap());
        let traffic = pinned_traffic(
            0,
            0,
            PinLayout {
                layers: 42,
                experts: 512,
                top_k: 10,
                blocks_per_expert: 4,
                block_bytes: 432 * 1024,
                pinned_blocks: 21_504,
            },
        )
        .unwrap();
        assert_eq!(traffic.ssd_bytes, 1_260 * 432 * 1024);
        assert_eq!(traffic.ram_bytes, 420 * 432 * 1024);
        assert_eq!(one_reader_covers(1700, 1742, 30_000), Some(true));
        assert_eq!(one_reader_covers(1000, 1742, 30_000), Some(false));
    }

    #[test]
    fn overlap_keeps_speed_while_dropping_36_expert_loads() {
        let bw = Bandwidths {
            ram_bytes_per_sec: 15 << 30,
            ssd_bytes_per_sec: 1742 << 20,
        };
        let bare = RoutedLoad {
            hot_ram_bytes: 0,
            expert_bytes: 100,
            accesses: 320,
            ngram_ssd_bytes: 0,
        };
        assert_eq!(misses_matching_preload(bare, bw), Some(36));
        assert_eq!(expert_ram_matching_preload(bare, bw), Some(284 * 100));
        let qwen4 = RoutedLoad {
            hot_ram_bytes: 0,
            expert_bytes: q4k_expert(),
            accesses: 320,
            ngram_ssd_bytes: 16 * 2048 * 2,
        };
        assert_eq!(misses_matching_preload(qwen4, bw), Some(36));
        assert_eq!(expert_ram_matching_preload(qwen4, bw), Some(502_530_048));
    }

    #[test]
    fn one_embedding_row_is_smaller_than_an_expert_slot() {
        let table = 248_320u64 * 2_048 * 144 / 256;
        let row = gathered_bytes(table, 248_320, 1).unwrap();
        let expert = q4k_expert();
        assert_eq!(row, 2_048 * 144 / 256);
        assert!(row < expert / 27);
        let pinned = token_traffic(table, 0, expert, 320, 0).unwrap();
        let gathered = token_traffic(0, row, expert, 321, 0).unwrap();
        assert!(gathered.ram_bytes < pinned.ram_bytes);
        assert_eq!(gathered.ssd_bytes, row);
    }

    #[test]
    fn active_support_is_a_ram_ceiling_and_a_miss_adds_the_ssd_hop() {
        let expert = q4k_expert();
        let selected = 320 * expert;
        let rows = 65_536 + 1_152;
        let support = support_bytes(0, rows, selected).unwrap();
        assert_eq!(support, selected + rows);
        let hit = hierarchy_transfer(0, rows, expert, 320, 0).unwrap();
        assert_eq!(hit.cpu_bytes, support);
        assert_eq!(hit.ssd_fill_bytes, rows);
        let miss = hierarchy_transfer(0, rows, expert, 320, 320).unwrap();
        assert_eq!(miss.cpu_bytes, support);
        assert_eq!(miss.ssd_fill_bytes, rows + selected);
        let bw = Bandwidths {
            ram_bytes_per_sec: 15 << 30,
            ssd_bytes_per_sec: 1742 << 20,
        };
        let lower = hierarchy_lower_nanos(miss, bw).unwrap();
        let sequential = hierarchy_sequential_nanos(miss, bw).unwrap();
        assert!(lower >= ceil_case(support, 15 << 30));
        assert!(sequential >= lower);
        assert!(lower > hierarchy_lower_nanos(hit, bw).unwrap());
    }

    fn ceil_case(bytes: u64, bps: u64) -> u128 {
        (bytes as u128 * 1_000_000_000).div_ceil(bps as u128)
    }
}
