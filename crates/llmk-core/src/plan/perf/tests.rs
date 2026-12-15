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
