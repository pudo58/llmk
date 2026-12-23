use super::*;
use llmk_consts::engine::plan::bytes::{GIB, MIB};

/// Qwen4-35B-A3B Q4_K_M ở ngữ cảnh 4096.
fn qwen(on_card: u64) -> RamNeed {
    RamNeed {
        pinned: 1537 * MIB + 323 * MIB,
        experts: 19917 * MIB,
        one_expert: 2 * MIB,
        on_card: on_card * MIB,
    }
}

fn machine(total: u64, available: u64, reclaim: u64) -> Machine {
    Machine {
        total: total * GIB,
        available: available * GIB,
        reclaim: reclaim * GIB,
    }
}

#[test]
fn enough_free_ram_takes_the_smallest_budget_that_preloads() {
    for total in [32, 64, 128, 512] {
        let got = pick_ram(&qwen(1561), &machine(total, total - 6, 0)).unwrap();
        assert_eq!(got.mode, ExpertMode::Preload, "{total}");
        assert_eq!(got.budget, 22 * GIB, "{total}");
        assert_eq!((got.over, got.missing), (0, 0));
    }
}

#[test]
fn a_busy_windows_machine_still_preloads_but_says_so() {
    let got = pick_ram(&qwen(1561), &machine(32, 18, 4)).unwrap();
    assert_eq!(got.mode, ExpertMode::Preload);
    assert!(got.over > 2 * GIB && got.over < 3 * GIB, "{}", got.over);
}

#[test]
fn linux_never_goes_past_free_ram() {
    // Cùng RAM trống như trên, nhưng không mượn thêm được: LRU và nêu phần còn thiếu.
    let got = pick_ram(&qwen(1561), &machine(32, 18, 0)).unwrap();
    assert_eq!(got.mode, ExpertMode::Lru);
    assert_eq!(got.budget, 17 * GIB);
    assert_eq!(got.over, 0);
    assert!(got.missing > 2 * GIB && got.missing < 3 * GIB);
    assert!(got.machine_fits);
}

#[test]
fn small_machines_fall_back_to_lru() {
    for (total, available) in [(16, 12), (8, 5)] {
        let got = pick_ram(&qwen(0), &machine(total, available, total / 8)).unwrap();
        assert_eq!(got.mode, ExpertMode::Lru);
        assert_eq!(got.budget, (available - 1) * GIB);
        assert!(got.missing > 0 && !got.machine_fits);
    }
}

#[test]
fn lru_keeps_at_least_one_expert_slot() {
    let need = qwen(0);
    let got = pick_ram(&need, &machine(8, 1, 1)).unwrap();
    assert_eq!(got.budget, need.pinned + need.one_expert);
    assert!(got.over > 0);
}

#[test]
fn a_machine_that_cannot_hold_the_pinned_part_is_an_error() {
    let err = pick_ram(&qwen(0), &machine(2, 2, 0)).unwrap_err();
    assert!(matches!(err, PlanError::NotEnough { .. }), "{err}");
}

#[test]
fn a_model_without_experts_preloads() {
    let need = RamNeed {
        pinned: 10 * MIB,
        experts: 0,
        one_expert: 0,
        on_card: 0,
    };
    let got = pick_ram(&need, &machine(8, 4, 0)).unwrap();
    assert_eq!((got.budget, got.mode), (GIB, ExpertMode::Preload));
}
