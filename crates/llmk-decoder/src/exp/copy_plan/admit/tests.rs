use super::*;

fn key(layer: u32, expert: u32) -> ExpertKey {
    ExpertKey { layer, expert }
}

#[test]
fn prefix_takes_in_order_until_the_budget() {
    let mut a = Admission::default();
    assert_eq!(admit(&mut a, key(0, 1), 0, 0, 2), Decision::Take);
    assert_eq!(admit(&mut a, key(0, 2), 0, 1, 2), Decision::Take);
    assert_eq!(admit(&mut a, key(0, 3), 0, 2, 2), Decision::Stop);
    assert_eq!(admit(&mut a, key(0, 3), 0, 0, 0), Decision::Stop);
    assert!(a.ghosts.is_empty());
}

#[test]
fn ghost_needs_a_recent_miss_and_room() {
    let mut a = Admission {
        clock: 100,
        ..Default::default()
    };
    assert_eq!(admit(&mut a, key(1, 5), 16, 0, 2), Decision::Skip);
    a.clock = 116;
    // Hết ngân sách: chỉ ghi lại lần trượt, không nhận.
    assert_eq!(admit(&mut a, key(1, 5), 16, 2, 2), Decision::Skip);
    a.clock = 132;
    assert_eq!(admit(&mut a, key(1, 5), 16, 0, 2), Decision::Take);
    // Nhận thì xoá: lần sau lại phải trượt hai lần.
    assert_eq!(admit(&mut a, key(1, 5), 16, 0, 2), Decision::Skip);
}

#[test]
fn ghost_expires_after_the_window_and_keys_are_per_layer() {
    let mut a = Admission {
        clock: 10,
        ..Default::default()
    };
    assert_eq!(admit(&mut a, key(0, 7), 16, 0, 2), Decision::Skip);
    a.clock = 27;
    assert_eq!(admit(&mut a, key(0, 7), 16, 0, 2), Decision::Skip);
    assert_eq!(admit(&mut a, key(1, 7), 16, 0, 2), Decision::Skip);
    a.clock = 28;
    assert_eq!(admit(&mut a, key(0, 7), 16, 0, 2), Decision::Take);
    assert_eq!(admit(&mut a, key(1, 7), 16, 0, 2), Decision::Take);
}
