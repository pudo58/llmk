use super::{packed_base, warm_candidates};

#[test]
fn warm_candidates_leave_one_layer_and_break_ties_like_warm() {
    let key = |layer, expert| llmk_core::ExpertKey { layer, expert };
    let heat = std::collections::HashMap::from([
        (key(0, 0), (4, 1)),
        (key(0, 1), (1, 9)),
        (key(1, 0), (2, 7)),
        (key(1, 1), (2, 7)),
        (key(2, 0), (2, 6)),
    ]);
    assert!(warm_candidates(&heat, 6, 2).is_empty());
    assert!(warm_candidates(&heat, 2, 2).is_empty());
    let mut kept = warm_candidates(&heat, 4, 2);
    kept.sort_unstable();
    assert_eq!(kept, [key(0, 0), key(1, 1)]);
}

#[test]
fn packed_base_needs_back_to_back_slots() {
    let bytes = 4 * 8;
    let slots: Vec<u64> = (0..5).map(|t| 4096 + t * bytes as u64).collect();
    assert_eq!(packed_base(&slots, bytes, 8), Some(4096));
    // Slot dư chỗ (stride lớn hơn residual) hoặc residual không khớp `width`.
    assert_eq!(packed_base(&slots, bytes, 7), None);
    let wide: Vec<u64> = (0..5).map(|t| 4096 + t * 256).collect();
    assert_eq!(packed_base(&wide, bytes, 8), None);
    // Một slot lệch chỗ.
    let mut moved = slots.clone();
    moved[3] += 256;
    assert_eq!(packed_base(&moved, bytes, 8), None);
    assert_eq!(packed_base(&[], bytes, 8), None);
    assert_eq!(packed_base(&slots[..1], bytes, 8), Some(4096));
}
