use super::packed_base;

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
