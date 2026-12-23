use super::*;

fn key(layer: u32, expert: u32) -> ExpertKey {
    ExpertKey { layer, expert }
}

#[test]
fn fixed_copy_short_circuits_in_order() {
    let mut asked = 0;
    assert!(!fixed_copy(
        1023,
        || {
            asked += 1;
            true
        },
        || 7
    ));
    assert_eq!(asked, 0);
    assert!(!fixed_copy(1024, || false, || panic!("không đọc stage")));
    assert!(!fixed_copy(1024, || true, || 0));
    assert!(fixed_copy(1024, || true, || 7));
}

#[test]
fn prefetch_keys_skip_card_and_missing_ram_then_cap() {
    let on_card = |k: ExpertKey| k.expert.is_multiple_of(3);
    let in_ram = |k: ExpertKey| k.expert != 4;
    assert_eq!(
        prefetch_keys(5, 10, 3, on_card, in_ram),
        [key(5, 1), key(5, 2), key(5, 5)]
    );
    assert!(prefetch_keys(5, 10, 0, on_card, in_ram).is_empty());
    assert_eq!(prefetch_keys(5, 10, 99, on_card, in_ram).len(), 5);
}

#[test]
fn layer_keys_go_layer_then_id() {
    let keys: Vec<ExpertKey> = layer_keys(1, 2, 3).collect();
    assert_eq!(
        keys,
        [
            key(1, 0),
            key(1, 1),
            key(1, 2),
            key(2, 0),
            key(2, 1),
            key(2, 2)
        ]
    );
    assert_eq!(layer_keys(1, 0, 3).count(), 0);
}

#[test]
fn pick_step_stops_at_room_and_undoes_overshoot() {
    assert_eq!(pick_step(1, 3), PickStep::More);
    assert_eq!(pick_step(3, 3), PickStep::Stop);
    assert_eq!(pick_step(1, 0), PickStep::UndoLastAndStop);
}

#[test]
fn ahead_stamps_leave_the_next_layer_newest() {
    let keys = ahead_stamps(3, 5, 2);
    assert_eq!(keys, [key(4, 0), key(4, 1), key(3, 0), key(3, 1)]);
    assert!(ahead_stamps(5, 5, 2).is_empty());
}
