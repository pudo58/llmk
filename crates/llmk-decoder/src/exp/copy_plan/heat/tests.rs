use super::*;

fn key(layer: u32, expert: u32) -> ExpertKey {
    ExpertKey { layer, expert }
}

fn heat(entries: &[(ExpertKey, (u32, usize))]) -> Heat {
    Heat {
        map: entries.iter().copied().collect(),
    }
}

#[test]
fn candidates_leave_one_layer_and_break_ties_like_warm() {
    let heat = heat(&[
        (key(0, 0), (4, 1)),
        (key(0, 1), (1, 9)),
        (key(1, 0), (2, 7)),
        (key(1, 1), (2, 7)),
        (key(2, 0), (2, 6)),
    ]);
    assert!(heat.candidates(6, 2).is_empty());
    assert!(heat.candidates(2, 2).is_empty());
    assert_eq!(heat.candidates(4, 2), [key(1, 1), key(0, 0)]);
}

#[test]
fn follow_sorts_by_the_given_order_and_puts_strangers_first() {
    let mut keys = [key(0, 1), key(0, 2), key(0, 3), key(0, 4)];
    follow(&mut keys, &[key(0, 4), key(1, 1), key(0, 1)]);
    assert_eq!(keys, [key(0, 2), key(0, 3), key(0, 4), key(0, 1)]);
}

#[test]
fn record_counts_every_id_and_keeps_the_latest_position() {
    let mut h = Heat::default();
    h.record(1, 0, 4, &[3, 7]);
    h.record(1, 2, 4, &[7]);
    h.record(0, 2, 4, &[3]);
    assert_eq!(h.map[&key(1, 3)], (1, 1));
    assert_eq!(h.map[&key(1, 7)], (2, 9));
    assert_eq!(h.map[&key(0, 3)], (1, 8));
}

#[test]
fn finish_orders_cold_to_hot_then_by_last_use() {
    let mut h = heat(&[
        (key(0, 0), (4, 1)),
        (key(0, 1), (1, 9)),
        (key(1, 0), (2, 7)),
        (key(1, 1), (2, 7)),
        (key(2, 0), (2, 6)),
    ]);
    let lists = h.finish(3);
    assert_eq!(lists.keys, [key(1, 0), key(1, 1), key(0, 0)]);
    assert_eq!(lists.all.len(), 5);
    assert_eq!(lists.all[0], key(0, 0));
    assert_eq!(lists.all[4], key(0, 1));
    assert!(h.map.is_empty());
    assert!(h.finish(3).keys.is_empty());
}

#[test]
fn keep_warm_reads_gpu_miss_only_after_cheaper_checks() {
    let mut asked = false;
    assert!(!keep_warm(
        false,
        128,
        300,
        256,
        true,
        || {
            asked = true;
            true
        },
        true
    ));
    assert!(!asked);
    assert!(keep_warm(true, 128, 300, 256, true, || true, true));
    assert!(!keep_warm(true, 128, 256, 256, true, || true, true));
    assert!(!keep_warm(true, 0, 300, 256, true, || true, true));
    assert!(!keep_warm(true, 128, 300, 256, true, || true, false));
}

#[test]
fn tails_cut_from_the_hot_end() {
    let keys: Vec<ExpertKey> = (0..100).map(|e| key(0, e)).collect();
    assert_eq!(hot_tail(&keys, 0).len(), 0);
    assert_eq!(hot_tail(&keys, 3), &keys[97..]);
    assert_eq!(ram_tail(&keys, 64).len(), 0);
    assert_eq!(ram_tail(&keys, 65), &keys[99..]);
    assert_eq!(ram_tail(&keys, 1000).len(), 100);
}

#[test]
fn hottest_is_the_tail_of_the_final_warm_list() {
    let mut heat = Heat::default();
    for t in 0..6 {
        for e in 0..=t as u32 {
            heat.record(0, t, 2, &[e]);
        }
        heat.record(1, t, 2, &[t as u32 % 2]);
    }
    let part = heat.hottest(3);
    assert_eq!(heat.hottest(100).len(), 8);
    let last = heat.finish(100).keys;
    assert_eq!(part, last[last.len() - 3..]);
}
