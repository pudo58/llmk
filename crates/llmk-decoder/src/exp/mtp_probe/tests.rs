use super::*;

#[test]
fn top_two_keeps_first_id_and_runner_up() {
    for (logits, id, margin) in [
        ([-1.0, -3.0, -2.0], 0, 1.0),
        ([2.0, 5.0, 4.5], 1, 0.5),
        ([3.0, 1.0, 5.0], 2, 2.0),
        ([1.0, 4.0, 4.0], 1, 0.0),
        ([2.0, 2.0, 3.0], 2, 1.0),
    ] {
        let guess = top_two(&logits);
        assert_eq!((guess.id, guess.margin), (id, margin));
    }
}
