use super::*;

#[test]
fn argmax_picks_largest_logit() {
    assert_eq!(argmax_greedy(&[0.1, 0.9, 0.2]), 1);
}

#[test]
fn dump_reports_unwritable_destination() {
    let err = append_logits(&std::env::temp_dir(), &[1.0]).unwrap_err();
    assert!(err.to_string().contains("LLMK_LOGITS_DUMP"));
}
