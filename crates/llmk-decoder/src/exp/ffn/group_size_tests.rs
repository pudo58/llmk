use super::group_size;
use crate::gpu::GROUP_MAX;

#[test]
fn group_size_defaults_to_max_and_clamps() {
    assert_eq!(GROUP_MAX, 3);
    assert_eq!(group_size(None), 3);
    assert_eq!(group_size(Some(0)), 0);
    assert_eq!(group_size(Some(1)), 1);
    assert_eq!(group_size(Some(2)), 2);
    assert_eq!(group_size(Some(3)), 3);
    assert_eq!(group_size(Some(9)), 3);
}

#[test]
fn registry_default_matches_code_default() {
    assert_eq!(
        llmk_env::GPU_MOE_GROUP.default.parse::<usize>().ok(),
        Some(group_size(None))
    );
}
