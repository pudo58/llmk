use super::*;

#[test]
fn miss_path_asks_room_last() {
    let never = || -> bool { panic!("không hỏi VRAM") };
    assert_eq!(miss_path(false, 16, true, true, never), MissPath::Cpu);
    assert_eq!(miss_path(true, 0, true, true, never), MissPath::Plain);
    assert_eq!(miss_path(true, 16, false, true, never), MissPath::Plain);
    assert_eq!(miss_path(true, 16, true, false, never), MissPath::Plain);
    assert_eq!(miss_path(true, 16, true, true, || false), MissPath::Plain);
    assert_eq!(miss_path(true, 16, true, true, || true), MissPath::Overlap);
}

#[test]
fn x_rows_must_follow_each_other() {
    assert!(x_contiguous([4096u64, 4104, 4112].into_iter(), 8));
    assert!(x_contiguous([4096u64].into_iter(), 8));
    assert!(!x_contiguous([0u64, 8].into_iter(), 8));
    assert!(!x_contiguous([4096u64, 4112].into_iter(), 8));
    assert!(!x_contiguous(std::iter::empty(), 8));
}

#[test]
fn hot_threshold_is_inclusive() {
    assert!(!is_hot(15, 16));
    assert!(is_hot(16, 16));
    assert!(is_hot(0, 0));
}
