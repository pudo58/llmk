use super::kv_step;

#[test]
fn the_kv_step_follows_the_square_root_rule() {
    // Qwen4: 10 lớp attention, mỗi vị trí 512 f32 cho K và 512 cho V.
    assert_eq!(kv_step(10 * 512 * 8), 2048);
    // K/V mỗi vị trí nặng gấp 4 thì nấc còn một nửa.
    assert_eq!(kv_step(40 * 512 * 8), 1024);
    // Hai đầu bị chặn.
    assert_eq!(kv_step(1), 4096);
    assert_eq!(kv_step(0), 4096);
    assert_eq!(kv_step(usize::MAX), 256);
}
