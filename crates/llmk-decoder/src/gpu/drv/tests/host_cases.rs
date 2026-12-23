//! Chép qua `host_copy`: hai chiều, độ dài lẻ, và không ghi quá đích.

use super::*;

#[test]
fn host_copy_round_trips_and_keeps_the_bytes_after_the_end() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    const ROOM: usize = 40_000;
    let ptr = dev.alloc(ROOM * 4).unwrap();
    let mut seed = 12345u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f32::from_bits(seed & 0x7f7f_ffff)
    };
    let guard: Vec<f32> = (0..ROOM).map(|_| next()).collect();
    for words in [1usize, 2, 3, 4, 5, 255, 1023, 1024, 1025, 4097, 33_333] {
        dev.upload(ptr, f32_bytes(&guard)).unwrap();
        let src: Vec<f32> = (0..words).map(|_| next()).collect();
        dev.htod_bulk(ptr, f32_bytes(&src)).unwrap();
        let mut all = vec![0f32; ROOM];
        dev.read_f32(ptr, &mut all).unwrap();
        assert_eq!(f32_bytes(&all[..words]), f32_bytes(&src), "{words} từ");
        assert_eq!(f32_bytes(&all[words..]), f32_bytes(&guard[words..]));

        let host = dev.bulk_room((words + 4) * 4).unwrap();
        // SAFETY: `bulk_room` trả chừng ấy byte ghim, không lệnh nào khác dùng.
        let seen = unsafe { std::slice::from_raw_parts_mut(host as *mut f32, words + 4) };
        seen.fill(-1.);
        dev.host_copy(host as u64, ptr, words * 4).unwrap();
        dev.stream_sync().unwrap();
        assert_eq!(f32_bytes(&seen[..words]), f32_bytes(&src));
        assert_eq!(seen[words..], [-1.; 4]);
    }
    // Vượt cả vòng khối: khối cũ chỉ dùng lại sau khi lệnh đọc nó xong.
    let big: Vec<f32> = (0..ROOM).map(|i| i as f32).collect();
    for turn in 0..=400 {
        let from = turn % 7;
        dev.htod_bulk(ptr, f32_bytes(&big[from..])).unwrap();
    }
    let mut got = vec![0f32; ROOM - 400 % 7];
    dev.read_f32(ptr, &mut got).unwrap();
    assert_eq!(got, big[400 % 7..]);
    dev.free_ptr(ptr);
}
