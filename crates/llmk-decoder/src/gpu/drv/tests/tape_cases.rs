//! Băng ghi: phát lại bằng graph phải cho đúng kết quả của từng lệnh, kể cả khi dữ liệu hay tham số
//! đổi giữa các đoạn.

use super::*;

/// Ba kernel và một lệnh chép trên vùng `[x | y]`, `n` f32 mỗi phần.
fn chain(dev: &mut Device, x: u64, y: u64, n: usize) {
    dev.launch_silu(x, n).unwrap();
    dev.dtod(y, x, n * 4).unwrap();
    dev.launch_silu(y, n).unwrap();
    dev.launch_silu(y, n).unwrap();
}

#[test]
fn a_replayed_tape_matches_single_launches() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    const N: usize = 512;
    let ptr = dev.alloc(N * 16).unwrap();
    let (a, b) = (ptr, ptr + (N * 8) as u64);
    let mut run = |tape: bool, at: u64, n: usize, seed: usize| {
        let data: Vec<f32> = (0..N).map(|i| ((i * 7 + seed) % 41) as f32 - 20.).collect();
        dev.tape_run(tape).unwrap();
        dev.htod_bytes(at, f32_bytes(&data)).unwrap();
        dev.htod_bytes(at + (N * 4) as u64, f32_bytes(&data))
            .unwrap();
        chain(&mut dev, at, at + (N * 4) as u64, n);
        dev.tape_run(false).unwrap();
        let mut got = vec![0f32; 2 * N];
        dev.stream_sync().unwrap();
        dev.read_f32(at, &mut got).unwrap();
        let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        (bits, dev.tape_stats())
    };
    // Cùng địa chỉ và cỡ nhưng dữ liệu khác, rồi đổi địa chỉ, rồi đổi cỡ.
    let mut last = (0, 0);
    for (round, &(at, n)) in [(a, N); 4]
        .iter()
        .chain(&[(b, N); 3])
        .chain(&[(a, 128); 3])
        .enumerate()
    {
        let want = run(false, at, n, round).0;
        let (got, stats) = run(true, at, n, round);
        assert!(got == want, "vòng {round}");
        last = stats;
    }
    // Mỗi đoạn dựng graph ở lần gặp thứ hai. Driver không có graph thì mọi lệnh vẫn chạy.
    assert!(last == (3, 7) || last == (0, 0), "{last:?}");
    dev.free_ptr(ptr);
}
