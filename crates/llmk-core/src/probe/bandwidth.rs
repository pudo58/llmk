use std::time::{Duration, Instant};

pub fn ram_read_bytes_per_sec(buf_len: usize) -> f64 {
    let len = buf_len.max(8) & !7;
    let buf = vec![0xA5u8; len];
    let start = Instant::now();
    let mut reps = 0u32;
    let mut acc = 0u64;
    loop {
        acc = acc.wrapping_add(sum_chunks(&buf));
        reps += 1;
        if reps >= 2 && start.elapsed() >= Duration::from_millis(200) {
            break;
        }
        if reps >= 64 {
            break;
        }
    }
    std::hint::black_box(acc);
    let seconds = start.elapsed().as_secs_f64().max(1e-9);
    (reps as f64) * (len as f64) / seconds
}

fn sum_chunks(buf: &[u8]) -> u64 {
    buf.as_chunks::<8>().0.iter().fold(0u64, |acc, chunk| {
        acc.wrapping_add(u64::from_le_bytes(*chunk))
    })
}
