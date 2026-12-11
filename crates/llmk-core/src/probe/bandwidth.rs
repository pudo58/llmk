use std::time::{Duration, Instant};

/// Một luồng. Buffer nhỏ dùng cho test; `probe` truyền 256 MiB.
pub fn ram_read_bytes_per_sec(buf_len: usize) -> f64 {
    let len = buf_len.max(8) & !7;
    let buf = vec![0xA5u8; len];
    timed_bytes_per_sec(&buf)
}

/// Nhiều luồng, mỗi luồng một đoạn riêng, cộng tốc độ.
pub fn ram_read_mt(buf_len: usize) -> f64 {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    if threads == 1 {
        return ram_read_bytes_per_sec(buf_len);
    }
    let len = buf_len.max(threads.saturating_mul(8)).next_multiple_of(8);
    let buf = vec![0xA5u8; len];
    std::hint::black_box(sum_chunks(&buf));
    let stride = (len / threads) & !7;
    if stride == 0 {
        return timed_bytes_per_sec(&buf);
    }
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(threads);
        for i in 0..threads {
            let start = i * stride;
            let end = if i + 1 == threads {
                len
            } else {
                start + stride
            };
            let slice = &buf[start..end];
            joins.push(scope.spawn(move || timed_bytes_per_sec(slice)));
        }
        joins
            .into_iter()
            .map(|join| join.join().expect("luồng đo RAM"))
            .sum()
    })
}

fn timed_bytes_per_sec(buf: &[u8]) -> f64 {
    std::hint::black_box(sum_chunks(buf));
    let start = Instant::now();
    let mut reps = 0u32;
    let mut acc = 0u64;
    loop {
        acc = acc.wrapping_add(sum_chunks(buf));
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
    (reps as f64) * (buf.len() as f64) / seconds
}

fn sum_chunks(buf: &[u8]) -> u64 {
    buf.as_chunks::<8>().0.iter().fold(0u64, |acc, chunk| {
        acc.wrapping_add(u64::from_le_bytes(*chunk))
    })
}
