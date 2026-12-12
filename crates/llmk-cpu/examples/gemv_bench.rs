//! Đo GEMV với các shape decode Qwen4-35B-A3B: `cargo run --release -p llmk-cpu --example gemv_bench`.

use std::time::Instant;

use llmk_cpu::{GemvDType, WorkerPool, gemv};

fn block_bytes(ty: GemvDType) -> (usize, usize) {
    match ty {
        GemvDType::Q4K => (256, 144),
        GemvDType::Q6K => (256, 210),
        _ => unreachable!(),
    }
}

fn weights(ty: GemvDType, rows: usize, cols: usize) -> Vec<u8> {
    let (qk, bb) = block_bytes(ty);
    let n = rows * cols / qk * bb;
    let mut state = 0x9e37_79b9_u32;
    let mut out = vec![0u8; n];
    for b in &mut out {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        *b = state as u8;
    }
    // f16 scale hợp lệ (0x2c00 ≈ 0.0625) để tránh NaN/denormal.
    for blk in out.chunks_mut(bb) {
        match ty {
            GemvDType::Q4K => {
                blk[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x2c00u16.to_le_bytes());
            }
            GemvDType::Q6K => blk[208..210].copy_from_slice(&0x2c00u16.to_le_bytes()),
            _ => {}
        }
    }
    out
}

fn bench(pool: &WorkerPool, name: &str, ty: GemvDType, rows: usize, cols: usize) {
    let w = weights(ty, rows, cols);
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).sin()).collect();
    let mut y = vec![0f32; rows];
    let iters = (200_000_000 / w.len()).clamp(20, 5000);
    pool.install(|| {
        for _ in 0..10 {
            gemv(ty, &w, rows, cols, &x, &mut y).unwrap();
        }
        let t = Instant::now();
        for _ in 0..iters {
            gemv(ty, &w, rows, cols, &x, &mut y).unwrap();
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let gbs = w.len() as f64 / (us * 1e-6) / 1e9;
        println!(
            "{name:<28} {rows:>6}x{cols:<6} {:>7.1} KiB  {us:>8.1} us  {gbs:>6.1} GB/s",
            w.len() as f64 / 1024.0
        );
    });
}

fn main() {
    let threads: usize = std::env::var("LLMK_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let pool = WorkerPool::new(threads);
    println!("threads={threads}");
    // Một job rỗng: chi phí đánh thức pool.
    pool.install(|| {
        let t = Instant::now();
        let n = 20_000;
        for _ in 0..n {
            pool.join_n(threads, &|_| {});
        }
        println!(
            "empty join_n                 {:>8.1} us",
            t.elapsed().as_secs_f64() * 1e6 / n as f64
        );
    });
    bench(&pool, "hc_down_inject q4k", GemvDType::Q4K, 260, 8192);
    bench(&pool, "hc_ffn_down_inject q6k", GemvDType::Q6K, 260, 8192);
    bench(&pool, "hc_up q4k", GemvDType::Q4K, 8192, 256);
    bench(&pool, "attn_qkv_gate q6k", GemvDType::Q6K, 12288, 2048);
    bench(&pool, "ssm_out q4k", GemvDType::Q4K, 2048, 4096);
    bench(&pool, "expert gate q4k", GemvDType::Q4K, 512, 2048);
    bench(&pool, "expert down q6k", GemvDType::Q6K, 2048, 512);
    bench(&pool, "lm_head q6k", GemvDType::Q6K, 248320, 2048);
}
