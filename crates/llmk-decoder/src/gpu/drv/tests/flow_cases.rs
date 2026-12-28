//! Cổng trên card của token chạy liền so với công thức host.

use super::*;

use crate::gpu::{sigmoid_exact, softplus_exact};

/// `[g, beta]` như đường đợi host (`rt::delta`).
fn host(ba: f32, soft: f32, dt: f32, a: f32) -> [f32; 2] {
    [softplus_exact(soft + dt) * a, sigmoid_exact(ba)]
}

#[test]
fn flow_gate_matches_host_bits() {
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    const N: usize = 1000;
    const HC: usize = 4;
    dev.hcb = dev.alloc(4096).unwrap();
    dev.hcb_cap = 4096;
    dev.hc_shape = (0, 0, HC, 0);
    let [ba, dt, a, out, gain] = [2 * N, N, N, 2 * N, HC].map(|n| dev.alloc(n * 4).unwrap());
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = |lo: f32, hi: f32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        lo + (hi - lo) * ((seed >> 40) as f32 / (1u64 << 24) as f32)
    };
    let mut bad = 0usize;
    for round in 0..400 {
        // Khoảng thật, khoảng rộng, sát 0, và vùng `exp` dưới ngưỡng f32 thường.
        let span = [8.0f32, 100.0, 1e-3, 30.0][round % 4];
        let mut x: Vec<f32> = (0..2 * N).map(|_| next(-span, span)).collect();
        x[0] = 0.0;
        x[1] = -0.0;
        x[N] = 20.0;
        x[N + 1] = -104.0;
        let d: Vec<f32> = (0..N)
            .map(|i| if i < 2 { 0.0 } else { next(-4.0, 1.0) })
            .collect();
        let s: Vec<f32> = (0..N).map(|_| next(-2.0, 2.0)).collect();
        let inj: Vec<f32> = (0..HC).map(|_| next(-span, span)).collect();
        for (ptr, v) in [(ba, &x), (dt, &d), (a, &s), (dev.hcb, &inj)] {
            dev.upload(ptr, f32_bytes(v)).unwrap();
        }
        dev.flow_gate([ba, dt, a, out], N, gain).unwrap();
        let mut got = vec![0f32; 2 * N];
        dev.finish_into(out, &mut got).unwrap();
        for i in 0..N {
            let [g, beta] = host(x[i], x[N + i], d[i], s[i]);
            bad += usize::from(got[i].to_bits() != g.to_bits());
            bad += usize::from(got[N + i].to_bits() != beta.to_bits());
        }
        let mut gains = [0f32; HC];
        dev.finish_into(gain, &mut gains).unwrap();
        for (g, &x) in gains.iter().zip(&inj) {
            // Windows: `math::sigmoid` của `gains_of` trùng bit với `sigmoid_exact`.
            let want = 2.0 * sigmoid_exact(x);
            bad += usize::from(g.to_bits() != want.to_bits());
        }
    }
    assert_eq!(bad, 0);
    for ptr in [ba, dt, a, out, gain] {
        dev.free_ptr(ptr);
    }
}

/// `plain_step` trùng bit với `comb_rms` khi gain bằng 1, ở residual lẫn đầu ra.
#[test]
fn plain_step_matches_the_two_pass_kernel() {
    use llmk_consts::decoder::gpu::kernel::K_PLAIN_STEP;
    let Some(mut dev) = open_or_skip() else {
        return;
    };
    let wave = |n: usize, step: f32| -> Vec<f32> {
        (0..n).map(|i| (i as f32 * step).sin() * 3.0).collect()
    };
    for hidden in [256, 1536, 2048, 3584, 4096, 8192] {
        let mut put = |data: &[f32]| {
            let ptr = dev.alloc(data.len() * 4).unwrap();
            dev.upload(ptr, f32_bytes(data)).unwrap();
            ptr
        };
        let (mut src, mut norm) = (put(&wave(hidden, 0.37)), put(&wave(hidden, 0.011)));
        let old = wave(hidden, 1.93);
        let (mut a, mut b) = (put(&old), put(&old));
        let (mut out_a, mut out_b) = (put(&old), put(&old));
        let mut one = put(&[1.0; 4]);
        let (mut none, mut len, mut eps) = (0u64, hidden as u32, 1e-6f32);
        let mut args = args![src, none, one, a, norm, out_a, len, eps];
        let two_pass = dev.kernels[K_COMB_RMS];
        dev.enqueue(two_pass, 1, 256, &mut args).unwrap();
        let mut args = args![src, b, norm, out_b, len, eps];
        let step = dev.kernels[K_PLAIN_STEP];
        dev.enqueue(step, 1, 256, &mut args).unwrap();
        let mut bits = |ptr: u64| {
            let mut row = vec![0f32; hidden];
            dev.read_f32(ptr, &mut row).unwrap();
            row.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        assert_eq!(bits(a), bits(b), "{hidden}");
        assert_eq!(bits(out_a), bits(out_b), "{hidden}");
        for ptr in [src, norm, a, b, out_a, out_b, one] {
            dev.free_ptr(ptr);
        }
    }
}
