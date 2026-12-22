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
