use super::*;

fn all_on() -> Toggles {
    Toggles {
        gpu_route: true,
        hc_batch: true,
        hc_mma: None,
        idx_batch: true,
        dense_gemm: true,
        deltanet: true,
        route_batch: true,
        comb_batch: true,
    }
}

type Old = (bool, bool, u8, bool, bool, bool, bool, bool);

/// Công thức trước khi tách, viết lại nguyên văn làm đối chứng.
fn old(gpu: bool, shape8: bool, t: Toggles) -> Old {
    let gpu_route = gpu && (t.gpu_route && shape8);
    let hc_batch = gpu_route && t.hc_batch;
    let hc_mma = if hc_batch {
        super::super::hc_mma_mode_from(t.hc_mma)
    } else {
        0
    };
    (
        gpu_route,
        hc_batch,
        hc_mma,
        hc_batch && t.idx_batch,
        gpu_route && t.dense_gemm,
        gpu_route && t.deltanet,
        hc_batch && t.route_batch,
        gpu_route && t.comb_batch,
    )
}

#[test]
fn matches_the_old_formula_for_every_toggle() {
    for bits in 0u32..1 << 10 {
        let b = |i: u32| bits >> i & 1 == 1;
        let t = Toggles {
            gpu_route: b(0),
            hc_batch: b(1),
            hc_mma: if b(2) { Some(9) } else { Some(3) },
            idx_batch: b(3),
            dense_gemm: b(4),
            deltanet: b(5),
            route_batch: b(6),
            comb_batch: b(7),
        };
        let f = batch_flags(b(8), b(9), t);
        let got = (
            f.gpu_route,
            f.hc_batch,
            f.hc_mma,
            f.idx_batch,
            f.ple_batch,
            f.delta_batch,
            f.route_batch,
            f.combine_batch,
        );
        assert_eq!(got, old(b(8), b(9), t), "bits={bits:#b}");
        assert_eq!(f.verify_chunk, f.gpu_route);
        assert_eq!(f.prefill == Prefill::Fixed, f.gpu_route);
    }
}

#[test]
fn other_router_shapes_get_no_batch_path_yet() {
    let f = batch_flags(true, false, all_on());
    assert_eq!(f.prefill, Prefill::Off);
    assert!(!f.verify_chunk && !f.hc_batch && !f.delta_batch && !f.combine_batch);
    let f = batch_flags(true, true, all_on());
    assert_eq!(f.prefill, Prefill::Fixed);
    assert_eq!(f.hc_mma, super::super::HC_MMA_DEFAULT);
}
