use super::*;

/// Đường cũ của `step::route` trước khi tách, viết lại làm đối chứng.
fn old_route(k: usize, logits: &mut [f32]) -> Vec<u32> {
    softmax(logits);
    let mut picked = vec![0u32; k];
    top_k_indices(logits, k, &mut picked).unwrap();
    let mut mass = 0.0f32;
    for &id in &picked {
        mass += logits[id as usize];
    }
    if mass > 0.0 {
        for &id in &picked {
            logits[id as usize] /= mass;
        }
    }
    picked
}

fn row(seed: u32, e: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..e)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s % 2001) as f32 / 250.0 - 4.0
        })
        .collect()
}

#[test]
fn softmax_norm_is_bit_identical_to_the_old_route() {
    for (e, k) in [
        (256, 8),
        (128, 4),
        (128, 8),
        (256, 4),
        (257, 4),
        (4, 4),
        (1, 1),
    ] {
        for seed in 0..20 {
            let mut a = row(seed, e);
            let mut b = a.clone();
            let want = old_route(k, &mut a);
            let mut got = vec![0u32; k];
            select_row(RouterSpec::softmax_norm(), &mut b, &mut got).unwrap();
            assert_eq!(got, want, "e={e} k={k} seed={seed}");
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&b), bits(&a));
        }
    }
}

#[test]
fn ties_pick_low_ids_and_flat_rows_split_evenly() {
    let mut z = vec![0.0f32; 128];
    let mut picked = [0u32; 4];
    select_row(RouterSpec::softmax_norm(), &mut z, &mut picked).unwrap();
    assert_eq!(picked, [0, 1, 2, 3]);
    assert!(picked.iter().all(|&id| z[id as usize] == 0.25));
    let mut z = vec![0.0f32; 128];
    let raw = RouterSpec {
        score: RouterScore::Softmax,
        norm_topk: false,
    };
    select_row(raw, &mut z, &mut picked).unwrap();
    assert_eq!(z[0], 1.0 / 128.0);
    let mut z = vec![0.0f32; 128];
    let sig = RouterSpec {
        score: RouterScore::Sigmoid,
        norm_topk: false,
    };
    select_row(sig, &mut z, &mut picked).unwrap();
    assert_eq!((picked, z[0]), ([0, 1, 2, 3], 0.5));
}

#[test]
fn ranks_follow_the_transformed_score() {
    // Hai logit cuối tròn về 0 sau softmax F32: hạng 4 lấy ID 3 dù logit ID 4 cao hơn.
    let mut l = [0.0f32, -1.0, -2.0, -200.0, -150.0];
    let mut picked = [0u32; 4];
    select_row(RouterSpec::softmax_norm(), &mut l, &mut picked).unwrap();
    assert_eq!(picked, [0, 1, 2, 3]);
    let mut l = vec![0.0f32; 128];
    l[127] = 3.0;
    l[5] = 1.0;
    select_row(RouterSpec::softmax_norm(), &mut l, &mut picked).unwrap();
    assert_eq!(picked, [127, 5, 0, 1]);
}

#[test]
fn packed_route_reads_back_through_routed() {
    let mut scores = vec![0.0f32; 257];
    scores[256] = 0.75;
    scores[3] = 0.25;
    let rb = pack_route(&[256, 3], &scores);
    let r = Routed::new(&rb, 2);
    assert_eq!(r.ids(), [256, 3]);
    assert_eq!((r.weight(0), r.weight(1)), (0.75, 0.25));
    assert_eq!(r.hit_count(), 0);
    assert_eq!(r.miss_slots().count(), 2);
    assert!(rb[2..ROUTE_SLOTS].iter().all(|&w| w == 0));
}
