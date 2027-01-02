use super::*;

fn how(temperature: f32, top_p: f32, top_k: usize) -> Sampling {
    Sampling {
        temperature,
        top_p,
        top_k,
        seed: 7,
        lock: 0,
    }
}

/// Tần suất từng token sau `n` lần chọn ở các vị trí liên tiếp.
fn rates(s: &Sampling, logits: &[f32], n: usize) -> Vec<f64> {
    let mut hits = vec![0u32; logits.len()];
    for at in 0..n {
        hits[s.pick(logits, &[], at) as usize] += 1;
    }
    hits.iter().map(|&h| f64::from(h) / n as f64).collect()
}

fn near(got: &[f64], want: &[f64]) {
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 0.01, "{got:?} != {want:?}");
    }
}

#[test]
fn unrestricted_filtered_sampling_keeps_the_only_legal_token() {
    assert_eq!(how(1., 1., 0).pick_from(vec![(0., 42)], &[], 0), 42);
}

#[test]
fn rates_follow_the_softmax() {
    let probs = [0.5f64, 0.25, 0.15, 0.1];
    let logits = probs.map(|p| p.ln() as f32 + 3.0);
    // Hai đường lấy ứng viên (có và không có `top_k`) cho cùng phân bố.
    near(&rates(&how(1.0, 1.0, 0), &logits, 40_000), &probs);
    near(&rates(&how(1.0, 1.0, 4), &logits, 40_000), &probs);
    // Nhiệt độ 0,5 bình phương xác suất rồi chia lại.
    let sum: f64 = probs.iter().map(|p| p * p).sum();
    let sharp = probs.map(|p| p * p / sum);
    near(&rates(&how(0.5, 1.0, 0), &logits, 40_000), &sharp);
}

#[test]
fn filters_drop_the_tail() {
    let probs = [0.1f64, 0.5, 0.15, 0.25];
    let logits = probs.map(|p| p.ln() as f32);
    let two = [0.0, 2.0 / 3.0, 0.0, 1.0 / 3.0];
    near(&rates(&how(1.0, 1.0, 2), &logits, 40_000), &two);
    // 0,5 chưa đủ 0,7; thêm 0,25 thì đủ.
    near(&rates(&how(1.0, 0.7, 0), &logits, 40_000), &two);
    // `top_p` tính trên phần `top_k` còn lại: 0,5 / 0,75 đã vượt 0,6.
    let one = [0.0, 1.0, 0.0, 0.0];
    near(&rates(&how(1.0, 0.6, 2), &logits, 1_000), &one);
    near(&rates(&how(1.0, 0.0, 0), &logits, 1_000), &one);
    near(&rates(&how(0.01, 1.0, 0), &logits, 1_000), &one);
}

/// Từ vựng lớn: các đường lấy ứng viên chọn cùng token với cách xếp hết rồi lọc.
#[test]
fn large_vocab_matches_a_full_sort() {
    let mut x = 1u32;
    let logits: Vec<f32> = (0..50_000)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // Lượng tử hoá để có nhiều điểm bằng nhau.
            ((x >> 16) as f32 / 65_536.0 * 200.0).round() / 20.0
        })
        .collect();
    let mut sorted: Vec<(f32, u32)> = logits.iter().copied().zip(0..).collect();
    sorted.sort_by(by_score);
    for (temperature, top_p, top_k) in [
        (1.0, 0.95, 20),
        (1.0, 0.5, 0),
        (0.7, 0.9, 5_000),
        (2.0, 0.999, 0),
        (1.0, 0.8, 1_024),
    ] {
        let s = how(temperature, top_p, top_k);
        let weight = |v: f32| f64::from((v - sorted[0].0) / temperature).exp();
        let k = if top_k == 0 { sorted.len() } else { top_k };
        let goal = f64::from(top_p) * sorted[..k].iter().map(|t| weight(t.0)).sum::<f64>();
        let mut sum = 0.0;
        let mut nucleus = Vec::new();
        for t in &sorted[..k] {
            sum += weight(t.0);
            nucleus.push(*t);
            if sum >= goal {
                break;
            }
        }
        for at in 0..200 {
            let mut left = s.draw(at) * sum;
            let want = nucleus.iter().find(|t| {
                left -= weight(t.0);
                left < 0.0
            });
            let want = want.or(nucleus.last()).unwrap().1;
            assert_eq!(s.pick(&logits, &[], at), want, "{s:?} vị trí {at}");
        }
    }
}

#[test]
fn seed_and_position_decide_the_draw() {
    let logits = vec![0.0f32; 1_000];
    let a = how(1.0, 1.0, 0);
    let run = |s: &Sampling| {
        (0..50)
            .map(|at| s.pick(&logits, &[], at))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(&a), run(&a));
    assert_ne!(run(&a), run(&Sampling { seed: 8, ..a }));
    assert!(run(&a).windows(2).any(|w| w[0] != w[1]));
}

#[test]
fn a_locked_script_needs_near_certainty() {
    let scripts = [0u8, 1, 0, 2, 1];
    let run = |probs: [f64; 5], s: Sampling| {
        let logits = probs.map(|p| p.ln() as f32);
        let mut hits = [0u32; 5];
        for at in 0..4_000 {
            hits[s.pick(&logits, &scripts, at) as usize] += 1;
        }
        hits.map(|h| f64::from(h) / 4_000.0)
    };
    let lock = |lock, temperature, top_k| Sampling {
        lock,
        ..how(temperature, 1.0, top_k)
    };
    let mixed = [0.3, 0.4, 0.1, 0.1, 0.1];
    // Nhóm 1 chiếm một nửa: bỏ hai token đó, phần còn lại chia lại xác suất.
    let close = |got: [f64; 5], want: [f64; 5]| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 0.03, "{got:?} != {want:?}");
        }
    };
    close(run(mixed, lock(1, 1.0, 0)), [0.6, 0.0, 0.2, 0.2, 0.0]);
    close(run(mixed, lock(3, 1.0, 0)), [0.75, 0.0, 0.25, 0.0, 0.0]);
    close(run(mixed, lock(0, 1.0, 0)), mixed);
    // `top_k` tính sau khoá, và nhiệt độ 0 lấy token đứng đầu còn lại.
    close(run(mixed, lock(1, 1.0, 1)), [1.0, 0.0, 0.0, 0.0, 0.0]);
    close(run(mixed, lock(1, 0.0, 20)), [1.0, 0.0, 0.0, 0.0, 0.0]);
    close(run(mixed, lock(0, 0.0, 20)), [0.0, 1.0, 0.0, 0.0, 0.0]);
    // Model chắc chắn thì mở, và không còn token nào khác thì cũng vậy.
    let sure = [0.05, 0.5, 0.05, 0.0, 0.4];
    close(run(sure, lock(1, 1.0, 0)), sure);
    close(run(sure, lock(1, 0.0, 1)), [0.0, 1.0, 0.0, 0.0, 0.0]);
}
