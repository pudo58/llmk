/// Bản xếp làn thiếu vị trí ở giữa thì không được nối tiếp, kể cả khi nối lại trúng khối cuối.
#[test]
fn lanes_with_a_gap_stay_short() {
    let row = [1.0f32; 4];
    let mut lanes = Vec::new();
    for p in 0..10 {
        super::push_lanes(&mut lanes, &row, p, 2);
    }
    assert_eq!(lanes.len(), 2 * 4 * 8);
    // Bỏ khối dở như `KvLate::finish`, rồi ghi tiếp từ các vị trí sau.
    lanes.truncate(4 * 8);
    let whole = lanes.clone();
    for p in [10, 15, 16, 40] {
        super::push_lanes(&mut lanes, &row, p, 2);
        assert_eq!(lanes, whole, "vị trí {p}");
    }
    // Lùi về đúng mép khối thì nối lại được.
    super::push_lanes(&mut lanes, &row, 8, 2);
    assert_eq!(lanes.len(), 2 * 4 * 8);
}

/// D5: cuộn chuỗi về điểm đánh dấu phải trả mọi phần host (token, K/V, khoá indexer, khoá
/// khối, `k_lanes`, lịch sử PLE) về đúng như lúc đánh dấu, ở mọi slot attention. Riêng
/// `k_lanes` còn phải xoá làn của khối cuối dở dang, để ghi lại các vị trí đó cho kết quả
/// như chưa từng ghi. Giữ nhóm cuối của `idx_lanes`.
#[test]
fn rewind_restores_host_state() {
    use super::super::state::ExpState;
    const HEAD: usize = 2;
    const KV: usize = 2 * HEAD;
    const SLOTS: usize = 2;
    let push = |st: &mut ExpState, p: usize, salt: f32| {
        for slot in 0..SLOTS {
            let k: Vec<f32> = (0..KV)
                .map(|c| (slot * 1000 + p * KV + c) as f32 + salt)
                .collect();
            st.k_cache[slot].extend_from_slice(&k);
            st.v_cache[slot].extend(k.iter().map(|v| -v));
            st.idx_k[slot].push(p as f32 + salt);
            if p % 4 == 3 {
                st.idx_blk[slot].push(p as f32 + salt);
            }
            super::push_lanes(&mut st.k_lanes[slot], &k, p, HEAD);
        }
        st.tokens.push(p as u32);
        st.ple_hist[0][p % 3] = p as f32 + salt;
    };
    let empty = || ExpState {
        tokens: Vec::new(),
        residual: Vec::new(),
        linear_slot: Vec::new(),
        attn_slot: vec![Some(0), Some(1)],
        ssm_s: Vec::new(),
        ssm_conv: Vec::new(),
        k_cache: vec![Vec::new(); SLOTS],
        v_cache: vec![Vec::new(); SLOTS],
        idx_k: vec![Vec::new(); SLOTS],
        idx_blk: vec![Vec::new(); SLOTS],
        idx_lanes: vec![vec![1.0]; SLOTS],
        k_lanes: vec![Vec::new(); SLOTS],
        ple_hist: vec![vec![0.0; 3]],
        long: None,
        compress: 4,
    };
    type Snap = (Vec<u32>, [Vec<Vec<f32>>; 6]);
    let snap = |st: &ExpState| -> Snap {
        (
            st.tokens.clone(),
            [
                st.k_cache.clone(),
                st.v_cache.clone(),
                st.idx_k.clone(),
                st.idx_blk.clone(),
                st.k_lanes.clone(),
                st.ple_hist.clone(),
            ],
        )
    };
    let built = |n: usize| {
        let mut st = empty();
        for p in 0..n {
            push(&mut st, p, 0.0);
        }
        st
    };
    for kept in 0..=16usize {
        for extra in [1usize, 3, 8, 11, 15] {
            let tag = format!("kept={kept} extra={extra}");
            let mut st = built(kept);
            let at = snap(&st);
            let packed = vec![-0.0_f32; 2 * 128 * 8];
            st.idx_lanes[0].clone_from(&packed);
            let mark = st.mark();
            assert_eq!(mark.loose[0], st.idx_k[0][kept / 4 * 4..], "{tag}");
            for p in kept..kept + extra {
                push(&mut st, p, 0.5);
            }
            st.idx_lanes[0][128 * 8..].fill(0.5);
            st.idx_lanes[0].extend([0.75; 128 * 8]);
            st.rewind(&mark, KV);
            assert_eq!(snap(&st), at, "{tag}");
            assert_eq!(st.idx_lanes[1], [1.0], "{tag}");
            assert!(
                st.idx_lanes[0]
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(packed.iter().map(|x| x.to_bits())),
                "{tag}"
            );
            // Ghi lại các vị trí đã bỏ bằng giá trị khác: phải trùng chuỗi ghi một mạch.
            for p in kept..kept + extra {
                push(&mut st, p, 0.0);
            }
            let fresh = built(kept + extra);
            assert_eq!(snap(&st), snap(&fresh), "{tag}");
            // Cuộn lần hai từ giữa chuỗi đã ghi lại.
            let mark = st.mark();
            for p in kept + extra..kept + extra + 3 {
                push(&mut st, p, 0.25);
            }
            st.rewind(&mark, KV);
            assert_eq!(snap(&st), snap(&fresh), "{tag} lần hai");
        }
    }
}

#[test]
fn incremental_indexer_matches_full_packing() {
    let keys: Vec<f32> = (0..128 * 35).map(|x| x as f32).collect();
    let mut lanes = Vec::new();
    for n in [1, 7, 8, 9, 16, 17, 31, 35] {
        pack_indexer(&mut lanes, &keys, n);
        let mut full = Vec::new();
        pack_indexer(&mut full, &keys, n);
        assert_eq!(lanes, full);
    }
}

#[test]
fn partial_selection_matches_full_sort_with_ties_and_tail() {
    for n in [2049, 2052, 4095, 4096, 4101] {
        for c in [2, 4, 16, 128] {
            let scores: Vec<_> = (0..n / c).map(|i| ((i * 13) % 23) as f32).collect();
            let mut order: Vec<_> = (0..n / c).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            order.truncate(2048 / c);
            order.sort_unstable();
            let expected: Vec<_> = order
                .into_iter()
                .flat_map(|b| b * c..(b + 1) * c)
                .chain(n / c * c..n)
                .collect();
            assert_eq!(select_blocks(&scores, n, c, 2048), expected);
        }
    }
}

#[test]
fn indexer_packed_matches_causal_prefixes() {
    let vals: Vec<f32> = (0..128 * 19)
        .map(|i| ((i * 73 + i / 13) % 197) as f32 / 99. - 1.)
        .collect();
    let mut packed = vec![0.; 128 * 24];
    for (b, key) in vals.as_chunks::<128>().0.iter().enumerate() {
        for (d, &v) in key.iter().enumerate() {
            packed[(b / 8 * 128 + d) * 8 + b % 8] = v;
        }
    }
    let q = &vals[51..51 + 512];
    for blocks in [1, 7, 8, 9, 17, 19] {
        let got = super::indexer_scores(q, &packed, blocks);
        for (s, k) in got.iter().zip(vals.as_chunks::<128>().0) {
            let want = q
                .as_chunks::<128>()
                .0
                .iter()
                .map(|h| super::dot(h, k).max(0.))
                .sum::<f32>()
                * (1. / 128f32.sqrt());
            assert_eq!(s.to_bits(), want.to_bits());
        }
    }
}

use super::*;

#[test]
fn dot_lanes_matches_dot_bitwise() {
    let n = 256;
    let a: Vec<f32> = (0..n)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
        .collect();
    let rows: Vec<Vec<f32>> = (0..DOT_LANES)
        .map(|j| {
            (0..n)
                .map(|i| (((i * 53 + j * 17) % 97) as f32 - 48.0) * 0.021)
                .collect()
        })
        .collect();
    let refs: [&[f32]; DOT_LANES] = std::array::from_fn(|j| rows[j].as_slice());
    let got = dot_lanes(&a, &refs);
    for (g, row) in got.iter().zip(&rows) {
        assert_eq!(g.to_bits(), dot(&a, row).to_bits());
    }
    let mut blk = vec![0f32; n * DOT_LANES];
    for (j, row) in rows.iter().enumerate() {
        for (i, &val) in row.iter().enumerate() {
            blk[i * DOT_LANES + j] = val;
        }
    }
    assert_eq!(dot_block(&a, &blk).map(f32::to_bits), got.map(f32::to_bits));
    let mut lanes = Vec::new();
    for (j, row) in rows.iter().enumerate() {
        push_lanes(&mut lanes, row, j, n);
    }
    assert_eq!(lanes, blk);
    let zeros = vec![0f32; n];
    let neg: Vec<f32> = vec![-0.0; n];
    let zr: [&[f32]; DOT_LANES] = std::array::from_fn(|_| neg.as_slice());
    assert_eq!(
        dot_lanes(&zeros, &zr)[0].to_bits(),
        dot(&zeros, &neg).to_bits()
    );
}

#[test]
fn short_context_keeps_every_position() {
    let scores = [0.0, 1.0, 2.0];
    assert_eq!(
        select_blocks(&scores, 10, 4, 2048),
        (0..10).collect::<Vec<_>>()
    );
}

#[test]
fn keeps_top_blocks_and_the_tail() {
    let scores = [0.1, 5.0, 0.2, 4.0, 0.0];
    let got = select_blocks(&scores, 22, 4, 8);
    assert_eq!(got, vec![4, 5, 6, 7, 12, 13, 14, 15, 20, 21]);
}

#[test]
fn a_sink_takes_its_share_of_the_mass() {
    let mut scores = [1.0f32, 2.0];
    softmax_with(&mut scores, Some(2.0));
    let total = 1f32.exp() + 2.0 * 2f32.exp();
    for (got, want) in scores.iter().zip([1f32, 2.0]) {
        assert!((got - want.exp() / total).abs() < 1e-6);
    }
}
