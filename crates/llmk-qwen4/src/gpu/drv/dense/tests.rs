use super::*;

#[test]
fn attention_prefix_rejects_future_indices() {
    let mut meta = Vec::new();
    assert!(attention_metadata(&mut meta, 2048, &[vec![2049]]).is_err());
    attention_metadata(&mut meta, 2048, &[vec![0, 2048], vec![0, 2049]]).unwrap();
    assert_eq!(meta[3].to_bits(), 8);
    assert_eq!(meta[7].to_bits(), 10);
}

/// Mục 4: `part_rows8` (8 head một block) ra cùng byte với `part_rows`, cả bảng partial lẫn
/// đầu ra sau `merge_rows`, với hàng causal, hàng sparse và đoạn có số vị trí lẻ.
#[test]
fn grouped_attention_matches_part_rows_bits() {
    let Some(mut dev) = super::super::tests::open_or_skip() else {
        return;
    };
    let mut seed = 0x2545_f491u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 2001) as f32 / 1000.0 - 1.0
    };
    let cases: [(usize, Vec<Vec<u32>>); 2] = [
        (3, vec![vec![], vec![0, 2], vec![], vec![1, 3, 4]]),
        (
            2046,
            vec![
                vec![],
                vec![],
                vec![1, 1024, 2048],
                (0..1950).step_by(3).collect(),
                vec![2050],
                (5..2046).collect(),
            ],
        ),
    ];
    for (base, sel_rows) in cases {
        let n = sel_rows.len();
        let rows = base + n + 1;
        let mut meta = Vec::new();
        let longest = attention_metadata(&mut meta, base, &sel_rows).unwrap();
        assert!(longest <= GROUP_CAP);
        let data = [n * 4096, rows * 512, rows * 512, n * 9216].map(|len| {
            let vals: Vec<f32> = (0..len).map(|_| next()).collect();
            let ptr = dev.alloc(len * 4).unwrap();
            dev.upload(ptr, f32_bytes(&vals)).unwrap();
            ptr
        });
        let [q, k, v, raw] = data;
        let part_len = n * 16 * 8 * 260;
        let parts = dev.alloc(part_len * 4).unwrap();
        let att = dev.alloc(n * 4096 * 4).unwrap();
        let sel = dev.alloc(meta.len() * 4).unwrap();
        dev.upload(sel, f32_bytes(&meta)).unwrap();
        let mut outs = Vec::new();
        for grouped in [false, true] {
            dev.zero_dev(parts, part_len * 4).unwrap();
            dev.attention_core_rows(n as u32, q, k, v, parts, sel, raw, att, grouped)
                .unwrap();
            let mut out = vec![0f32; n * 4096];
            dev.finish_into(att, &mut out).unwrap();
            let mut part = vec![0f32; part_len];
            dev.finish_into(parts, &mut part).unwrap();
            outs.push((out, part));
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&outs[0].1), bits(&outs[1].1), "partial base={base}");
        assert_eq!(bits(&outs[0].0), bits(&outs[1].0), "đầu ra base={base}");
        assert!(outs[0].0.iter().any(|&x| x != 0.), "đầu ra toàn 0");
        for p in [q, k, v, raw, parts, att, sel] {
            dev.free_ptr(p);
        }
    }
}

#[test]
fn split_attention_matches_prefix_and_sparse_means() {
    let Some(mut dev) = super::super::tests::open_or_skip() else {
        return;
    };
    // Q,K,gate=0 nên softmax đều, gain 1/2. Kiểm tra cả hai nhóm head
    // và các vị trí tương lai đã ghi vào KV nhưng chưa được phép đọc.
    let n = 5;
    let base = 2046;
    let sel_rows = [
        vec![],
        vec![],
        vec![1, 1024, 2048],
        (0..1950).step_by(3).collect(),
        vec![2050],
    ];
    let mut meta = Vec::new();
    attention_metadata(&mut meta, base, &sel_rows).unwrap();
    let sizes = [
        n * 4096,
        2052 * 512,
        2052 * 512,
        n * 16 * 8 * 260,
        meta.len(),
        n * 9216,
        n * 4096,
    ];
    let ptrs = sizes.map(|s| dev.alloc(s * 4).unwrap());
    for (p, s) in ptrs.into_iter().zip(sizes) {
        dev.zero_dev(p, s * 4).unwrap();
    }
    let [q, k, v, parts, sel, raw, att] = ptrs;
    let vals: Vec<f32> = (0..2052 * 512)
        .map(|i| (i / 512 + (i % 512) / 256 * 1024) as f32)
        .collect();
    dev.upload(v, f32_bytes(&vals)).unwrap();
    dev.upload(sel, f32_bytes(&meta)).unwrap();
    dev.attention_core_rows(n as u32, q, k, v, parts, sel, raw, att, false)
        .unwrap();
    let mut got = vec![0.; n * 4096];
    dev.finish_into(att, &mut got).unwrap();
    for (t, row) in got.as_chunks::<4096>().0.iter().enumerate() {
        let s = &sel_rows[t];
        let (sum, len) = if s.is_empty() {
            let len = base + t + 1;
            ((len - 1) * len / 2, len)
        } else {
            (s.iter().sum::<u32>() as usize, s.len())
        };
        // Cộng offset của cả head trước khi chia như PV, chỉ làm tròn một lần.
        for (i, &f) in row.iter().enumerate() {
            let total = sum + len * 1024 * (i / 2048);
            assert_eq!(f, total as f32 / len as f32 * 0.5, "row {t} channel {i}");
        }
    }
    for p in ptrs {
        dev.free_ptr(p);
    }
}
