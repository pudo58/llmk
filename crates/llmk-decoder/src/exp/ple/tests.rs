use super::*;

#[test]
fn missing_tokens_and_recent_eos_become_pad() {
    let eos = 248044u32;
    let ctx = context(&[], 5, 3, eos);
    assert_eq!(ctx, vec![5, u64::from(eos), u64::from(eos)]);
    let ctx = context(&[9, eos], 7, 3, eos);
    assert_eq!(ctx, vec![7, u64::from(eos), u64::from(eos)]);
    let ctx = context(&[eos, 3], 7, 3, eos);
    assert_eq!(ctx, vec![7, 3, u64::from(eos)]);
}

/// Hàng của cả lô (tiền tố cắt còn `ngram - 1` token) phải trùng cách cũ: mỗi token băm
/// với toàn bộ lịch sử trước nó, kể cả EOS ngay trước lô, giữa lô và lịch sử rỗng.
#[test]
fn batch_rows_match_per_token_hash() {
    let eos = 248044u32;
    let ple = PleMeta {
        ngram: 3,
        per_gram: 8,
        heads: 16,
        conv_k: 0,
        eos,
        head_dim: 0,
        multipliers: vec![23703573157769, 20109073645365, 8052911324071],
        offsets: (0..16u64).map(|h| h * 10_000_019).collect(),
        vocabs: (0..16u64).map(|h| 10_000_019 + 20 * h).collect(),
        table: String::new(),
    };
    let cases: [(&[u32], &[u32]); 5] = [
        (&[], &[5, 6, 7, 8]),
        (&[1, 2, 3, 4, 9], &[10, eos, 11, 12]),
        (&[1, eos], &[3, 4]),
        (&[7, 8, eos, 3], &[eos, eos, 4_000_000_000, 6]),
        (&[42; 300], &[42, 43]),
    ];
    for (before, tokens) in cases {
        let got = batch_rows(&ple, before, tokens).unwrap();
        let mut want = Vec::new();
        let mut history = before.to_vec();
        for &token in tokens {
            let ctx = context(&history, token, ple.ngram, eos);
            for n in 2..=ple.ngram {
                for g in 0..ple.per_gram {
                    let h = (n - 2) * ple.per_gram + g;
                    let row = row_index(&ctx, n, &ple.multipliers, ple.vocabs[h], ple.offsets[h]);
                    want.push(row as u32);
                }
            }
            history.push(token);
        }
        assert_eq!(got, want, "trước {before:?}, lô {tokens:?}");
    }
}

#[test]
fn hash_wraps_like_u64() {
    let m = [23703573157769u64, 20109073645365, 8052911324071];
    let ctx = context(&[], 5, 3, 248044);
    assert_eq!(row_index(&ctx, 2, &m, 10000019, 0), 4_616_835);
    let big = context(&[], 4_000_000_000, 3, 248044);
    let mixed = 4_000_000_000u64.wrapping_mul(m[0]) ^ 248044u64.wrapping_mul(m[1]);
    assert_eq!(row_index(&big, 2, &m, u64::MAX, 0), mixed);
}
