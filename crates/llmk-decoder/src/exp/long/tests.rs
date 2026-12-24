use super::*;
use llmk_consts::decoder::exp::long::LANE;

fn noise(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed % 20_001) as f32 / 10_000.0 - 1.0
}

fn noises(seed: &mut u64, n: usize) -> Vec<f32> {
    (0..n).map(|_| noise(seed)).collect()
}

/// Khối điểm cao nhất tính thẳng bằng số thực.
fn exact(keys: &[Vec<f32>], q: &[f32], blocks: usize, keep: usize) -> Vec<u32> {
    let mut all: Vec<(f32, u32)> = keys[..blocks]
        .iter()
        .enumerate()
        .map(|(i, key)| {
            let heads = q.as_chunks::<128>().0.iter();
            let dot = |h: &[f32; 128]| h.iter().zip(key).map(|(a, b)| a * b).sum::<f32>();
            (heads.map(|h| dot(h).max(0.0)).sum(), i as u32)
        })
        .collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut ids: Vec<u32> = all.into_iter().take(keep).map(|v| v.1).collect();
    ids.sort_unstable();
    ids
}

#[test]
fn eight_bit_picks_agree_with_full_precision() {
    let mut seed = 7;
    let keys: Vec<Vec<f32>> = (0..9003).map(|_| noises(&mut seed, 128)).collect();
    let mut index = Index8::default();
    for key in &keys {
        index.push(key);
    }
    let queries: Vec<f32> = noises(&mut seed, 512 * 20);
    let blocks: Vec<usize> = (0..20).map(|i| 8980 + i).collect();
    let rows = index.pick_rows(&queries, &blocks, 512);
    for (i, picked) in rows.iter().enumerate() {
        let q = &queries[i * 512..(i + 1) * 512];
        // Chấm riêng từng hàng hay cả nhóm phải ra cùng kết quả.
        assert_eq!(index.pick(q, blocks[i], 512), *picked);
        assert!(picked.len() == 512 && picked.is_sorted() && picked[511] < blocks[i] as u32);
        let want = exact(&keys, q, blocks[i], 512);
        let same = picked
            .iter()
            .filter(|id| want.binary_search(id).is_ok())
            .count();
        assert!(same >= 500, "chỉ {same}/512 khối giống");
    }
    // Ít khối hơn mức cần thì lấy hết; khoá thêm sau không ảnh hưởng hàng trước.
    assert_eq!(
        index.pick(&queries[..512], 300, 512),
        (0..300).collect::<Vec<_>>()
    );
    index.truncate(8990);
    assert_eq!(index.len(), 8990);
    assert_eq!(index.pick(&queries[..512], 8980, 512), rows[0]);
    for key in &keys[8990..] {
        index.push(key);
    }
    assert_eq!(index.pick_rows(&queries, &blocks, 512), rows);
}

#[test]
fn packed_rows_come_back_close_and_copies_do_not_share_changes() {
    let mut seed = 3;
    let mut slot = LongSlot::default();
    let (k, v) = (noises(&mut seed, 512 * 1500), noises(&mut seed, 512 * 1500));
    slot.push(&k[..512 * 1000], &v[..512 * 1000]);
    slot.push(&k[512 * 1000..], &v[512 * 1000..]);
    assert_eq!(slot.len(), 1500);
    let mut row = [0f32; 1024];
    for at in [0, 999, 1000, 1023, 1024, 1499] {
        slot.unpack(at, &mut row);
        for (got, want) in row
            .iter()
            .zip(k[at * 512..][..512].iter().chain(&v[at * 512..][..512]))
        {
            assert!((got - want).abs() <= 0.5 / 127.0 + 1e-6);
        }
    }
    let old = slot.clone();
    slot.truncate(1100, &[1.0; 128], 4);
    slot.push(&vec![0.5; 512], &vec![0.25; 512]);
    slot.unpack(1100, &mut row);
    assert!((row[0] - 0.5).abs() < 1e-6 && (row[1023] - 0.25).abs() < 1e-6);
    old.unpack(1100, &mut row);
    assert!((row[0] - k[1100 * 512]).abs() < 0.01);
    assert_eq!((old.len(), slot.len(), slot.raw.len()), (1500, 1101, 128));
}

#[test]
fn the_pool_always_maps_every_pick_to_its_own_slot() {
    let mut pool = Pool::default();
    let mut card = vec![u32::MAX; POOL];
    let mut seed = 11;
    let mut start = 0u32;
    let mut copied = 0;
    for have in 20_000..20_400u32 {
        // Chỗ nhìn trôi dần, và luôn có chính token đó.
        start = (start + (noise(&mut seed) * 40.0).abs() as u32) % 15_000;
        let mut picks: Vec<u32> = (start..start + 2048).chain([have]).collect();
        picks.dedup();
        card[pool.put(have as usize)] = have;
        let mut missing = Vec::new();
        pool.settle(have as usize - 1, &mut missing);
        let again = usize::from(have > 20_000);
        assert_eq!(missing.len(), again, "token đầu không có hàng trước");
        let slots = pool.place(&picks, &mut missing);
        for &(pos, slot) in &missing[again..] {
            assert!(slot as usize >= RING && (slot as usize) < POOL);
            card[slot as usize] = pos;
        }
        copied += missing.len();
        for (slot, pos) in slots.iter().zip(&picks) {
            assert_eq!(card[*slot as usize], *pos);
        }
    }
    assert!(copied < 60_000, "chép {copied} hàng");
    // Lùi lại rồi viết token khác vào cùng vị trí.
    pool.truncate(20_390);
    let mut missing = Vec::new();
    card[pool.put(20_390)] = 20_390;
    let slots = pool.place(&[5, 20_389, 20_390], &mut missing);
    for &(pos, slot) in &missing {
        card[slot as usize] = pos;
    }
    assert_eq!(
        slots.iter().map(|&s| card[s as usize]).collect::<Vec<_>>(),
        [5, 20_389, 20_390]
    );
    assert!(missing.iter().all(|&(pos, _)| pos != 20_390));
    assert_eq!(LANE, 8);
}

/// Đo tay: `cargo test --release -- --ignored --nocapture time_long_picks`.
#[test]
#[ignore = "đo thời gian"]
fn time_long_picks() {
    let pool =
        llmk_cpu::WorkerPool::new(std::thread::available_parallelism().unwrap().get().min(10));
    let mut seed = 5;
    let base: Vec<Vec<f32>> = (0..4096).map(|_| noises(&mut seed, 128)).collect();
    let mut index = Index8::default();
    for i in 0..100_000 {
        index.push(&base[i % 4096]);
    }
    let queries = noises(&mut seed, 512 * 4096);
    let blocks = vec![100_000; 4096];
    pool.install(|| {
        let tick = std::time::Instant::now();
        let rows = index.pick_rows(&queries, &blocks, 512);
        eprintln!(
            "4096 hàng x 100.000 khối: {:?} ({} khối)",
            tick.elapsed(),
            rows[0].len()
        );
        let tick = std::time::Instant::now();
        for i in 0..50 {
            std::hint::black_box(index.pick(&queries[i * 512..(i + 1) * 512], 100_000, 512));
        }
        eprintln!("một hàng: {:?}", tick.elapsed() / 50);
    });
}
