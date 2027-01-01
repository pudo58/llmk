use super::*;

/// Phiên có `rounds` lượt ngắn, mỗi lượt đọc `COST_READ` token trong `read` giây và viết `COST_WRITE` token
/// trong 0,1 giây.
fn flat(start: usize, rounds: usize, read: f64, cap: usize) -> Trace {
    let round = Round {
        new: COST_READ,
        read,
        written: COST_WRITE as usize,
        write: 0.1,
        moved: false,
    };
    Trace {
        start,
        short: vec![round; rounds],
        mixed: Vec::new(),
        card: Card {
            cap,
            slot: 2_000_000.0,
            kv_row: 40_960,
            kv_cap: 4096,
        },
    }
}

#[test]
fn timing_lines_are_read_in_both_languages() {
    let vi = stamp("prefill: 24 token trong 0.22s (109.09 token/s)", "prefill:").unwrap();
    assert_eq!(vi.0, 24);
    assert!((vi.1 - 0.22).abs() < 1e-4);
    let en = stamp("generate: 8 tokens in 0.12s (66.67 tokens/s)", "generate:").unwrap();
    assert_eq!(en.0, 8);
    assert!((en.1 - 0.12).abs() < 1e-4);
    assert_eq!(
        stamp("generate: 0 token trong 0.00s (0.00 token/s)", "generate:"),
        Some((0, 0.0))
    );
    assert_eq!(stamp("finish: max-new", "prefill:"), None);
    assert_eq!(stamp("prefill: nhiều token", "prefill:"), None);
}

#[test]
fn the_tune_rate_is_read_in_both_languages() {
    let vi = "prefill: 3999 token trong 12.13s (329.54 token/s)\n";
    let en = "prefill: 3999 tokens in 12.13s (329.54 tokens/s)\n";
    assert_eq!(rate(vi, "prefill:"), Some(329.54));
    assert_eq!(rate(en, "prefill:"), Some(329.54));
}

#[test]
fn the_memory_line_gives_cache_size_and_kv_row() {
    let line = "LLMK_GPU_MEM phase=decode_done vram_free=0 live=6951.8 peak=6951.8 weights=1687.3 experts=4644.0 seq=599.7 scratch=19.3 other=1.5 pinned_host=40.3 slots=2700/2752 expert_cap=2752 expert_allocs=118 expert_unused=0.0 allocs=1046 frees=139 graphs=28 rss=17873 ram_avail=3459 kv_cap=4096 kv_row=40960";
    let card = card(line).unwrap();
    assert_eq!(card.cap, 2752);
    assert_eq!(card.kv_row, 40_960);
    assert_eq!(card.kv_cap, 4096);
    assert!((card.slot - 4644.0 * 1_048_576.0 / 2752.0).abs() < 1.0);
    // Pha khác, hoặc dòng của bản cũ thiếu `kv_row`, không dùng được.
    assert_eq!(super::fit::card(&line.replace("decode_done", "open")), None);
    assert_eq!(
        super::fit::card(line.split(" kv_cap").next().unwrap()),
        None
    );
    assert_eq!(super::fit::card("llmk: GPU nạp output.weight"), None);
}

#[test]
fn the_plan_fills_short_rounds_first() {
    let room = COST_WRITE as usize + 1;
    assert_eq!(
        cycle_len(),
        8 + 16 + 24 + 32 + 48 + 64 + 96 + 128 + 8 * COST_WRITE as usize
    );
    let full = (1200 + full_len()) as u32;
    assert_eq!(
        plan(1200, full),
        Some(Plan {
            short: COST_ROUNDS,
            cycles: COST_CYCLES
        })
    );
    // Thiếu một vị trí thì bớt một vòng nhiều cỡ.
    assert_eq!(
        plan(1200, full - 1),
        Some(Plan {
            short: COST_ROUNDS,
            cycles: COST_CYCLES - 1
        })
    );
    // Vừa đủ số lượt ngắn ít nhất và một vòng.
    let least = 1200 + room + COST_ROUNDS_MIN * round_len() + cycle_len();
    assert_eq!(
        plan(1200, least as u32),
        Some(Plan {
            short: COST_ROUNDS_MIN,
            cycles: 1
        })
    );
    assert_eq!(plan(1200, least as u32 - 1), None);
    assert_eq!(plan(5000, 4096), None);
}

#[test]
fn rounds_with_a_kv_move_give_the_move_cost() {
    let mut base = flat(1200, 40, 0.2, 2752);
    let mut small = base.clone();
    // Bốn lần dời K/V, mỗi lần làm lượt đó chậm thêm 25 ms.
    for i in [10, 18, 26, 34] {
        small.short[i].read += 0.025;
        small.short[i].moved = true;
    }
    // Lượt khởi động không tính, kể cả khi có dời.
    small.short[1].read += 9.0;
    small.short[1].moved = true;
    // Lượt không dời mà lệch vài chục ms, ở phiên nào cũng vậy, không làm đổi kết quả.
    small.short[20].read += 0.05;
    base.short[30].read += 0.04;
    assert_eq!(span(&base), (1200 + 3 * 32, 1200 + 40 * 32, 37 * 32));
    assert_eq!(moves(&small), 4);
    assert_eq!(moves(&base), 0);
    let cost = move_ms(&base, &small).unwrap();
    assert!((cost - 25.0).abs() < 1e-6, "{cost}");
    // Phiên nấc nhỏ chậm đều ở mọi lượt thì khoản đó không thuộc `R`.
    for round in &mut small.short {
        round.write += 0.002;
    }
    let cost = move_ms(&base, &small).unwrap();
    assert!((cost - 25.0).abs() < 1e-6, "{cost}");
    // Lượt mà phiên nền cũng dời thì không so được.
    base.short[10].moved = true;
    assert_eq!(moves(&base), 1);
    let cost = move_ms(&base, &small).unwrap();
    assert!((cost - 25.0).abs() < 1e-6, "{cost}");
    // Không có lần dời nào để đo.
    assert_eq!(move_ms(&base, &base), None);
}

#[test]
fn a_slower_small_cache_session_gives_the_vram_price() {
    let base = flat(1200, 40, 0.2, 2752);
    let mut capped = flat(1200, 40, 0.2, 2064);
    // Mỗi token chậm thêm 0,5 ms khi cache bớt 688 ô 2 MB.
    for round in &mut capped.short {
        round.read += 0.0005 * 32.0;
    }
    let price = byte_ms(&base, &capped).unwrap();
    let want = 0.5 / (688.0 * 2_000_000.0);
    assert!((price / want - 1.0).abs() < 1e-9, "{price}");
    // Cache không nhỏ đi thì không có gì để chia.
    assert_eq!(byte_ms(&base, &base), None);
}

#[test]
fn two_paths_give_the_break_even() {
    let round = |new: usize, read: f64| Round {
        new,
        read,
        written: 8,
        write: 0.1,
        moved: false,
    };
    // Lô tiếp sức 10 ms mỗi token; lô lớn 300 ms cộng 2 ms mỗi token.
    let rounds: Vec<Round> = COST_SIZES
        .map(size)
        .into_iter()
        .map(|n| {
            let secs = if n <= STEP_MAX {
                0.010 * n as f64
            } else {
                0.300 + 0.002 * n as f64
            };
            round(n, secs)
        })
        .collect();
    let paths = paths(&rounds).unwrap();
    assert!((paths.a - 10.0).abs() < 1e-9 && (paths.b - 2.0).abs() < 1e-9);
    assert!((paths.f - 300.0).abs() < 1e-6);
    assert!((even(paths).unwrap() - 37.5).abs() < 1e-6);
    // Chỉ có lượt lô tiếp sức thì không khớp được đường của lô lớn.
    assert_eq!(super::fit::paths(&rounds[..4]), None);
    assert_eq!(
        even(Paths {
            a: 2.0,
            b: 3.0,
            f: 100.0
        }),
        None
    );
    assert_eq!(
        even(Paths {
            a: 9.0,
            b: 3.0,
            f: -5.0
        }),
        None
    );
    assert_eq!(line(&[(1.0, 2.0), (1.0, 3.0)]), None);
}

#[test]
fn the_step_comes_from_the_same_rule_as_the_runtime() {
    // Số có sẵn cho lại nấc có sẵn.
    assert_eq!(step(KV_MOVE_MS, VRAM_BYTE_MS, 40_960), Some(2048));
    assert_eq!(step(25.0, 5e-10, 40_960), Some(1024));
    assert_eq!(step(-3.0, 5e-10, 40_960), None);
    assert_eq!(step(25.0, 0.0, 40_960), None);
    assert_eq!(step(25.0, 5e-10, 0), None);
    assert_eq!(range(&[3.0, 1.0, 2.0]), Some((1.0, 3.0)));
    assert_eq!(range(&[]), None);
    assert!(steady(&[13.0, 2.0]));
    assert!(!steady(&[13.0, -3.7, 20.0]));
    assert!(!steady(&[]));
}
