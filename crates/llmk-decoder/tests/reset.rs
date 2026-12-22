//! A reset must behave like a new sequence, including the next few greedy steps.
use llmk_decoder::{GreedyDecoder, ToyGgufSpec, argmax_greedy, write_toy_decode_gguf};
use std::path::PathBuf;

fn toy() -> PathBuf {
    let path = std::env::temp_dir().join(format!("llmk-reset-{}.gguf", std::process::id()));
    write_toy_decode_gguf(
        &path,
        ToyGgufSpec {
            hidden: 4,
            vocab: 4,
            with_block_group: true,
            block_count: 4,
            with_blk_moe: true,
            moe_layers: 4,
        },
    )
    .unwrap();
    path
}

fn run(dec: &mut GreedyDecoder, ids: &[u32], batch: bool) -> Vec<u32> {
    assert_eq!(dec.tokens_seen(), 0);
    let (&last, prompt) = ids.split_last().unwrap();
    let mut token = last;
    if batch {
        assert!(dec.prefill_batch(prompt).unwrap());
        dec.prefill_warm().unwrap();
    } else {
        for &id in prompt {
            dec.prefill(id).unwrap();
        }
    }

    let mut bits = Vec::new();
    for _ in 0..4 {
        let logits = dec.next_logits(token).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()));
        token = argmax_greedy(&logits);
        bits.push(token);
        bits.extend(logits.into_iter().map(f32::to_bits));
    }
    bits.push(dec.generate_next(token).unwrap());
    assert_eq!(dec.tokens_seen() as usize, prompt.len() + 5);
    bits
}

fn compare(actual: &[u32], expected: &[u32]) {
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.iter().zip(expected).position(|(a, b)| a != b), None);
}

#[test]
fn reset_block_group_preserves_session() {
    let path = toy();
    let open = || GreedyDecoder::open(&path, 2 << 20, 0).unwrap();
    let mut dec = open();
    let a = [1, 2, 0, 3];
    let b = [2, 3, 1];
    let original = dec
        .session()
        .resident_tensor("output.weight")
        .unwrap()
        .as_ptr();
    for ids in [&a[..], &b[..], &a[..]] {
        compare(&run(&mut dec, ids, false), &run(&mut open(), ids, false));
        dec.reset().unwrap();
        assert_eq!(dec.tokens_seen(), 0);
        assert_eq!(
            dec.session()
                .resident_tensor("output.weight")
                .unwrap()
                .as_ptr(),
            original
        );
    }
    dec.reset().unwrap();
    assert!(dec.next_logits(4).is_err());
    assert_eq!(dec.tokens_seen(), 0);
    drop(dec);
    std::fs::remove_file(path).unwrap();
}

#[cfg(any(windows, target_os = "linux"))]
#[test]
#[ignore = "LLMK_GGUF, CUDA, LLMK_DETERMINISTIC=1 (see docs/TAT_DINH.md)"]
fn reset_qwen_gpu_matches_fresh() {
    let model = PathBuf::from(llmk_env::GGUF.os().unwrap());
    let open = || GreedyDecoder::open_mode(&model, 8 << 30, 0, true).unwrap();
    let parse = |text: &str| {
        text.split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect::<Vec<u32>>()
    };
    let a = parse(include_str!("../../../ref/fixtures/d0/vi.txt"));
    let b = parse(include_str!("../../../ref/fixtures/d0/dialog.txt"));
    let path = toy();
    let mut dec = open();
    let first = run(&mut dec, &a, true);
    let second = GreedyDecoder::open_mode(&model, 8 << 30, 0, true);
    assert!(
        matches!(second, Err(llmk_decoder::DecoderError::Layout(msg)) if msg.contains("decoder khác"))
    );
    // A CPU decoder can coexist and be dropped without changing the active device.
    {
        let mut cpu = GreedyDecoder::open(&path, 2 << 20, 0).unwrap();
        run(&mut cpu, &[1, 2], false);
        cpu.reset().unwrap();
    }
    std::fs::remove_file(path).unwrap();
    dec.reset().unwrap();
    let other = run(&mut dec, &b, true);
    dec.reset().unwrap();
    let again = run(&mut dec, &a, true);
    compare(&again, &first);
    drop(dec);
    compare(&other, &run(&mut open(), &b, true));
    compare(&again, &run(&mut open(), &a, true));
}

/// D3: nhiều vòng prefill → decode → reset trên một decoder không được làm bộ nhớ device
/// tăng dần, không để lại vùng tạm và không vượt sức chứa expert.
#[cfg(any(windows, target_os = "linux"))]
#[test]
#[ignore = "LLMK_GGUF, CUDA (see docs/D3.md)"]
fn reset_cycles_keep_gpu_memory_bounded() {
    let model = PathBuf::from(llmk_env::GGUF.os().unwrap());
    let parse = |text: &str| {
        text.split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect::<Vec<u32>>()
    };
    let a = parse(include_str!("../../../ref/fixtures/d0/vi.txt"));
    let b = parse(include_str!("../../../ref/fixtures/d0/dialog.txt"));
    let mut dec = GreedyDecoder::open_mode(&model, 8 << 30, 0, true).unwrap();
    let opened = dec.gpu_memory().unwrap();
    assert_eq!(opened.other, 0);
    let mut first = Vec::new();
    let mut seen = Vec::new();
    for round in 0..6 {
        let ids = if round % 2 == 0 { &a } else { &b };
        let out = run(&mut dec, ids, true);
        let busy = dec.gpu_memory().unwrap();
        dec.reset().unwrap();
        let idle = dec.gpu_memory().unwrap();
        eprintln!(
            "round={round} live={} peak={} experts={} seq={} scratch={} other={} slots={}/{} allocs={} frees={} graphs={}",
            idle.live >> 20,
            busy.peak >> 20,
            idle.experts >> 20,
            idle.sequence >> 20,
            idle.scratch >> 20,
            idle.other,
            idle.slots,
            idle.cap,
            idle.allocs,
            idle.frees,
            idle.graphs
        );
        // Vùng tạm của prefill đã trả hết, Graph đã huỷ, cache không vượt sức chứa.
        assert_eq!(busy.other, 0);
        assert_eq!(idle.other, 0);
        assert_eq!(idle.graphs, 0);
        assert!(idle.slots <= idle.cap);
        assert!(idle.slots <= idle.expert_capacity && idle.expert_capacity <= idle.cap);
        assert!(idle.expert_unused <= idle.experts);
        assert_eq!(
            idle.live,
            idle.weights + idle.experts + idle.sequence + idle.scratch
        );
        if round < 2 {
            first.push(out);
        } else {
            // Cùng prompt sau reset cho cùng ID. Logits có thể lệch làm tròn theo nơi tính
            // expert, nên chỉ so chuỗi ID ở đây; so từng bit nằm ở `reset_qwen_gpu_matches_fresh`.
            let ids_of = |bits: &[u32]| {
                let step = bits.len() / 4;
                (0..4).map(|i| bits[i * step]).collect::<Vec<_>>()
            };
            assert_eq!(
                ids_of(&out[..out.len() - 1]),
                ids_of(&first[round % 2][..out.len() - 1])
            );
            assert_eq!(out.last(), first[round % 2].last());
        }
        seen.push(idle);
    }
    // Sau khi cả hai prompt đã chạy một lần, mọi buffer ngoài cache expert đã ở kích thước
    // lớn nhất. Cache expert được phép đầy dần tới sức chứa; nó cấp theo khối (R8) hoặc từng
    // slot, `expert_allocs` đếm số lần cấp đang giữ.
    let fixed =
        |m: &llmk_decoder::GpuMemory| (m.live - m.experts, m.allocs - m.frees - m.expert_allocs);
    for m in &seen[2..] {
        assert_eq!(fixed(m), fixed(&seen[1]));
    }
}

/// D3: chuỗi dài đi qua 2.048 → 2.049 (attention dense sang sparse) và 4.096 → 4.097 (cấp
/// lại KV trên card) khi sinh token. Sau reset, decoder đã dùng phải cho đúng logits của
/// decoder mở mới và không giữ thêm bộ nhớ ngoài KV đã lớn hơn.
#[cfg(any(windows, target_os = "linux"))]
#[test]
#[ignore = "LLMK_GGUF, CUDA, LLMK_DETERMINISTIC=1 (see docs/TAT_DINH.md)"]
fn reset_cycles_cross_kv_boundaries() {
    let model = PathBuf::from(llmk_env::GGUF.os().unwrap());
    let open = || GreedyDecoder::open_mode(&model, 8 << 30, 0, true).unwrap();
    let base: Vec<u32> = [
        include_str!("../../../ref/fixtures/d0/vi.txt"),
        include_str!("../../../ref/fixtures/d0/dialog.txt"),
    ]
    .iter()
    .flat_map(|text| text.split_whitespace().map(|s| s.parse().unwrap()))
    .collect();
    let prompt = |len: usize| base.iter().copied().cycle().take(len).collect::<Vec<u32>>();
    // `run` prefill `len - 1` token rồi sinh 5 token: vị trí len-1 .. len+3.
    let short = prompt(2046);
    let long = prompt(4094);
    let mut dec = open();
    let mut idle = Vec::new();
    let mut outs = Vec::new();
    for ids in [&long, &short, &long, &short] {
        outs.push(run(&mut dec, ids, true));
        assert_eq!(dec.gpu_memory().unwrap().other, 0);
        dec.reset().unwrap();
        let m = dec.gpu_memory().unwrap();
        eprintln!(
            "len={} live={} experts={} seq={} scratch={} slots={}/{} allocs={} frees={}",
            ids.len(),
            m.live >> 20,
            m.experts >> 20,
            m.sequence >> 20,
            m.scratch >> 20,
            m.slots,
            m.cap,
            m.allocs,
            m.frees
        );
        assert_eq!((m.other, m.graphs), (0, 0));
        idle.push(m);
    }
    // KV đã ở cỡ lớn nhất sau chuỗi dài đầu tiên. Scratch chỉ được lớn thêm khi lần đầu
    // thiếu VRAM (đường giới hạn), và vẫn phải nhỏ. Vùng tạm của prefill trả lại sức chứa:
    // không vòng nào được giữ ít expert hơn hẳn vòng đầu cùng prompt.
    for (i, m) in idle.iter().enumerate().skip(1) {
        assert_eq!(m.sequence, idle[0].sequence);
        assert!(m.scratch >= idle[0].scratch && m.scratch <= 64 << 20);
        assert!(
            m.allocs - m.frees - m.expert_allocs
                <= idle[0].allocs - idle[0].frees - idle[0].expert_allocs + 4
        );
        assert!(
            m.slots * 4 >= idle[i % 2].slots * 3,
            "vòng {i}: {} slot",
            m.slots
        );
    }
    drop(dec);
    compare(&outs[0], &run(&mut open(), &long, true));
    compare(&outs[1], &run(&mut open(), &short, true));
    compare(&outs[2], &outs[0]);
    compare(&outs[3], &outs[1]);
}
