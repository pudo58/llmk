use super::*;

fn key() -> Key {
    Key {
        backend: "gpu".into(),
        device: "NVIDIA GeForce RTX 4060 (8188 MiB)".into(),
        driver: "581.42".into(),
        model: "m.gguf".into(),
        model_id: "100-00000000000000aa".into(),
        ram: 24 << 30,
        ctx: 4096,
    }
}

/// Tên biến không có trong registry (ghép lúc chạy để test registry không thấy nó).
fn ghost() -> String {
    ["LLMK", "NO", "SUCH"].join("_")
}

fn entry(key: Key) -> Entry {
    Entry {
        key,
        set: vec![("LLMK_VERIFY".into(), "14".into())],
        base: 48.5,
        tuned: 58.25,
        runs: 3,
        prompt: 4000,
    }
}

#[test]
fn file_round_trips() {
    let mut other = entry(key());
    other.key.ram = 8 << 30;
    other.set.clear();
    let file = TuneFile {
        entries: vec![entry(key()), other],
    };
    let text = file.render();
    assert_eq!(TuneFile::parse(&text).unwrap(), file);
    assert_eq!(TuneFile::parse(MAGIC).unwrap(), TuneFile::default());
}

#[test]
fn tune_only_accepts_performance_settings() {
    let good = TuneFile {
        entries: vec![entry(key())],
    }
    .render();
    for name in [
        "LLMK_HABIT",
        "LLMK_BOOKS",
        "LLMK_ROUTE_TRACE",
        "LLMK_LOGITS_DUMP",
        "LLMK_TEST_GPU",
        "LLMK_PROFILE",
        "LLMK_TIMING",
    ] {
        let text = good.replace("\nend\n", &format!("\nset={name}=1\nend\n"));
        assert!(TuneFile::parse(&text).is_err(), "{name}");
    }
    for (var, value) in GPU_TRIALS {
        check_setting(var.name, value).unwrap();
    }
    check_setting("LLMK_THREADS", "1").unwrap();
}

#[test]
fn damaged_files_are_rejected_whole() {
    let good = TuneFile {
        entries: vec![entry(key())],
    }
    .render();
    let broken = [
        String::new(),
        good.replacen(MAGIC, "llmk-tune 9", 1),
        good.replace("\nend\n", "\n"),
        good.replace("ram=", "ram=x"),
        good.replace("base_tok_s=48.50", "base_tok_s=NaN"),
        good.replace("driver=581.42\n", ""),
        good.replace("set=LLMK_VERIFY=14", &format!("set={}=1", ghost())),
        good.replace("set=LLMK_VERIFY=14", "set=LLMK_VERIFY=nhiều"),
        good.replace("set=LLMK_VERIFY=14", "set=LLMK_VERIFY"),
        good.replace("backend=gpu", "backend=tpu"),
        good.replace("ctx=4096", "ctx=0"),
        good.replace("runs=3", "lượt=3"),
        good.replace("\nentry\n", "\nentry\nentry\n"),
        format!("{good}model=x\n"),
        good[..good.len() / 2].to_string(),
    ];
    for text in broken {
        assert!(TuneFile::parse(&text).is_err(), "{text}");
    }
}

#[test]
fn lookup_needs_every_key_field() {
    let file = TuneFile {
        entries: vec![entry(key())],
    };
    assert_eq!(file.lookup(&key()).unwrap().tuned, 58.25);
    let mut driver = key();
    driver.driver = "590.10".into();
    let why = file.lookup(&driver).unwrap_err();
    assert!(
        why.contains("driver hiện là 590.10, lúc tune là 581.42"),
        "{why}"
    );
    let mut model = key();
    model.model_id = "100-00000000000000bb".into();
    assert!(file.lookup(&model).unwrap_err().contains("model hiện là"));
    let mut ram = key();
    ram.ram = 8 << 30;
    assert!(file.lookup(&ram).unwrap_err().contains("trần RAM"));
    let mut card = key();
    card.device = "NVIDIA GeForce RTX 5070 (12282 MiB)".into();
    assert!(file.lookup(&card).unwrap_err().contains("card hiện là"));
    let mut ctx = key();
    ctx.ctx = 8192;
    let why = file.lookup(&ctx).unwrap_err();
    assert!(
        why.contains("ngữ cảnh hiện là 8192, lúc tune là 4096"),
        "{why}"
    );
    let mut cpu = key();
    cpu.backend = "cpu".into();
    assert!(
        file.lookup(&cpu)
            .unwrap_err()
            .contains("chưa có cấu hình cpu")
    );
}

/// File ghi khi khoá chưa có ngữ cảnh vẫn đọc được và khớp mọi ngữ cảnh, sau mục đúng ngữ cảnh.
#[test]
fn entries_without_a_context_match_any_context() {
    let mut old = entry(key());
    old.key.ctx = 0;
    old.tuned = 51.0;
    let text = TuneFile {
        entries: vec![entry(key())],
    }
    .render()
    .replace("ctx=4096\n", "");
    let mut file = TuneFile::parse(&text).unwrap();
    assert_eq!(file.entries[0].key.ctx, 0);
    assert_eq!(file.render(), text);
    file.entries[0].tuned = 51.0;
    let mut wide = key();
    wide.ctx = 32_768;
    assert_eq!(file.lookup(&wide).unwrap().tuned, 51.0);
    assert_eq!(file.lookup(&key()).unwrap().tuned, 51.0);
    // Đo lại ở 4.096: mục mới chỉ cho 4.096, mục cũ còn dùng cho ngữ cảnh khác.
    assert_eq!(file.upsert(entry(key())), 0);
    assert_eq!(file.lookup(&key()).unwrap().tuned, 58.25);
    assert_eq!(file.lookup(&wide).unwrap().tuned, 51.0);
    assert_eq!(file.entries.len(), 2);
    assert_eq!(TuneFile::parse(&file.render()).unwrap(), file);
    // Khác trần RAM thì mục cũ cũng không khớp, và không nói gì về ngữ cảnh.
    let mut ram = wide.clone();
    ram.ram = 8 << 30;
    file.entries.truncate(1);
    let why = file.lookup(&ram).unwrap_err();
    assert!(
        why.contains("trần RAM") && !why.contains("ngữ cảnh"),
        "{why}"
    );
}

#[test]
fn upsert_replaces_and_drops_stale_entries() {
    let mut small = entry(key());
    small.key.ram = 8 << 30;
    let mut cpu = entry(key());
    cpu.key.backend = "cpu".into();
    let mut other_model = entry(key());
    other_model.key.model = "khác.gguf".into();
    let mut file = TuneFile {
        entries: vec![
            entry(key()),
            small.clone(),
            cpu.clone(),
            other_model.clone(),
        ],
    };
    // Cùng khoá: thay, không tính là bỏ cấu hình cũ khác máy.
    let mut again = entry(key());
    again.tuned = 60.0;
    assert_eq!(file.upsert(again.clone()), 0);
    assert_eq!(file.entries.len(), 4);
    assert_eq!(file.lookup(&key()).unwrap().tuned, 60.0);
    // Driver mới: mọi mục GPU của model này (cả trần RAM khác) là cấu hình cũ.
    let mut new_driver = entry(key());
    new_driver.key.driver = "590.10".into();
    assert_eq!(file.upsert(new_driver.clone()), 2);
    assert_eq!(file.entries, vec![cpu, other_model, new_driver]);
}

#[test]
fn wins_needs_a_stable_gain() {
    assert!(wins(&[48.0, 48.5, 48.2], &[58.0, 57.0, 59.0], 0.03));
    // Trung vị đạt nhưng có một cặp thua mặc định.
    assert!(!wins(&[48.0, 48.5, 48.2], &[58.0, 47.0, 59.0], 0.03));
    // Hơn mặc định nhưng dưới ngưỡng.
    assert!(!wins(&[48.0, 48.5, 48.2], &[48.5, 49.0, 48.7], 0.03));
    assert!(!wins(&[48.0], &[], 0.03));
    assert!(!wins(&[], &[], 0.03));
    // Ngưỡng âm cho phép chậm hơn trong giới hạn đó.
    assert!(wins(&[48.0, 48.0], &[30.0, 40.0], -1.0));
    assert!(!wins(&[48.0, 48.0], &[30.0, 40.0], -0.2));
}

#[test]
fn check_prompt_repeats_the_head_and_fits_ctx() {
    let ids: Vec<u32> = (0..4000).collect();
    let (prompt, new) = check_plan(&ids, 4352);
    assert_eq!((prompt.len(), new), (512, 64));
    assert_eq!(prompt[..128], ids[..128]);
    assert_eq!(prompt[128..256], ids[..128]);
    let (prompt, new) = check_plan(&[7], 64);
    assert_eq!((prompt, new), (vec![7; 47], 16));
    let (prompt, new) = check_plan(&[7, 8], 2);
    assert_eq!((prompt, new), (vec![7], 1));
}

#[test]
fn bench_output_is_parsed() {
    let stderr = "llmk: GPU …\nprefill: 3999 token trong 12.13s (329.54 token/s)\ngenerate: 256 token trong 5.28s (48.47 token/s)\n";
    assert_eq!(rate(stderr, "generate:"), Some(48.47));
    assert_eq!(rate(stderr, "prefill:"), Some(329.54));
    assert_eq!(rate("generate: lỗi", "generate:"), None);
    assert_eq!(
        token_ids("{\"token_ids\":[1,22,333]}\n"),
        Some(vec![1, 22, 333])
    );
    assert_eq!(token_ids("{\"token_ids\":[]}"), Some(vec![]));
    assert_eq!(token_ids("{\"token_ids\":[1,x]}"), None);
    assert_eq!(token_ids("không có"), None);
}

#[test]
fn settings_follow_the_registry() {
    assert!(check_setting("LLMK_VERIFY", "14").is_ok());
    assert!(check_setting("LLMK_VERIFY", "").is_err());
    assert!(check_setting("LLMK_VERIFY", "abc").is_err());
    assert!(check_setting("LLMK_TIMING", "2").is_err());
    assert!(check_setting(&ghost(), "1").is_err());
}

#[test]
fn slow_prefill_is_rejected() {
    assert!(prefill_ok(100.0, 95.0, 0.03));
    assert!(!prefill_ok(100.0, 20.0, 0.03));
    assert!(
        prefill_ok(0.0, 0.0, 0.03),
        "prompt một token không có prefill"
    );
    assert!(prefill_ok(100.0, 1.0, -1.0));
}
