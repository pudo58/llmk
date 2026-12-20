use super::*;

fn args(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_string).collect()
}

#[test]
fn gate_replaces_both_id_files_only_in_bench() {
    let opts = "--model m --ctx 32 --max-new 2 --ram 24GiB";
    let parse_with = |s: &str| parse(&args(&format!("{s} {opts}")));
    assert!(matches!(
        parse_with("bench --gate-list a"),
        Ok(Cmd::Gate { warm: false, .. })
    ));
    assert!(matches!(
        parse_with("bench --gate-warm --gate-list a"),
        Ok(Cmd::Gate { warm: true, .. })
    ));
    for bad in [
        "run --gate-list a",
        "serve --gate-list a",
        "tune --gate-list a --ids-file b",
        "bench --gate-list a --ids-file b",
        "bench --gate-list a --force-ids b",
        "bench --gate-list a --gate-list b",
        "bench --ids-file b --gate-warm",
    ] {
        assert!(parse_with(bad).is_err(), "{bad}");
    }
}

#[test]
fn force_ids_only_for_single_turn() {
    let opts = "--model m --ids-file p --ctx 32 --max-new 2 --ram 8GiB";
    let Cmd::Bench(job, _) = parse(&args(&format!("bench {opts} --force-ids f"))).unwrap() else {
        panic!("expected bench");
    };
    assert_eq!(job.force_ids, Some(PathBuf::from("f")));
    for bad in [
        "run --force-ids",
        "bench --force-ids a --force-ids b",
        "tune --force-ids f",
        "serve --force-ids f",
    ] {
        assert!(parse(&args(&format!("{bad} {opts}"))).is_err());
    }
}

#[test]
fn parses_plan_flags() {
    let cmd = parse(&args("plan --ram 24GiB --model m.gguf")).unwrap();
    match cmd {
        Cmd::Plan {
            model,
            ram,
            state,
            ssd_file_mib,
            gpu,
        } => {
            assert_eq!(model, PathBuf::from("m.gguf"));
            assert_eq!(ram, 24 * (1 << 30));
            assert_eq!(state, 0);
            assert_eq!(ssd_file_mib, 1024);
            assert!(!gpu);
        }
        _ => panic!("không phải plan"),
    }
}

#[test]
fn run_requires_ram_like_plan() {
    let cmd = parse(&args(
        "run --model m.gguf --ids-file p.ids --ctx 128 --max-new 4 --ram 16GiB",
    ))
    .unwrap();
    match cmd {
        Cmd::Run(job, _) => {
            assert_eq!(job.ram, 16 * (1 << 30));
            assert_eq!(job.state, 0);
        }
        _ => panic!("không phải run"),
    }
    let err = parse(&args(
        "run --model m.gguf --ids-file p.ids --ctx 128 --max-new 4",
    ));
    assert!(err.is_err());
}

#[test]
fn gpu_flag_takes_no_value() {
    let cmd = parse(&args("plan --model m.gguf --ram 1MiB --gpu")).unwrap();
    match cmd {
        Cmd::Plan { gpu, .. } => assert!(gpu),
        _ => panic!("không phải plan"),
    }
    assert!(parse(&args("plan --model m.gguf --ram 1MiB --gpu 1")).is_err());
}

#[test]
fn single_prompt_source_and_text_flags() {
    for cmd in ["run", "bench"] {
        let parse_with = |s: &str| {
            parse(&args(&format!(
                "{cmd} --model m --ctx 32 --max-new 2 --ram 2MiB {s}"
            )))
        };
        let sources = ["--ids-file i", "--prompt p", "--prompt-file f"];
        for mask in 0u32..8 {
            let input = sources
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, &s)| s)
                .collect::<Vec<_>>()
                .join(" ");
            let result = parse_with(&input);
            if mask.count_ones() == 1 {
                assert!(result.is_ok(), "{cmd} {input}");
            } else {
                assert!(matches!(result, Err(Stop::Usage(_))), "{cmd} {input}");
            }
        }
        for source in sources {
            assert!(matches!(
                parse_with(&format!("{source} {source}")),
                Err(Stop::Usage(_))
            ));
        }
        for extra in [
            "--special literal",
            "--show-special",
            "--output text",
            "--strict",
        ] {
            assert!(matches!(
                parse_with(&format!("--ids-file i {extra}")),
                Err(Stop::Usage(_))
            ));
        }
        for bad in [
            "--prompt --abc",
            "--prompt x --output other",
            "--prompt x --special unknown",
            "--prompt x --special user --special all",
            "--prompt x --show-special --show-special",
            "--prompt x --output text --output ids",
        ] {
            assert!(
                matches!(parse_with(bad), Err(Stop::Usage(_))),
                "{cmd} {bad}"
            );
        }
    }
}

#[test]
fn id_only_modes_reject_text() {
    for mode in ["bench --gate-list g", "tune", "tune --ids-file i", "serve"] {
        for flag in ["--prompt p", "--prompt-file f"] {
            let input = format!("{mode} --model m --ctx 32 --max-new 2 --ram 2MiB {flag}");
            assert!(
                matches!(parse(&args(&input)), Err(Stop::Usage(msg)) if msg.contains("--prompt")),
                "{input}"
            );
        }
    }
}

#[test]
fn tokenizer_commands_reject_unrelated_flags() {
    for bad in [
        "tokenize",
        "tokenize --ids-file f",
        "tokenize --prompt p --prompt-file f",
        "tokenize --prompt p --output ids",
        "tokenize --prompt p --show-special",
        "detokenize --prompt p",
        "detokenize --ids-file f --json",
        "detokenize --ids-file f --special literal",
        "detokenize --ids-file f --strict --strict",
    ] {
        assert!(
            matches!(
                parse(&args(&format!("{bad} --model m"))),
                Err(Stop::Usage(_))
            ),
            "{bad}"
        );
    }
}
