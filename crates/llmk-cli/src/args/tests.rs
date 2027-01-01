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
fn shrink_needs_both_paths() {
    let Cmd::Shrink { model, out } = parse(&args("shrink --out o --model m")).unwrap() else {
        panic!("expected shrink");
    };
    assert_eq!([model, out], ["m", "o"].map(PathBuf::from));
    for bad in [
        "shrink --model m",
        "shrink --out o",
        "shrink --model m --out o --gpu",
        "run --model m --ids-file i --out o",
    ] {
        assert!(parse(&args(bad)).is_err(), "{bad}");
    }
}

#[test]
fn parses_plan_flags() {
    let cmd = parse(&args("plan --ram 24GiB --model m.gguf")).unwrap();
    match cmd {
        Cmd::Plan { job, ssd_file_mib } => {
            assert_eq!(job.model, PathBuf::from("m.gguf"));
            assert_eq!(job.ram, 24 * (1 << 30));
            assert_eq!(job.state, 0);
            assert_eq!(job.ctx, 4096);
            assert_eq!(ssd_file_mib, 1024);
            assert!(!job.gpu);
            assert_eq!(job.auto, Auto::default());
        }
        _ => panic!("không phải plan"),
    }
}

#[test]
fn flags_of_other_commands_are_errors() {
    let job = "--model m --ids-file i --ctx 32 --max-new 2 --ram 2MiB";
    for bad in [
        format!("bench {job} --try LLMK_VERIFY=14"),
        format!("run {job} --repeats 5"),
        format!("run {job} --tune-file f"),
        format!("tune {job} --tuned"),
        format!("tune {job} --costs --try LLMK_THREADS=1"),
        format!("run {job} --costs"),
        format!("bench {job} --costs"),
        "serve --model m --ctx 32 --ram 2MiB --max-new 8".into(),
        "plan --model m --ram 2MiB --max-new 8".into(),
        "plan --model m --ram 2MiB --ctx 0".into(),
        "tensors --model m --gpu".into(),
        "probe --model m".into(),
    ] {
        assert!(matches!(parse(&args(&bad)), Err(Stop::Usage(_))), "{bad}");
    }
    let plan = parse(&args("plan --model m --ram 2MiB --ctx 32768"));
    assert!(matches!(plan, Ok(Cmd::Plan { job, .. }) if job.ctx == 32768));
    let plain = parse(&args(&format!("tune {job}")));
    assert!(matches!(plain, Ok(Cmd::Tune(tune, _)) if !tune.costs));
    let costs = parse(&args(&format!("tune {job} --costs --repeats 2")));
    assert!(matches!(costs, Ok(Cmd::Tune(tune, _)) if tune.costs && tune.repeats == 2));
    let tuned = format!("run {job} --tuned --tune-file f");
    assert!(matches!(parse(&args(&tuned)), Ok(Cmd::Run(..))));
    assert!(matches!(parse(&args("run --help")), Ok(Cmd::Help)));
    assert!(matches!(parse(&args("--version")), Ok(Cmd::Version)));
}

#[test]
fn an_empty_flag_is_chosen_by_llmk() {
    let cmd = parse(&args(
        "run --model m.gguf --ids-file p.ids --ctx 128 --max-new 4 --ram 16GiB",
    ))
    .unwrap();
    match cmd {
        Cmd::Run(job, _) => {
            assert_eq!(job.ram, 16 * (1 << 30));
            assert_eq!(job.state, 0);
            // Đặt RAM bằng tay mà không có `--gpu`: vẫn chạy CPU như trước.
            assert!(!job.gpu);
            assert_eq!(job.auto, Auto::default());
        }
        _ => panic!("không phải run"),
    }
    let auto = |text: &str| match parse(&args(text)).unwrap() {
        Cmd::Run(job, _) | Cmd::Bench(job, _) | Cmd::Serve(job) => (job.gpu, job.auto),
        Cmd::Plan { job, .. } => (job.gpu, job.auto),
        _ => panic!("không có job"),
    };
    let pick = |ram, gpu, ctx, max_new| Auto {
        ram,
        gpu,
        ctx,
        max_new,
    };
    let all = pick(true, true, true, true);
    assert_eq!(auto("run --model m --prompt a"), (false, all));
    assert_eq!(auto("bench --model m --prompt a --ram auto"), (false, all));
    let no_card = pick(true, false, true, true);
    assert_eq!(auto("run --model m --prompt a --cpu"), (false, no_card));
    assert_eq!(auto("run --model m --prompt a --gpu"), (true, no_card));
    let sizes = pick(false, false, true, true);
    assert_eq!(auto("run --model m --prompt a --ram 8GiB"), (false, sizes));
    assert_eq!(
        auto("serve --model m"),
        (false, pick(true, true, true, false))
    );
    assert_eq!(
        auto("plan --model m"),
        (false, pick(true, true, false, false))
    );
    for bad in [
        "run --model m --prompt a --gpu --cpu",
        "run --model m --prompt a --ram nhiều",
        "bench --model m --gate-list g",
        "bench --model m --gate-list g --ctx 32 --max-new 2",
        "tensors --model m --cpu",
    ] {
        assert!(matches!(parse(&args(bad)), Err(Stop::Usage(_))), "{bad}");
    }
}

#[test]
fn gpu_flag_takes_no_value() {
    let cmd = parse(&args("plan --model m.gguf --ram 1MiB --gpu")).unwrap();
    match cmd {
        Cmd::Plan { job, .. } => assert!(job.gpu),
        _ => panic!("không phải plan"),
    }
    assert!(parse(&args("plan --model m.gguf --ram 1MiB --gpu 1")).is_err());
}

#[test]
fn single_prompt_source_and_text_flags() {
    for cmd in ["run", "bench", "tune"] {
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
fn modes_without_text_flags_reject_prompt() {
    for mode in ["bench --gate-list g", "tune --ids-file i", "serve"] {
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
fn api_takes_a_port_and_a_default_thinking_mode() {
    use llmk_tok::{Effort, Thinking};
    let open = |text: &str| match parse(&args(&format!("api --model m {text}"))) {
        Ok(Cmd::Api {
            job,
            port,
            thinking,
        }) => Ok((job.ctx, port, thinking)),
        Ok(_) => panic!("không phải api"),
        Err(Stop::Usage(why) | Stop::Data(why) | Stop::Unbuilt(why)) => Err(why),
    };
    assert_eq!(open(""), Ok((0, 8080, Thinking::default())));
    assert_eq!(
        open("--port 0 --ctx 4096 --thinking off"),
        Ok((4096, 0, Thinking::Off))
    );
    assert_eq!(
        open("--effort low"),
        Ok((0, 8080, Thinking::On(Effort::Low)))
    );
    for bad in [
        "--port 65536",
        "--port x",
        "--thinking off --effort low",
        "--max-new 5",
        "--prompt a",
        "--chat",
        "--tune-file f",
    ] {
        assert!(open(bad).is_err(), "{bad}");
    }
    assert!(parse(&args("serve --model m --port 1")).is_err());
}

#[test]
fn serve_points_to_stdin_for_every_text_flag() {
    for flag in TEXT_FLAGS {
        let input = format!("serve --model m --ctx 32 --ram 2MiB {flag}");
        assert!(
            matches!(parse(&args(&input)), Err(Stop::Usage(msg))
                if msg.contains(flag) && msg.contains("text") && msg.contains("chat") && msg.contains("stdin")),
            "{input}"
        );
    }
}

#[test]
fn tune_accepts_special_but_rejects_display_flags() {
    let parse_with = |s: &str| {
        parse(&args(&format!(
            "tune --model m --ctx 32 --max-new 2 --ram 2MiB {s}"
        )))
    };
    for source in ["--prompt p", "--prompt-file f"] {
        for policy in ["literal", "user", "all"] {
            let input = format!("{source} --special {policy} --repeats 2 --try LLMK_THREADS=1");
            assert!(matches!(parse_with(&input), Ok(Cmd::Tune(..))), "{input}");
        }
        for mode in ["", "--chat"] {
            for flag in [
                "--output text",
                "--output ids",
                "--show-special",
                "--show-thinking",
            ] {
                let input = format!("{source} {mode} {flag}");
                assert!(matches!(parse_with(&input), Err(Stop::Usage(_))), "{input}");
            }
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

#[test]
fn chat_flags_require_text_and_chat() {
    for cmd in ["run", "bench", "tune", "tokenize"] {
        let job = if cmd == "tokenize" {
            ""
        } else {
            "--ctx 32 --max-new 2 --ram 2MiB"
        };
        let parse_with = |s: &str| parse(&args(&format!("{cmd} --model m {job} {s}")));
        for source in ["--prompt p", "--prompt-file p"] {
            for flags in [
                "",
                "--thinking off",
                "--system s --effort xhigh",
                "--thinking on --effort low",
                "--effort high",
            ] {
                assert!(
                    parse_with(&format!("{source} --chat {flags}")).is_ok(),
                    "{cmd} {flags}"
                );
            }
        }
        for bad in [
            "--chat",
            "--ids-file p --chat",
            "--chat --prompt p --ids-file f",
            "--prompt p --thinking on",
            "--prompt-file f --system s",
            "--prompt p --show-thinking",
            "--prompt p --effort high",
            "--chat --prompt p --special literal",
            "--chat --prompt-file f --special user",
            "--chat --prompt p --special all",
            "--chat --prompt p --thinking yes",
            "--chat --prompt p --effort off",
            "--chat --prompt p --thinking off --effort high",
            "--chat --prompt p --chat",
            "--chat --prompt p --thinking on --thinking off",
            "--chat --prompt p --effort low --effort low",
            "--chat --prompt p --system a --system b",
            "--chat --prompt p --show-thinking --show-thinking",
            "--chat --prompt p --system",
            "--chat --prompt p --effort",
            "--chat --prompt p --thinking",
        ] {
            assert!(
                matches!(parse_with(bad), Err(Stop::Usage(_))),
                "{cmd} {bad}"
            );
        }
        let show = parse_with("--chat --prompt p --show-thinking");
        if cmd == "run" {
            let Cmd::Run(_, prompt) = show.unwrap() else {
                panic!()
            };
            let chat = prompt.chat.unwrap();
            assert!(chat.show_thinking);
            assert_eq!(
                chat.thinking,
                llmk_tok::Thinking::On(llmk_tok::Effort::High)
            );
        } else {
            assert!(matches!(show, Err(Stop::Usage(_))));
        }
    }
    for cmd in ["bench --gate-list g", "serve", "tune --ids-file p"] {
        for flag in [
            "--chat",
            "--system s",
            "--thinking on",
            "--effort low",
            "--show-thinking",
        ] {
            let input = format!("{cmd} --model m --ctx 32 --max-new 2 --ram 2MiB {flag}");
            assert!(
                matches!(parse(&args(&input)), Err(Stop::Usage(_))),
                "{input}"
            );
        }
    }
}
