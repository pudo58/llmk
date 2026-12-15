use std::path::PathBuf;

use llmk_core::parse_bytes;

use crate::error::Stop;
use llmk_consts::cli::args::FLAGS;

pub(crate) enum Cmd {
    Help,
    Probe {
        ssd_file_mib: u64,
    },
    Tensors {
        model: PathBuf,
    },
    Plan {
        model: PathBuf,
        ram: u64,
        state: u64,
        ssd_file_mib: u64,
        gpu: bool,
    },
    Run(Job),
    Bench(Job),
    Gate {
        job: Job,
        list: PathBuf,
        warm: bool,
    },
    Tune(TuneJob),
    /// D7: giữ model trong bộ nhớ, nhận yêu cầu qua stdin. `ids` và `max_new` không dùng.
    Serve(Job),
}

/// D6: `llmk tune`.
pub(crate) struct TuneJob {
    pub job: Job,
    /// Số lượt đo mỗi cấu hình.
    pub repeats: u32,
    /// Mức tăng tối thiểu so với mặc định, dạng tỉ lệ (0,03 là 3%).
    pub min_gain: f64,
    /// Cấu hình thử thêm từ `--try TÊN=GIÁ_TRỊ`.
    pub extra: Vec<(String, String)>,
}

pub(crate) struct Job {
    pub model: PathBuf,
    pub ids: PathBuf,
    pub force_ids: Option<PathBuf>,
    pub ctx: u32,
    pub max_new: u32,
    pub ram: u64,
    pub state: u64,
    pub gpu: bool,
    /// D6: áp cấu hình đã lưu bởi `llmk tune`.
    pub tuned: bool,
    /// File cấu hình tune. Mặc định `MODEL.llmk-tune` cạnh model.
    pub tune_file: Option<PathBuf>,
}

pub(crate) fn parse(args: &[String]) -> Result<Cmd, Stop> {
    let Some(cmd) = args.first() else {
        return Ok(Cmd::Help);
    };
    match cmd.as_str() {
        "-h" | "--help" | "help" => Ok(Cmd::Help),
        "probe" => {
            reject_unknown(args)?;
            Ok(Cmd::Probe {
                ssd_file_mib: ssd_file_mib(args)?,
            })
        }
        "tensors" => {
            reject_unknown(args)?;
            Ok(Cmd::Tensors {
                model: required(args, "--model")?,
            })
        }
        "plan" => {
            reject_unknown(args)?;
            Ok(Cmd::Plan {
                model: required(args, "--model")?,
                ram: parse_bytes(&required_raw(args, "--ram")?)
                    .map_err(|err| Stop::Usage(err.to_string()))?,
                state: match optional_raw(args, "--state")? {
                    Some(text) => parse_bytes(&text).map_err(|err| Stop::Usage(err.to_string()))?,
                    None => 0,
                },
                ssd_file_mib: ssd_file_mib(args)?,
                gpu: flag_on(args, "--gpu"),
            })
        }
        "run" => {
            reject_unknown(args)?;
            Ok(Cmd::Run(parse_job(args, required(args, "--ids-file")?)?))
        }
        "bench" => {
            reject_unknown(args)?;
            let warm = flag_on(args, "--gate-warm");
            if let Some(list) = optional_raw(args, "--gate-list")? {
                if flag_on(args, "--ids-file") || flag_on(args, "--force-ids") {
                    return Err(Stop::Usage(
                        "--gate-list thay cho --ids-file và --force-ids".into(),
                    ));
                }
                return Ok(Cmd::Gate {
                    job: parse_job(args, PathBuf::new())?,
                    list: list.into(),
                    warm,
                });
            }
            if warm {
                return Err(Stop::Usage("--gate-warm cần --gate-list".into()));
            }
            Ok(Cmd::Bench(parse_job(args, required(args, "--ids-file")?)?))
        }
        "serve" => {
            reject_unknown(args)?;
            Ok(Cmd::Serve(Job {
                model: required(args, "--model")?,
                ids: PathBuf::new(),
                force_ids: None,
                ctx: required_raw(args, "--ctx")?
                    .parse()
                    .map_err(|_| Stop::Usage("ctx không phải số".into()))?,
                max_new: 0,
                ram: parse_bytes(&required_raw(args, "--ram")?)
                    .map_err(|err| Stop::Usage(err.to_string()))?,
                state: match optional_raw(args, "--state")? {
                    Some(text) => parse_bytes(&text).map_err(|err| Stop::Usage(err.to_string()))?,
                    None => 0,
                },
                gpu: flag_on(args, "--gpu"),
                tuned: flag_on(args, "--tuned"),
                tune_file: optional_raw(args, "--tune-file")?.map(PathBuf::from),
            }))
        }
        "tune" => {
            reject_unknown(args)?;
            let repeats = match optional_raw(args, "--repeats")? {
                Some(text) => text
                    .parse()
                    .ok()
                    .filter(|n| (1..=99).contains(n))
                    .ok_or_else(|| Stop::Usage("repeats phải từ 1 đến 99".into()))?,
                None => 3,
            };
            let min_gain = match optional_raw(args, "--min-gain")? {
                Some(text) => text
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v >= -100.0)
                    .ok_or_else(|| Stop::Usage("min-gain là phần trăm, từ -100 trở lên".into()))?,
                None => 3.0,
            };
            let mut extra = Vec::new();
            for text in repeated_raw(args, "--try")? {
                let (name, value) = text
                    .split_once('=')
                    .ok_or_else(|| Stop::Usage(format!("--try cần TÊN=GIÁ_TRỊ, nhận {text}")))?;
                extra.push((name.to_string(), value.to_string()));
            }
            Ok(Cmd::Tune(TuneJob {
                job: parse_job(args, required(args, "--ids-file")?)?,
                repeats,
                min_gain: min_gain / 100.0,
                extra,
            }))
        }
        other => Err(Stop::Usage(format!("lệnh không rõ: {other}"))),
    }
}

fn parse_job(args: &[String], ids: PathBuf) -> Result<Job, Stop> {
    Ok(Job {
        model: required(args, "--model")?,
        ids,
        force_ids: optional_raw(args, "--force-ids")?.map(PathBuf::from),
        ctx: required_raw(args, "--ctx")?
            .parse()
            .map_err(|_| Stop::Usage("ctx không phải số".into()))?,
        max_new: required_raw(args, "--max-new")?
            .parse()
            .map_err(|_| Stop::Usage("max-new không phải số".into()))?,
        ram: parse_bytes(&required_raw(args, "--ram")?)
            .map_err(|err| Stop::Usage(err.to_string()))?,
        state: match optional_raw(args, "--state")? {
            Some(text) => parse_bytes(&text).map_err(|err| Stop::Usage(err.to_string()))?,
            None => 0,
        },
        gpu: flag_on(args, "--gpu"),
        tuned: flag_on(args, "--tuned"),
        tune_file: optional_raw(args, "--tune-file")?.map(PathBuf::from),
    })
}

/// Mọi giá trị của một cờ được phép lặp lại.
fn repeated_raw(args: &[String], flag: &str) -> Result<Vec<String>, Stop> {
    let mut found = Vec::new();
    let mut i = 1;
    while i < args.len() {
        if args[i] == flag {
            let value = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| Stop::Usage(format!("thiếu giá trị {flag}")))?;
            found.push(value.clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    Ok(found)
}

fn flag_on(args: &[String], flag: &str) -> bool {
    args.iter().skip(1).any(|arg| arg == flag)
}

fn required(args: &[String], flag: &str) -> Result<PathBuf, Stop> {
    Ok(PathBuf::from(required_raw(args, flag)?))
}

fn required_raw(args: &[String], flag: &str) -> Result<String, Stop> {
    optional_raw(args, flag)?.ok_or_else(|| Stop::Usage(format!("thiếu {flag}")))
}

fn optional_raw(args: &[String], flag: &str) -> Result<Option<String>, Stop> {
    let mut found = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == flag {
            let value = args
                .get(i + 1)
                .ok_or_else(|| Stop::Usage(format!("thiếu giá trị {flag}")))?;
            if value.starts_with("--") {
                return Err(Stop::Usage(format!("thiếu giá trị {flag}")));
            }
            if found.is_some() {
                return Err(Stop::Usage(format!("{flag} lặp lại")));
            }
            found = Some(value.clone());
            i += 2;
            continue;
        }
        if FLAGS.contains(&args[i].as_str()) {
            i += 1;
            continue;
        }
        if args[i].starts_with("--") {
            i += 1;
            if i < args.len() && !args[i].starts_with("--") {
                i += 1;
            }
            continue;
        }
        return Err(Stop::Usage(format!("đối số không rõ: {}", args[i])));
    }
    Ok(found)
}

fn ssd_file_mib(args: &[String]) -> Result<u64, Stop> {
    match optional_raw(args, "--ssd-file-mib")? {
        Some(text) => {
            let n: u64 = text
                .parse()
                .map_err(|_| Stop::Usage("ssd-file-mib không phải số".into()))?;
            if n == 0 {
                return Err(Stop::Usage("ssd-file-mib phải lớn hơn 0".into()));
            }
            Ok(n)
        }
        None => Ok(1024),
    }
}

fn reject_unknown(args: &[String]) -> Result<(), Stop> {
    const KNOWN: &[&str] = &[
        "--model",
        "--ram",
        "--state",
        "--ids-file",
        "--force-ids",
        "--gate-list",
        "--gate-warm",
        "--ctx",
        "--max-new",
        "--json",
        "--gpu",
        "--ssd-file-mib",
        "--tuned",
        "--tune-file",
        "--repeats",
        "--min-gain",
        "--try",
    ];
    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        if !arg.starts_with("--") {
            return Err(Stop::Usage(format!("đối số không rõ: {arg}")));
        }
        if !KNOWN.contains(&arg.as_str())
            || (matches!(arg.as_str(), "--gate-list" | "--gate-warm") && args[0] != "bench")
            || (arg == "--force-ids" && !matches!(args[0].as_str(), "run" | "bench"))
        {
            return Err(Stop::Usage(format!("cờ không rõ: {arg}")));
        }
        if FLAGS.contains(&arg.as_str()) {
            i += 1;
            continue;
        }
        let value = args
            .get(i + 1)
            .ok_or_else(|| Stop::Usage(format!("thiếu giá trị {arg}")))?;
        if value.starts_with("--") {
            return Err(Stop::Usage(format!("thiếu giá trị {arg}")));
        }
        i += 2;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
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
        let Cmd::Bench(job) = parse(&args(&format!("bench {opts} --force-ids f"))).unwrap() else {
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
            Cmd::Run(job) => {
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
}
