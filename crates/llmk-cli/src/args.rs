use std::path::PathBuf;

use llmk_core::parse_bytes;

use crate::error::Stop;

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
}

pub(crate) struct Job {
    pub model: PathBuf,
    pub ids: PathBuf,
    pub ctx: u32,
    pub max_new: u32,
    pub ram: u64,
    pub state: u64,
    pub gpu: bool,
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
            Ok(Cmd::Run(parse_job(args)?))
        }
        "bench" => {
            reject_unknown(args)?;
            Ok(Cmd::Bench(parse_job(args)?))
        }
        other => Err(Stop::Usage(format!("lệnh không rõ: {other}"))),
    }
}

fn parse_job(args: &[String]) -> Result<Job, Stop> {
    Ok(Job {
        model: required(args, "--model")?,
        ids: required(args, "--ids-file")?,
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
    })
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
        if args[i] == "--json" || args[i] == "--gpu" {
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
        "--ctx",
        "--max-new",
        "--json",
        "--gpu",
        "--ssd-file-mib",
    ];
    let mut i = 1;
    while i < args.len() {
        let arg = &args[i];
        if !arg.starts_with("--") {
            return Err(Stop::Usage(format!("đối số không rõ: {arg}")));
        }
        if !KNOWN.contains(&arg.as_str()) {
            return Err(Stop::Usage(format!("cờ không rõ: {arg}")));
        }
        if arg == "--json" || arg == "--gpu" {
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
