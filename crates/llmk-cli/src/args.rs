use std::path::PathBuf;

use llmk_core::parse_bytes;

use crate::error::Stop;
use llmk_consts::cli::args::{FLAGS, TEXT_FLAGS};

mod prompt;
pub(crate) use prompt::*;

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
    Tokenize {
        model: PathBuf,
        prompt: Prompt,
    },
    Detokenize {
        model: PathBuf,
        ids: PathBuf,
        options: llmk_tok::DecodeOptions,
    },
    Run(Job, Prompt),
    Bench(Job, Prompt),
    Gate {
        job: Job,
        list: PathBuf,
        warm: bool,
    },
    Tune(TuneJob, Prompt),
    /// D7: giữ model trong bộ nhớ, nhận yêu cầu qua stdin. `max_new` không dùng.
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
        "tokenize" => {
            reject_unknown(args)?;
            Ok(Cmd::Tokenize {
                model: required(args, "--model")?,
                prompt: parse_prompt(args)?,
            })
        }
        "detokenize" => {
            reject_unknown(args)?;
            Ok(Cmd::Detokenize {
                model: required(args, "--model")?,
                ids: required(args, "--ids-file")?,
                options: decode_options(args)?,
            })
        }
        "run" => {
            reject_unknown(args)?;
            let prompt = parse_prompt(args)?;
            Ok(Cmd::Run(parse_job(args)?, prompt))
        }
        "bench" => {
            reject_unknown(args)?;
            let warm = flag_on(args, "--gate-warm");
            if let Some(list) = optional_raw(args, "--gate-list")? {
                reject_text(args, "--gate-list")?;
                if flag_on(args, "--ids-file") || flag_on(args, "--force-ids") {
                    return Err(Stop::Usage(
                        "--gate-list thay cho --ids-file và --force-ids".into(),
                    ));
                }
                return Ok(Cmd::Gate {
                    job: parse_job(args)?,
                    list: list.into(),
                    warm,
                });
            }
            if warm {
                return Err(Stop::Usage("--gate-warm cần --gate-list".into()));
            }
            let prompt = parse_prompt(args)?;
            Ok(Cmd::Bench(parse_job(args)?, prompt))
        }
        "serve" => {
            reject_unknown(args)?;
            Ok(Cmd::Serve(Job {
                model: required(args, "--model")?,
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
            let prompt = parse_prompt(args)?;
            Ok(Cmd::Tune(
                TuneJob {
                    job: parse_job(args)?,
                    repeats,
                    min_gain: min_gain / 100.0,
                    extra,
                },
                prompt,
            ))
        }
        other => Err(Stop::Usage(format!("lệnh không rõ: {other}"))),
    }
}

fn parse_job(args: &[String]) -> Result<Job, Stop> {
    Ok(Job {
        model: required(args, "--model")?,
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
        let cmd = args[0].as_str();
        let known = match cmd {
            "tokenize" => {
                matches!(arg.as_str(), "--model" | "--json")
                    || (TEXT_FLAGS.contains(&arg.as_str())
                        && !matches!(arg.as_str(), "--output" | "--show-special"))
            }
            "detokenize" => matches!(
                arg.as_str(),
                "--model" | "--ids-file" | "--show-special" | "--strict"
            ),
            "tune"
                if matches!(
                    arg.as_str(),
                    "--output" | "--show-special" | "--show-thinking"
                ) =>
            {
                return Err(Stop::Usage(format!("tune không dùng {arg}")));
            }
            "run" | "bench" | "tune" => {
                KNOWN.contains(&arg.as_str()) || TEXT_FLAGS.contains(&arg.as_str())
            }
            "serve" if TEXT_FLAGS.contains(&arg.as_str()) => {
                return Err(Stop::Usage(format!(
                    "serve không dùng {arg}, hãy gửi văn bản qua lệnh text hoặc chat trên stdin"
                )));
            }
            _ => KNOWN.contains(&arg.as_str()),
        };
        if !known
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
mod tests;
