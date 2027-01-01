use std::path::PathBuf;

use llmk_core::parse_bytes;

use crate::error::Stop;
use llmk_consts::cli::args::{COMMAND_FLAGS, FLAGS, TEXT_FLAGS};

mod prompt;
pub(crate) use prompt::*;

pub(crate) enum Cmd {
    Help,
    Version,
    Probe {
        ssd_file_mib: u64,
    },
    Tensors {
        model: PathBuf,
    },
    /// Nén expert Q6_K xuống Q4_K, ghi ra file mới.
    Shrink {
        model: PathBuf,
        out: PathBuf,
    },
    Plan {
        job: Job,
        ssd_file_mib: u64,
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
    /// Máy chủ HTTP. `max_new` không dùng.
    Api {
        job: Job,
        port: u16,
        /// Dùng khi yêu cầu không nói gì về thinking.
        thinking: llmk_tok::Thinking,
    },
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
    /// `--costs`: đo hệ số của các công thức chi phí thay vì thử cấu hình.
    pub costs: bool,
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
    /// Trường nào người dùng bỏ trống; `auto::settle` điền trước khi dùng `Job`.
    pub auto: Auto,
}

/// `true` là llmk tự chọn giá trị đó. Trường tương ứng trong `Job` đang là 0 hoặc `false`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Auto {
    pub ram: bool,
    pub gpu: bool,
    pub ctx: bool,
    pub max_new: bool,
}

pub(crate) fn parse(args: &[String]) -> Result<Cmd, Stop> {
    let Some(cmd) = args.first() else {
        return Ok(Cmd::Help);
    };
    match cmd.as_str() {
        "-h" | "--help" | "help" => Ok(Cmd::Help),
        "-V" | "--version" | "version" => Ok(Cmd::Version),
        // `llmk run --help` cũng in trợ giúp.
        _ if args[1..].iter().any(|arg| arg == "-h" || arg == "--help") => Ok(Cmd::Help),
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
        "shrink" => {
            reject_unknown(args)?;
            Ok(Cmd::Shrink {
                model: required(args, "--model")?,
                out: required(args, "--out")?,
            })
        }
        "plan" => {
            reject_unknown(args)?;
            Ok(Cmd::Plan {
                job: {
                    let mut job = parse_job(args)?;
                    if job.auto.ctx {
                        (job.ctx, job.auto.ctx) = (4096, false);
                    } else if job.ctx == 0 {
                        return Err(Stop::Usage(
                            llmk_env::tr!(
                                "ctx phải là số lớn hơn 0",
                                "ctx must be a number greater than 0"
                            )
                            .into(),
                        ));
                    }
                    job
                },
                ssd_file_mib: ssd_file_mib(args)?,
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
                        llmk_env::tr!(
                            "--gate-list thay cho --ids-file và --force-ids",
                            "--gate-list replaces --ids-file and --force-ids"
                        )
                        .into(),
                    ));
                }
                let job = parse_job(args)?;
                // Các dump phải so được với nhau nên không tự chọn cấu hình.
                if job.auto != Auto::default() {
                    return Err(Stop::Usage(
                        llmk_env::tr!(
                            "--gate-list cần --ctx, --max-new và --ram",
                            "--gate-list needs --ctx, --max-new and --ram"
                        )
                        .into(),
                    ));
                }
                return Ok(Cmd::Gate {
                    job,
                    list: list.into(),
                    warm,
                });
            }
            if warm {
                return Err(Stop::Usage(
                    llmk_env::tr!(
                        "--gate-warm cần --gate-list",
                        "--gate-warm needs --gate-list"
                    )
                    .into(),
                ));
            }
            let prompt = parse_prompt(args)?;
            Ok(Cmd::Bench(parse_job(args)?, prompt))
        }
        "serve" => {
            reject_unknown(args)?;
            Ok(Cmd::Serve(parse_job(args)?))
        }
        "api" => {
            reject_unknown(args)?;
            Ok(Cmd::Api {
                job: parse_job(args)?,
                port: match optional_raw(args, "--port")? {
                    Some(text) => text.parse().map_err(|_| {
                        Stop::Usage(
                            llmk_env::tr!(
                                "--port cần số từ 0 đến 65535",
                                "--port needs a number from 0 to 65535"
                            )
                            .into(),
                        )
                    })?,
                    None => llmk_consts::cli::api::PORT,
                },
                thinking: parse_thinking(args)?,
            })
        }
        "tune" => parse_tune(args),
        other => Err(Stop::Usage(llmk_env::text!(
            "lệnh không rõ: {other}",
            "unknown command: {other}"
        ))),
    }
}

/// `llmk tune`: số lần đo, mức lợi tối thiểu và các giá trị thử thêm.
fn parse_tune(args: &[String]) -> Result<Cmd, Stop> {
    reject_unknown(args)?;
    let repeats = match optional_raw(args, "--repeats")? {
        Some(text) => text
            .parse()
            .ok()
            .filter(|n| (1..=99).contains(n))
            .ok_or_else(|| {
                Stop::Usage(
                    llmk_env::tr!("repeats phải từ 1 đến 99", "repeats must be from 1 to 99")
                        .into(),
                )
            })?,
        None => 3,
    };
    let min_gain = match optional_raw(args, "--min-gain")? {
        Some(text) => text
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= -100.0)
            .ok_or_else(|| {
                Stop::Usage(
                    llmk_env::tr!(
                        "min-gain là phần trăm, từ -100 trở lên",
                        "min-gain is a percentage, -100 or more"
                    )
                    .into(),
                )
            })?,
        None => 3.0,
    };
    let mut extra = Vec::new();
    for text in repeated_raw(args, "--try")? {
        let (name, value) = text.split_once('=').ok_or_else(|| {
            Stop::Usage(llmk_env::text!(
                "--try cần TÊN=GIÁ_TRỊ, nhận {text}",
                "--try needs NAME=VALUE, got {text}"
            ))
        })?;
        extra.push((name.to_string(), value.to_string()));
    }
    let costs = flag_on(args, "--costs");
    if costs && !extra.is_empty() {
        return Err(Stop::Usage(
            llmk_env::tr!(
                "--costs không thử cấu hình, bỏ --try",
                "--costs tries no settings, drop --try"
            )
            .into(),
        ));
    }
    let prompt = parse_prompt(args)?;
    Ok(Cmd::Tune(
        TuneJob {
            job: parse_job(args)?,
            repeats,
            min_gain: min_gain / 100.0,
            extra,
            costs,
        },
        prompt,
    ))
}

/// Trần RAM người dùng đặt; `None` khi bỏ trống hoặc `auto`.
fn ram_flag(args: &[String]) -> Result<Option<u64>, Stop> {
    match optional_raw(args, "--ram")?.as_deref() {
        None | Some("auto") => Ok(None),
        Some(text) => parse_bytes(text)
            .map(Some)
            .map_err(|err| Stop::Usage(err.to_string())),
    }
}

fn number(args: &[String], flag: &str) -> Result<Option<u32>, Stop> {
    optional_raw(args, flag)?
        .map(|text| {
            text.parse().map_err(|_| {
                Stop::Usage(llmk_env::text!(
                    "{} không phải số",
                    "{} is not a number",
                    &flag[2..]
                ))
            })
        })
        .transpose()
}

fn parse_job(args: &[String]) -> Result<Job, Stop> {
    let ram = ram_flag(args)?;
    let ctx = number(args, "--ctx")?;
    let max_new = number(args, "--max-new")?;
    let (gpu, cpu) = (flag_on(args, "--gpu"), flag_on(args, "--cpu"));
    if gpu && cpu {
        return Err(Stop::Usage(
            llmk_env::tr!(
                "chỉ dùng một trong --gpu và --cpu",
                "use only one of --gpu and --cpu"
            )
            .into(),
        ));
    }
    Ok(Job {
        model: required(args, "--model")?,
        force_ids: optional_raw(args, "--force-ids")?.map(PathBuf::from),
        ctx: ctx.unwrap_or(0),
        max_new: max_new.unwrap_or(0),
        ram: ram.unwrap_or(0),
        state: match optional_raw(args, "--state")? {
            Some(text) => parse_bytes(&text).map_err(|err| Stop::Usage(err.to_string()))?,
            None => 0,
        },
        gpu,
        tuned: flag_on(args, "--tuned"),
        tune_file: optional_raw(args, "--tune-file")?.map(PathBuf::from),
        auto: Auto {
            ram: ram.is_none(),
            // Đặt `--ram` bằng tay mà không có `--gpu` vẫn là CPU như trước.
            gpu: ram.is_none() && !gpu && !cpu,
            ctx: ctx.is_none(),
            max_new: max_new.is_none() && matches!(args[0].as_str(), "run" | "bench" | "tune"),
        },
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
                .ok_or_else(|| {
                    Stop::Usage(llmk_env::text!(
                        "thiếu giá trị {flag}",
                        "missing value for {flag}"
                    ))
                })?;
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
    optional_raw(args, flag)?
        .ok_or_else(|| Stop::Usage(llmk_env::text!("thiếu {flag}", "missing {flag}")))
}

fn optional_raw(args: &[String], flag: &str) -> Result<Option<String>, Stop> {
    let mut found = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == flag {
            let value = args.get(i + 1).ok_or_else(|| {
                Stop::Usage(llmk_env::text!(
                    "thiếu giá trị {flag}",
                    "missing value for {flag}"
                ))
            })?;
            if value.starts_with("--") {
                return Err(Stop::Usage(llmk_env::text!(
                    "thiếu giá trị {flag}",
                    "missing value for {flag}"
                )));
            }
            if found.is_some() {
                return Err(Stop::Usage(llmk_env::text!(
                    "{flag} lặp lại",
                    "{flag} is repeated"
                )));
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
        return Err(Stop::Usage(llmk_env::text!(
            "đối số không rõ: {}",
            "unknown argument: {}",
            args[i]
        )));
    }
    Ok(found)
}

fn ssd_file_mib(args: &[String]) -> Result<u64, Stop> {
    match optional_raw(args, "--ssd-file-mib")? {
        Some(text) => {
            let n: u64 = text.parse().map_err(|_| {
                Stop::Usage(
                    llmk_env::tr!("ssd-file-mib không phải số", "ssd-file-mib is not a number")
                        .into(),
                )
            })?;
            if n == 0 {
                return Err(Stop::Usage(
                    llmk_env::tr!(
                        "ssd-file-mib phải lớn hơn 0",
                        "ssd-file-mib must be greater than 0"
                    )
                    .into(),
                ));
            }
            Ok(n)
        }
        None => Ok(1024),
    }
}

/// Cờ không thuộc lệnh là lỗi, không bỏ qua: người dùng sẽ tưởng nó có tác dụng.
fn reject_unknown(args: &[String]) -> Result<(), Stop> {
    let cmd = args[0].as_str();
    let own = COMMAND_FLAGS
        .iter()
        .find(|(name, _)| *name == cmd)
        .map_or(&[][..], |(_, flags)| flags);
    if cmd == "serve"
        && let Some(arg) = args.iter().find(|arg| TEXT_FLAGS.contains(&arg.as_str()))
    {
        return Err(Stop::Usage(llmk_env::text!(
            "serve không dùng {arg}, hãy gửi văn bản qua lệnh text hoặc chat trên stdin",
            "serve does not take {arg}, send the text with a text or chat command on stdin"
        )));
    }
    let mut i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        if !arg.starts_with("--") {
            return Err(Stop::Usage(llmk_env::text!(
                "đối số không rõ: {arg}",
                "unknown argument: {arg}"
            )));
        }
        let text = TEXT_FLAGS.contains(&arg)
            && match cmd {
                "run" | "bench" => true,
                "tune" => !matches!(arg, "--output" | "--show-special" | "--show-thinking"),
                "tokenize" => !matches!(arg, "--output" | "--show-special"),
                "detokenize" => arg == "--show-special",
                _ => false,
            };
        if !text && !own.contains(&arg) {
            let known = TEXT_FLAGS.contains(&arg)
                || COMMAND_FLAGS.iter().any(|(_, flags)| flags.contains(&arg));
            return Err(Stop::Usage(if known {
                llmk_env::text!("{cmd} không dùng {arg}", "{cmd} does not take {arg}")
            } else {
                llmk_env::text!("cờ không rõ: {arg}", "unknown flag: {arg}")
            }));
        }
        if FLAGS.contains(&arg) {
            i += 1;
            continue;
        }
        let value = args.get(i + 1).ok_or_else(|| {
            Stop::Usage(llmk_env::text!(
                "thiếu giá trị {arg}",
                "missing value for {arg}"
            ))
        })?;
        if value.starts_with("--") {
            return Err(Stop::Usage(llmk_env::text!(
                "thiếu giá trị {arg}",
                "missing value for {arg}"
            )));
        }
        i += 2;
    }
    if matches!(cmd, "run" | "bench" | "serve" | "api")
        && flag_on(args, "--tune-file")
        && !flag_on(args, "--tuned")
    {
        return Err(Stop::Usage(
            llmk_env::tr!("--tune-file cần --tuned", "--tune-file needs --tuned").into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
