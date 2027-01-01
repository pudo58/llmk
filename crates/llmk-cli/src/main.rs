use std::env;
use std::process::ExitCode;

use llmk_core::{ProbeConfig, open, plan_file, probe_model, probe_with};
use llmk_decoder::{DecodeRequest, Finish, Watch, decode_watched, vram_report};

mod api;
mod args;
mod auto;
mod error;
mod gate;
mod ids;
mod print;
mod serve;
mod shrink;
mod text;
mod tune;

use args::{Cmd, Output, Prompt, parse};
use error::Stop;
use ids::read_ids;
use llmk_consts::cli::auto::{NEW_CHAT, NEW_FIXED, NEW_TEXT};
use print::{eprint_help, print_help, print_plan, print_probe, print_tensors, print_vram};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(Stop::Usage(msg)) => {
            eprintln!("llmk: {msg}");
            eprint_help();
            ExitCode::from(1)
        }
        Err(Stop::Data(msg)) => {
            eprintln!("llmk: {msg}");
            ExitCode::from(1)
        }
        Err(Stop::Unbuilt(msg)) => {
            eprintln!("llmk: {msg}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), Stop> {
    llmk_env::choose_lang();
    for warning in llmk_env::check() {
        llmk_env::say!("llmk: cảnh báo: {warning}", "llmk: warning: {warning}");
    }
    let args: Vec<String> = env::args().skip(1).collect();
    match parse(&args)? {
        Cmd::Help => print_help(),
        Cmd::Version => println!("llmk {}", env!("CARGO_PKG_VERSION")),
        Cmd::Probe { ssd_file_mib } => {
            let report = probe_with(probe_config(ssd_file_mib))
                .map_err(|err| Stop::Data(err.to_string()))?;
            print_probe(&report);
            if let Err(err) = &report.disk {
                return Err(Stop::Data(llmk_env::text!(
                    "đọc thẳng đĩa thất bại: {err}",
                    "direct disk read failed: {err}"
                )));
            }
        }
        Cmd::Tensors { model } => {
            let index = open(&model).map_err(|err| Stop::Data(err.to_string()))?;
            print_tensors(&index);
        }
        Cmd::Shrink { model, out } => shrink::convert(&model, &out)?,
        Cmd::Plan {
            mut job,
            ssd_file_mib,
        } => {
            auto::settle(&mut job, None)?;
            let args::Job {
                model,
                ram,
                ctx,
                gpu,
                state,
                ..
            } = job;
            warn_ram(ram);
            let index = open(&model).map_err(|err| Stop::Data(err.to_string()))?;
            let state = state.max(llmk_decoder::runtime_state_bytes(
                &index,
                u64::from(ctx),
                gpu,
            ));
            let plan = plan_file(&index, ram, state).map_err(|err| Stop::Data(err.to_string()))?;
            let probe = probe_model(probe_config(ssd_file_mib), &model)
                .map_err(|err| Stop::Data(err.to_string()))?;
            println!("ctx: {ctx}");
            print_plan(&index, ram, state, &plan, Some(&probe));
            if gpu {
                let report = vram_report(&index).map_err(Stop::Data)?;
                print_vram(&report);
                if !report.pinned_fits() && report.split.is_none() {
                    return Err(Stop::Data(
                        llmk_env::tr!(
                            "VRAM không chứa phần resident đã ghim",
                            "VRAM cannot hold the pinned resident part"
                        )
                        .into(),
                    ));
                }
            }
            if !plan.decision.can_run() {
                return Err(Stop::Data(
                    llmk_env::tr!(
                        "trần RAM không chứa phần resident",
                        "RAM budget cannot hold the resident part"
                    )
                    .into(),
                ));
            }
        }
        Cmd::Tokenize { model, prompt } => {
            let (ids, _) = text::load(&model, prompt.source, prompt.special, prompt.chat.as_ref())?;
            if prompt.output == Output::Json {
                print::print_token_ids(&ids, true);
            } else {
                println!("{}", ids::format_ids(&ids, " "));
            }
        }
        Cmd::Detokenize {
            model,
            ids,
            options,
        } => {
            let tok = llmk_tok::open(model)?;
            let text = tok.decode(&read_ids(&ids)?, options)?;
            print!("{text}");
        }
        Cmd::Run(job, prompt) => run_or_bench(job, prompt, false)?,
        Cmd::Bench(job, prompt) => run_or_bench(job, prompt, true)?,
        Cmd::Gate { job, list, warm } => gate::run(job, &list, warm)?,
        Cmd::Tune(job, prompt) if job.costs => tune::costs(job, prompt)?,
        Cmd::Tune(job, prompt) => tune::tune(job, prompt)?,
        Cmd::Serve(job) => serve::serve(job)?,
        Cmd::Api {
            job,
            port,
            thinking,
        } => api::api(job, port, thinking)?,
    }
    Ok(())
}

/// `--ram` lớn hơn RAM của máy thì hệ điều hành phải đổi trang ra đĩa.
pub(crate) fn warn_ram(ram: u64) {
    if let Ok(status) = llmk_core::memory_status()
        && status.total_bytes > 0
        && ram > status.total_bytes
    {
        llmk_env::say!(
            "llmk: cảnh báo: --ram {:.1} GiB lớn hơn RAM của máy ({:.1} GiB)",
            "llmk: warning: --ram {:.1} GiB is larger than the machine's RAM ({:.1} GiB)",
            ram as f64 / llmk_consts::cli::print::GIB,
            status.total_bytes as f64 / llmk_consts::cli::print::GIB
        );
    }
}

fn probe_config(ssd_file_mib: u64) -> ProbeConfig {
    ProbeConfig {
        ssd_file_bytes: (ssd_file_mib as usize).saturating_mul(1024 * 1024),
        ..ProbeConfig::default()
    }
}

fn run_or_bench(mut job: args::Job, prompt: Prompt, bench: bool) -> Result<(), Stop> {
    if !job.model.is_file() {
        return Err(Stop::Data(llmk_env::text!(
            "không thấy model {}",
            "model {} not found",
            job.model.display()
        )));
    }
    let chat = prompt.chat.as_ref();
    let (ids, tok) = text::load(&job.model, prompt.source, prompt.special, chat)?;
    if ids.is_empty() {
        let why = match tok {
            Some(_) => llmk_env::tr!(
                "prompt rỗng sau khi mã hoá",
                "prompt is empty after encoding"
            ),
            None => llmk_env::tr!("file ID rỗng", "ID file is empty"),
        };
        return Err(Stop::Data(why.into()));
    }
    if bench && tok.is_some() {
        eprintln!("prompt: {} token", ids.len());
    }
    // bench luôn sinh đủ max-new để phép đo so được với nhau.
    let tok = tok.filter(|_| !bench);
    let forced = job.force_ids.as_deref().map(read_ids).transpose()?;
    let new = match (&forced, &tok, chat) {
        (Some(forced), ..) => u32::try_from(forced.len()).unwrap_or(u32::MAX),
        (None, None, _) => NEW_FIXED,
        (None, Some(_), None) => NEW_TEXT,
        (None, Some(_), Some(_)) => NEW_CHAT,
    };
    let prompt_len = ids.len();
    let tok_text = tok.is_some();
    if job.ctx == 0 && !job.auto.ctx || job.max_new == 0 && !job.auto.max_new {
        return Err(Stop::Usage(
            llmk_env::tr!(
                "ctx và max-new phải lớn hơn 0",
                "ctx and max-new must be greater than 0"
            )
            .into(),
        ));
    }
    auto::settle(
        &mut job,
        Some(auto::Turn {
            prompt: prompt_len,
            new,
        }),
    )?;
    auto::apply_tune(&job);
    warn_ram(job.ram);
    let index = open(&job.model).map_err(|err| Stop::Data(err.to_string()))?;
    let state = job.state.max(llmk_decoder::runtime_state_bytes(
        &index,
        u64::from(job.ctx),
        job.gpu,
    ));
    let plan = plan_file(&index, job.ram, state).map_err(|err| Stop::Data(err.to_string()))?;
    if !plan.decision.can_run() {
        print_plan(&index, job.ram, state, &plan, None);
        return Err(Stop::Data(
            llmk_env::tr!(
                "trần RAM không chứa phần resident",
                "RAM budget cannot hold the resident part"
            )
            .into(),
        ));
    }
    let mut live = match &tok {
        Some(tok) if prompt.output == Output::Text => {
            Some(text::Live::new(tok, prompt.display, chat)?)
        }
        _ => None,
    };
    // Prompt văn bản dừng ở EOS. File ID và chuỗi ép luôn chạy đủ.
    let mut token = |id| {
        let more = match (&mut live, &tok) {
            (Some(live), _) => live.token(id),
            (None, Some(tok)) => !tok.is_end(id),
            (None, None) => true,
        };
        more || forced.is_some()
    };
    let (generated, timing) = decode_watched(
        DecodeRequest {
            model: &job.model,
            ids: &ids,
            ctx: job.ctx,
            max_new: job.max_new,
            ram_bytes: job.ram,
            state_bytes: state,
            use_gpu: job.gpu,
            wait_load: bench,
        },
        forced.as_deref(),
        Watch {
            stop: &|| false,
            token: &mut token,
            mold: None,
        },
    )
    .map_err(|err| Stop::Data(err.to_string()))?;
    if let Some(live) = live {
        live.finish(timing.finish)?;
    } else if let Some(tok) = tok.filter(|_| prompt.output == Output::Json) {
        let (display, finish) = (prompt.display, timing.finish);
        text::print_json(&tok, &generated, ids.len(), display, chat, finish)?;
    } else {
        print::print_token_ids(&generated, bench);
    }
    if bench {
        print::eprint_timing(&timing);
    } else if timing.finish == Finish::Ctx {
        llmk_env::say!(
            "llmk: hết ctx sau {} token mới, chưa đủ --max-new. Tăng --ctx để sinh tiếp.",
            "llmk: ctx ran out after {} new tokens, before reaching --max-new. Raise --ctx to generate more.",
            timing.gen_tokens
        );
    }
    if job.auto.ram && !bench {
        // Câu trả lời không kết thúc bằng xuống dòng.
        let gap = if prompt.output == Output::Text && tok_text {
            "\n"
        } else {
            ""
        };
        eprintln!("{gap}llmk: {}", auto::speed_line(&timing));
    }
    Ok(())
}
