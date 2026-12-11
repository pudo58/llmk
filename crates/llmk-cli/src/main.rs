use std::env;
use std::process::ExitCode;

use llmk_core::{ProbeConfig, open, plan_file, probe_with};
use llmk_qwen4::{DecodeRequest, decode};

mod args;
mod error;
mod ids;
mod print;

use args::{Cmd, parse};
use error::Stop;
use ids::read_ids;
use print::{eprint_help, print_help, print_plan, print_probe, print_tensors};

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
    let args: Vec<String> = env::args().skip(1).collect();
    match parse(&args)? {
        Cmd::Help => print_help(),
        Cmd::Probe { ssd_file_mib } => {
            let report = probe_with(probe_config(ssd_file_mib))
                .map_err(|err| Stop::Data(err.to_string()))?;
            print_probe(&report);
            if let Err(err) = &report.disk {
                return Err(Stop::Data(format!("đọc thẳng đĩa thất bại: {err}")));
            }
        }
        Cmd::Tensors { model } => {
            let index = open(&model).map_err(|err| Stop::Data(err.to_string()))?;
            print_tensors(&index);
        }
        Cmd::Plan {
            model,
            ram,
            state,
            ssd_file_mib,
        } => {
            let index = open(&model).map_err(|err| Stop::Data(err.to_string()))?;
            let plan = plan_file(&index, ram, state).map_err(|err| Stop::Data(err.to_string()))?;
            let probe = probe_with(probe_config(ssd_file_mib))
                .map_err(|err| Stop::Data(err.to_string()))?;
            print_plan(&index, ram, state, &plan, Some(&probe));
            if !plan.decision.can_run() {
                return Err(Stop::Data("trần RAM không chứa phần resident".into()));
            }
        }
        Cmd::Run(job) => run_or_bench(job, false)?,
        Cmd::Bench(job) => run_or_bench(job, true)?,
    }
    Ok(())
}

fn probe_config(ssd_file_mib: u64) -> ProbeConfig {
    ProbeConfig {
        ssd_file_bytes: (ssd_file_mib as usize).saturating_mul(1024 * 1024),
        ..ProbeConfig::default()
    }
}

fn run_or_bench(job: args::Job, json: bool) -> Result<(), Stop> {
    if !job.model.is_file() {
        return Err(Stop::Data(format!(
            "không thấy model {}",
            job.model.display()
        )));
    }
    let ids = read_ids(&job.ids)?;
    if job.ctx == 0 || job.max_new == 0 {
        return Err(Stop::Usage("ctx và max-new phải lớn hơn 0".into()));
    }
    let index = open(&job.model).map_err(|err| Stop::Data(err.to_string()))?;
    let plan = plan_file(&index, job.ram, job.state).map_err(|err| Stop::Data(err.to_string()))?;
    if !plan.decision.can_run() {
        print_plan(&index, job.ram, job.state, &plan, None);
        return Err(Stop::Data("trần RAM không chứa phần resident".into()));
    }
    let generated = decode(DecodeRequest {
        model: &job.model,
        ids: &ids,
        ctx: job.ctx,
        max_new: job.max_new,
        ram_bytes: job.ram,
        state_bytes: job.state,
    })
    .map_err(|err| Stop::Data(err.to_string()))?;
    print::print_token_ids(&generated, json);
    Ok(())
}
