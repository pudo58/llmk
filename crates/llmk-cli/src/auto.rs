//! Tự chọn cấu hình khi người dùng bỏ trống cờ: chỉ cần file model là chạy được.
//!
//! - Card: dùng khi chứa được phần nền của model, kể cả khi chỉ giữ được một phần expert.
//! - RAM: mức nhỏ nhất nạp hết model (`llmk_core::pick_ram`), không đủ thì LRU.
//! - Ngữ cảnh: vừa đủ prompt cộng số token sinh thêm.
//! - Cấu hình `llmk tune` đã lưu cho đúng máy này thì áp luôn.

use llmk_core::{AutoRam, ExpertMode, GgufIndex, Machine, RamNeed, memory_status, pick_ram};
use llmk_decoder::{DecodeTiming, Finish, VramReport, vram_report};

use crate::args::Job;
use crate::error::Stop;
use llmk_consts::cli::auto::{CTX_STEP, SERVE_CTX, SERVE_WIDE};
use llmk_consts::cli::print::GIB;

/// Số token của một lượt chạy: độ dài prompt và số token mới khi người dùng không đặt.
#[derive(Clone, Copy)]
pub(crate) struct Turn {
    pub prompt: usize,
    pub new: u32,
}

/// Điền `ctx` và `max_new` còn trống. `None` là chưa biết prompt (`serve`).
pub(crate) fn sizes(job: &mut Job, turn: Option<Turn>) {
    let prompt = turn.map_or(0, |t| u32::try_from(t.prompt).unwrap_or(u32::MAX));
    if let Some(turn) = turn.filter(|_| job.auto.max_new) {
        job.max_new = if job.auto.ctx {
            turn.new
        } else {
            turn.new.min(job.ctx.saturating_sub(prompt)).max(1)
        };
    }
    if job.auto.ctx {
        job.ctx = match turn {
            Some(_) => prompt
                .saturating_add(job.max_new)
                .checked_next_multiple_of(CTX_STEP)
                .unwrap_or(u32::MAX),
            None => SERVE_CTX,
        };
    }
}

/// Điền mọi trường `Job` còn trống.
pub(crate) fn settle(job: &mut Job, turn: Option<Turn>) -> Result<(), Stop> {
    sizes(job, turn);
    if job.auto.ram || job.auto.gpu {
        let index = llmk_core::open(&job.model).map_err(|err| Stop::Data(err.to_string()))?;
        let card = pick_card(job, &index);
        if job.auto.ram {
            pick_budget(job, &index, card.as_ref(), turn.is_none())?;
        }
    }
    Ok(())
}

/// Áp cấu hình `llmk tune`: khi có `--tuned`, hoặc khi llmk tự chọn và đã có mục đúng máy này.
/// Chạy sau `settle` (khoá gồm trần RAM) và trước khi runtime đọc cấu hình `LLMK_*`.
pub(crate) fn apply_tune(job: &Job) {
    if job.tuned {
        crate::tune::apply(job, false);
    } else if job.auto.ram {
        crate::tune::apply(job, true);
    }
}

/// Chọn card khi `auto.gpu`. Trả về card sẽ dùng, `None` khi chạy bằng CPU.
fn pick_card(job: &mut Job, index: &GgufIndex) -> Option<VramReport> {
    if !job.auto.gpu && !job.gpu {
        return None;
    }
    if job.auto.gpu && !index.spec().arch.is_some_and(|arch| arch.runs_exp()) {
        return None;
    }
    let report =
        vram_report(index).map_err(|why| format!("không thấy card NVIDIA dùng được ({why})"));
    // Người dùng tự đặt `--gpu` thì giữ nguyên, card không hợp sẽ báo lỗi khi mở.
    if !job.auto.gpu {
        return report.ok();
    }
    match report.and_then(|report| report.refusal().map_or(Ok(report), Err)) {
        Ok(report) => {
            job.gpu = true;
            eprintln!("llmk: tự chọn: {}", card_line(&report));
            Some(report)
        }
        Err(why) => {
            eprintln!("llmk: tự chọn: chạy bằng CPU, {why}");
            None
        }
    }
}

fn card_line(report: &VramReport) -> String {
    let total = report.total_bytes as f64 / GIB;
    let experts = match report.mode {
        _ if let Some(split) = report.split => format!(
            "giữ attention của {}/{all} lớp và FFN của {}/{all} lớp, phần còn lại chạy trên CPU",
            split.home[0],
            split.home[1],
            all = split.layers
        ),
        _ if report.expert_slot_bytes == 0 => "chứa cả model".to_string(),
        ExpertMode::Preload => "giữ được mọi expert".to_string(),
        ExpertMode::Lru => format!(
            "giữ được khoảng {} expert, phần còn lại lấy từ RAM",
            report.slots
        ),
    };
    format!("card {} ({total:.0} GiB), {experts}", report.name)
}

/// `open`: chưa biết prompt, nên ngữ cảnh tự chọn được rộng ra nếu máy còn chỗ.
fn pick_budget(
    job: &mut Job,
    index: &GgufIndex,
    card: Option<&VramReport>,
    open: bool,
) -> Result<(), Stop> {
    let fail = |err: llmk_core::PlanError| Stop::Data(err.to_string());
    let status = memory_status()
        .map_err(|err| Stop::Data(format!("không đọc được RAM của máy ({err}), hãy đặt --ram")))?;
    let budget = |ctx: u32| {
        let state = llmk_decoder::runtime_state_bytes(index, u64::from(ctx), job.gpu);
        let plan = llmk_core::plan_file(index, u64::MAX, state.max(job.state)).map_err(fail)?;
        let need = RamNeed::of(&plan, card.map_or(0, VramReport::on_card_bytes));
        pick_ram(&need, &Machine::from_status(&status)).map_err(fail)
    };
    let most = card.and_then(VramReport::context_limit).unwrap_or(u32::MAX);
    if open && job.auto.ctx {
        job.ctx = job.ctx.min(most.max(CTX_STEP));
    }
    let mut got = budget(job.ctx)?;
    let wide_ctx = SERVE_WIDE.min(most);
    if open && job.auto.ctx && job.gpu && wide_ctx > job.ctx {
        let wide = budget(wide_ctx)?;
        if wide.mode == ExpertMode::Preload {
            (got, job.ctx) = (wide, wide_ctx);
        }
    }
    if job.gpu && job.ctx > most {
        eprintln!(
            "llmk: card chỉ chứa khoảng {most} token ngữ cảnh cùng model này, dài hơn sẽ chậm đi nhiều lần"
        );
    }
    job.ram = got.budget;
    eprintln!("llmk: tự chọn: {}, ngữ cảnh {}", ram_line(&got), job.ctx);
    if let Some(advice) = advice(&got) {
        eprintln!("llmk: {advice}");
    }
    Ok(())
}

fn ram_line(got: &AutoRam) -> String {
    let budget = got.budget as f64 / GIB;
    match got.mode {
        ExpertMode::Preload => format!("RAM tối đa {budget:.0} GiB, nạp hết model"),
        ExpertMode::Lru => {
            format!("RAM tối đa {budget:.1} GiB, chỉ nạp được một phần model")
        }
    }
}

/// Điều người dùng làm được để máy chạy nhanh hơn.
pub(crate) fn advice(got: &AutoRam) -> Option<String> {
    let gib = |bytes: u64| bytes as f64 / GIB;
    match got.mode {
        ExpertMode::Preload if got.over > 0 => Some(format!(
            "RAM đang trống thiếu khoảng {:.1} GiB, hệ điều hành sẽ đẩy bớt ứng dụng khác ra đĩa; \
             nếu máy chậm hãy đóng bớt ứng dụng",
            gib(got.over)
        )),
        ExpertMode::Preload => None,
        ExpertMode::Lru if got.machine_fits => Some(format!(
            "phần model còn lại đọc từ SSD nên chậm hơn nhiều; đóng ứng dụng để trống thêm khoảng \
             {:.1} GiB RAM rồi chạy lại",
            gib(got.missing)
        )),
        ExpertMode::Lru => Some(format!(
            "phần model còn lại đọc từ SSD nên chậm hơn nhiều; máy thiếu khoảng {:.1} GiB RAM để \
             nạp hết, bản lượng tử nhỏ hơn sẽ nhanh hơn",
            gib(got.missing)
        )),
    }
}

/// Tốc độ đo được của lượt vừa chạy, in khi llmk tự chọn cấu hình.
pub(crate) fn speed_line(timing: &DecodeTiming) -> String {
    let rate = |n: u32, secs: f64| if secs > 0.0 { f64::from(n) / secs } else { 0.0 };
    let mut line = format!(
        "đọc {} token ({:.0} token/s), viết {} token ({:.1} token/s)",
        timing.prefill_tokens,
        rate(timing.prefill_tokens, timing.prefill_secs),
        timing.gen_tokens,
        rate(timing.gen_tokens, timing.gen_secs)
    );
    if timing.kept_tokens > 0 {
        line.push_str(&format!(", giữ {} token đã đọc", timing.kept_tokens));
    }
    if timing.loading {
        line.push_str(", tính cả lúc còn nạp model");
    }
    if timing.finish == Finish::MaxNew {
        line.push_str("; dừng vì đủ số token, tăng --max-new để viết tiếp");
    }
    line
}

#[cfg(test)]
mod tests;
