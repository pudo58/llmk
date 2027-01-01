//! D7: `llmk serve` mở model một lần rồi phục vụ lần lượt các yêu cầu đọc từ stdin.
//!
//! Mỗi yêu cầu nhận đúng một dòng trả lời trên stdout, theo thứ tự gửi.
//! Dòng đầu là `ready` sau khi mở model.
//!
//! ```text
//! gen MAX_NEW ID ID ...        ->  ok ID ... | full ID ... | stopped ID ... | err LÝ DO
//! next MAX_NEW ID ID ...       ->  như gen
//! text MAX_NEW PAYLOAD         ->  ok-text TEXT | full-text TEXT | stopped-text TEXT | err LÝ DO
//! chat MAX_NEW on|off PAYLOAD  ->  như text
//! stop                         ->  dừng mọi yêu cầu trước đó chưa xong
//! quit                         ->  thoát
//! ```
//!
//! `text` và `chat` dừng ở EOS, `gen` luôn sinh đủ MAX_NEW. `full` là hết ctx trước khi đủ.
//! Khi dừng, trả phần đã sinh hoặc rỗng nếu đang xếp hàng. Không trả lời riêng cho stop.
//! Hết stdin thì thoát sau khi xong các yêu cầu đã nhận. Mỗi yêu cầu bắt đầu từ chuỗi rỗng
//! (`DecodeSession::run`), nên kết quả không phụ thuộc yêu cầu trước. Riêng `next` đi đường của `api`
//! (`DecodeSession::run_next`): còn giữ hội thoại của yêu cầu `next` trước thì chỉ đọc phần mới.
//! Runtime GPU hỏng thì trả `err` cho yêu cầu đang chạy rồi thoát với lỗi. Xem `docs/GUIDE.vi.md`.

use std::cell::OnceCell;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

use llmk_consts::cli::serve::*;
use llmk_core::{open, plan_file};
use llmk_decoder::{DecodeSession, DecodeTiming, Finish, Watch};

use llmk_tok::{DisplayPolicy, SpecialPolicy, Thinking, TokError, Tokenizer};

use crate::args::{ChatArgs, Job};
use crate::error::Stop;
use crate::text;

mod input;
use input::*;
mod text_cmd;
use text_cmd::*;
#[cfg(test)]
mod tests;

/// `gen MAX_NEW ID ID ...` hoặc `next MAX_NEW ID ID ...` thành `(max_new, ids, nối tiếp)`.
fn parse_gen(line: &str) -> Result<(u32, Vec<u32>, bool), String> {
    let mut words = line.split_whitespace();
    let name = match words.next() {
        Some(name @ (GEN | NEXT)) => name,
        Some(other) => {
            return Err(llmk_env::text!(
                "lệnh không rõ: {other}",
                "unknown command: {other}"
            ));
        }
        None => return Err(llmk_env::tr!("dòng rỗng", "empty line").into()),
    };
    let max_new = words
        .next()
        .and_then(|w| w.parse::<u32>().ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| {
            llmk_env::text!(
                "{name} cần MAX_NEW là số nguyên dương",
                "{name} needs MAX_NEW to be a positive integer"
            )
        })?;
    let ids = words
        .map(|w| {
            w.parse::<u32>()
                .map_err(|_| llmk_env::text!("ID không hợp lệ: {w}", "invalid ID: {w}"))
        })
        .collect::<Result<Vec<u32>, String>>()?;
    if ids.is_empty() {
        return Err(llmk_env::text!(
            "{name} cần ít nhất một ID",
            "{name} needs at least one ID"
        ));
    }
    Ok((max_new, ids, name == NEXT))
}

fn reply(head: &str, ids: &[u32]) -> String {
    let mut out = String::from(head);
    for id in ids {
        out.push(' ');
        out.push_str(&id.to_string());
    }
    out
}

fn answer(
    line: &str,
    job: &Job,
    session: &mut DecodeSession,
    tokenizer: &OnceCell<Result<Tokenizer, TokError>>,
    stopped: &dyn Fn() -> bool,
) -> Result<(String, Option<DecodeTiming>), Stop> {
    let (max_new, ids, output, next) = match parse_text(line).map_err(Stop::Data)? {
        Some(cmd) => {
            if stopped() {
                return Ok((STOPPED_TEXT.into(), None));
            }
            // Giữ cả lỗi mở để các yêu cầu sau không đọc lại GGUF.
            let tok = tokenizer
                .get_or_init(|| llmk_tok::open(&job.model))
                .as_ref()
                .map_err(|err| Stop::Data(err.to_string()))?;
            let chat = cmd.thinking.map(|thinking| ChatArgs {
                thinking,
                system: None,
                show_thinking: false,
            });
            let ids = text::encode(tok, &cmd.payload, SpecialPolicy::Literal, chat.as_ref())?;
            if ids.is_empty() {
                return Err(Stop::Data(
                    llmk_env::tr!(
                        "prompt rỗng sau khi mã hoá",
                        "prompt is empty after encoding"
                    )
                    .into(),
                ));
            }
            (cmd.max_new, ids, Some((tok, chat)), false)
        }
        None => {
            let (max_new, ids, next) = parse_gen(line).map_err(Stop::Data)?;
            if stopped() {
                return Ok((STOPPED.into(), None));
            }
            (max_new, ids, None, next)
        }
    };
    let mut token = |id| match &output {
        Some((tok, _)) => !tok.is_end(id),
        None => true,
    };
    let watch = Watch {
        stop: stopped,
        token: &mut token,
        mold: None,
    };
    let (all, timing) = if next {
        session.run_next(&ids, 0, job.ctx, max_new, None, watch)
    } else {
        session.run(&ids, job.ctx, max_new, watch)
    }
    .map_err(|err| Stop::Data(err.to_string()))?;
    let line = if let Some((tok, chat)) = output {
        let (text, unfinished) = text::render_generated(
            tok,
            &all,
            ids.len(),
            DisplayPolicy::HideSpecial,
            false,
            chat.as_ref(),
        )?;
        text_reply(&text, unfinished, timing.finish).map_err(Stop::Data)?
    } else {
        let head = match timing.finish {
            Finish::Stopped => STOPPED,
            Finish::Ctx => FULL,
            Finish::MaxNew | Finish::End => OK,
        };
        reply(head, &all[ids.len().min(all.len())..])
    };
    Ok((line, Some(timing)))
}

/// Điền phần `job` còn trống rồi mở model. Dùng chung cho `serve` và `api`.
pub(crate) fn open_session(job: &mut Job) -> Result<DecodeSession, Stop> {
    if !job.model.is_file() {
        return Err(Stop::Data(llmk_env::text!(
            "không thấy model {}",
            "model {} not found",
            job.model.display()
        )));
    }
    if job.ctx == 0 && !job.auto.ctx {
        return Err(Stop::Usage(
            llmk_env::tr!("ctx phải lớn hơn 0", "ctx must be greater than 0").into(),
        ));
    }
    crate::auto::settle(job, None)?;
    crate::auto::apply_tune(job);
    crate::warn_ram(job.ram);
    let index = open(&job.model).map_err(|err| Stop::Data(err.to_string()))?;
    let state = job.state.max(llmk_decoder::runtime_state_bytes(
        &index,
        u64::from(job.ctx),
        job.gpu,
    ));
    let plan = plan_file(&index, job.ram, state).map_err(|err| Stop::Data(err.to_string()))?;
    if !plan.decision.can_run() {
        return Err(Stop::Data(
            llmk_env::tr!(
                "trần RAM không chứa phần resident",
                "RAM budget cannot hold the resident part"
            )
            .into(),
        ));
    }
    drop(index);
    DecodeSession::open(&job.model, job.ram, state, job.gpu)
        .map_err(|err| Stop::Data(err.to_string()))
}

/// Đợi việc kế, `None` khi không còn ai gửi. Ghim RAM mất gần một giây nên chờ lúc rảnh; `settled` bật
/// khi đã ghim. Phiên đang nhường máy thì cứ `SHARE_IDLE` xem lại một lần.
pub(crate) fn next_job<T>(
    jobs: &mpsc::Receiver<T>,
    session: &mut DecodeSession,
    settled: &mut bool,
) -> Result<Option<T>, Stop> {
    let stop = |err: llmk_decoder::DecodeError| Stop::Data(err.to_string());
    while !*settled || session.shares() {
        let wait = if *settled { SHARE_IDLE } else { SETTLE_IDLE };
        match jobs.recv_timeout(wait) {
            Ok(job) => return Ok(Some(job)),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(None),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // Phiên nhường máy có thể vừa trả RAM: nạp lại xong thì phải ghim lại.
                *settled = session.settle().map_err(stop)?;
                session.make_way().map_err(stop)?;
            }
        }
    }
    Ok(jobs.recv().ok())
}

pub(crate) fn serve(mut job: Job) -> Result<(), Stop> {
    let mut session = open_session(&mut job)?;

    // Số thứ tự của dòng lệnh cuối cùng đã nhận trước `stop` gần nhất. Yêu cầu có số thứ tự
    // không lớn hơn giá trị này bị dừng.
    let stop_upto = Arc::new(AtomicU64::new(0));
    let (tx, rx) = mpsc::channel::<(u64, Input)>();
    let mark = Arc::clone(&stop_upto);
    // Luồng đọc tách khỏi luồng tính để `stop` tới được khi một yêu cầu đang chạy.
    std::thread::spawn(move || {
        let mut seen = 0u64;
        read_commands(&mut std::io::stdin().lock(), |input| {
            if matches!(&input, Input::Line(line) if line.trim() == STOP) {
                mark.store(seen, Ordering::Release);
                return true;
            }
            seen += 1;
            tx.send((seen, input)).is_ok()
        });
    });
    let mut stdout = std::io::stdout();
    let mut say = |text: &str| {
        // Bên nhận đóng ống thì không còn ai để phục vụ: lỗi ghi được bỏ qua, vòng lặp tự hết
        // khi stdin đóng.
        let _ = writeln!(stdout, "{text}");
        let _ = stdout.flush();
    };
    say(READY);
    let tokenizer = OnceCell::new();
    let mut settled = false;
    while let Some((seq, input)) = next_job(&rx, &mut session, &mut settled)? {
        let line = match input {
            Input::Line(line) => line,
            Input::NotUtf8 => {
                say(llmk_env::tr!(
                    "err dòng không phải UTF-8",
                    "err line is not UTF-8"
                ));
                continue;
            }
            Input::Failed(why) => {
                return Err(Stop::Data(llmk_env::text!(
                    "đọc stdin: {why}",
                    "reading stdin: {why}"
                )));
            }
        };
        if line.trim() == QUIT {
            break;
        }
        let stopped = || stop_upto.load(Ordering::Acquire) >= seq;
        match answer(
            command_line(&line),
            &job,
            &mut session,
            &tokenizer,
            &stopped,
        ) {
            Ok((line, timing)) => {
                // Trả lời trước rồi mới ghi thời gian: stderr nghẽn không giữ câu trả lời.
                say(&line);
                if let Some(timing) = timing {
                    crate::print::eprint_timing(&timing);
                }
            }
            Err(Stop::Data(why) | Stop::Usage(why) | Stop::Unbuilt(why)) => {
                say(&format!("err {}", why.replace(['\r', '\n'], " ")))
            }
        }
        if session.needs_reopen() {
            return Err(Stop::Data(
                llmk_env::tr!(
                    "GPU hỏng sau lỗi đồng bộ, hãy chạy lại llmk serve",
                    "GPU failed after a sync error, run llmk serve again"
                )
                .into(),
            ));
        }
    }
    Ok(())
}
