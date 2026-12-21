//! D7: `llmk serve` mở model một lần rồi phục vụ lần lượt các yêu cầu đọc từ stdin.
//!
//! Mỗi yêu cầu nhận đúng một dòng trả lời trên stdout, theo thứ tự gửi.
//! Dòng đầu là `ready` sau khi mở model.
//!
//! ```text
//! gen MAX_NEW ID ID ...        ->  ok ID ... | stopped ID ... | err LÝ DO
//! text MAX_NEW PAYLOAD         ->  ok-text TEXT | stopped-text TEXT | err LÝ DO
//! chat MAX_NEW on|off PAYLOAD  ->  ok-text TEXT | stopped-text TEXT | err LÝ DO
//! stop                         ->  dừng mọi yêu cầu trước đó chưa xong
//! quit                         ->  thoát
//! ```
//!
//! Khi dừng, trả phần đã sinh hoặc rỗng nếu đang xếp hàng. Không trả lời riêng cho stop.
//! Hết stdin thì thoát sau khi xong các yêu cầu đã nhận. Mỗi yêu cầu bắt đầu từ chuỗi rỗng
//! (`DecodeSession::run`), nên kết quả không phụ thuộc yêu cầu trước. Xem `docs/D7.md`.

use std::cell::OnceCell;
use std::io::{BufRead, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

use llmk_consts::cli::serve::*;
use llmk_core::{open, plan_file};
use llmk_decoder::DecodeSession;

use llmk_tok::{DisplayPolicy, SpecialPolicy, Thinking, TokError, Tokenizer};

use crate::args::{ChatArgs, Job};
use crate::error::Stop;
use crate::text;

mod text_cmd;
use text_cmd::*;
#[cfg(test)]
mod tests;

/// `gen MAX_NEW ID ID ...` thành `(max_new, ids)`.
fn parse_gen(line: &str) -> Result<(u32, Vec<u32>), String> {
    let mut words = line.split_whitespace();
    match words.next() {
        Some(GEN) => {}
        Some(other) => return Err(format!("lệnh không rõ: {other}")),
        None => return Err("dòng rỗng".into()),
    }
    let max_new = words
        .next()
        .and_then(|w| w.parse::<u32>().ok())
        .filter(|n| *n > 0)
        .ok_or("gen cần MAX_NEW là số nguyên dương")?;
    let ids = words
        .map(|w| {
            w.parse::<u32>()
                .map_err(|_| format!("ID không hợp lệ: {w}"))
        })
        .collect::<Result<Vec<u32>, String>>()?;
    if ids.is_empty() {
        return Err("gen cần ít nhất một ID".into());
    }
    Ok((max_new, ids))
}

fn reply(head: &str, ids: &[u32]) -> String {
    let mut out = String::from(head);
    for id in ids {
        out.push(' ');
        out.push_str(&id.to_string());
    }
    out
}

/// Bỏ đúng một CR, kể cả dòng cuối không có LF.
fn command_line(line: &str) -> &str {
    let line = line.strip_suffix('\n').unwrap_or(line);
    line.strip_suffix('\r').unwrap_or(line).trim_start()
}

fn answer(
    line: &str,
    job: &Job,
    session: &mut DecodeSession,
    tokenizer: &OnceCell<Result<Tokenizer, TokError>>,
    stopped: &dyn Fn() -> bool,
) -> Result<String, Stop> {
    let (max_new, ids, output) = match parse_text(line).map_err(Stop::Data)? {
        Some(cmd) => {
            if stopped() {
                return Ok(STOPPED_TEXT.into());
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
                return Err(Stop::Data("prompt rỗng sau khi mã hoá".into()));
            }
            (cmd.max_new, ids, Some((tok, chat)))
        }
        None => {
            let (max_new, ids) = parse_gen(line).map_err(Stop::Data)?;
            if stopped() {
                return Ok(STOPPED.into());
            }
            (max_new, ids, None)
        }
    };
    let (all, timing) = session
        .run(&ids, job.ctx, max_new, stopped)
        .map_err(|err| Stop::Data(err.to_string()))?;
    crate::print::eprint_timing(&timing);
    if let Some((tok, chat)) = output {
        let (text, unfinished) = text::render_generated(
            tok,
            &all,
            ids.len(),
            DisplayPolicy::HideSpecial,
            false,
            chat.as_ref(),
        )?;
        text_reply(&text, unfinished, timing.stopped).map_err(Stop::Data)
    } else {
        let head = if timing.stopped { STOPPED } else { OK };
        Ok(reply(head, &all[ids.len().min(all.len())..]))
    }
}

pub(crate) fn serve(job: Job) -> Result<(), Stop> {
    if !job.model.is_file() {
        return Err(Stop::Data(format!(
            "không thấy model {}",
            job.model.display()
        )));
    }
    if job.ctx == 0 {
        return Err(Stop::Usage("ctx phải lớn hơn 0".into()));
    }
    if job.tuned {
        // Phải chạy trước khi runtime đọc cấu hình `LLMK_*`.
        crate::tune::apply(&job);
    }
    let index = open(&job.model).map_err(|err| Stop::Data(err.to_string()))?;
    let state = job.state.max(llmk_decoder::runtime_state_bytes(
        &index,
        u64::from(job.ctx),
    ));
    let plan = plan_file(&index, job.ram, state).map_err(|err| Stop::Data(err.to_string()))?;
    if !plan.decision.can_run() {
        return Err(Stop::Data("trần RAM không chứa phần resident".into()));
    }
    drop(index);
    let mut session = DecodeSession::open(&job.model, job.ram, state, job.gpu)
        .map_err(|err| Stop::Data(err.to_string()))?;

    // Số thứ tự của dòng lệnh cuối cùng đã nhận trước `stop` gần nhất. Yêu cầu có số thứ tự
    // không lớn hơn giá trị này bị dừng.
    let stop_upto = Arc::new(AtomicU64::new(0));
    let (tx, rx) = mpsc::channel::<(u64, String)>();
    let mark = Arc::clone(&stop_upto);
    // Luồng đọc tách khỏi luồng tính để `stop` tới được khi một yêu cầu đang chạy.
    std::thread::spawn(move || {
        let mut seen = 0u64;
        let mut stdin = std::io::stdin().lock();
        loop {
            let mut line = String::new();
            if !matches!(stdin.read_line(&mut line), Ok(1..)) {
                break;
            }
            let text = line.trim();
            if text == STOP {
                mark.store(seen, Ordering::Release);
            } else if !text.is_empty() {
                seen += 1;
                if tx.send((seen, line)).is_err() {
                    break;
                }
            }
        }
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
    for (seq, line) in rx {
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
            Ok(line) => say(&line),
            Err(Stop::Data(why) | Stop::Usage(why) | Stop::Unbuilt(why)) => {
                say(&format!("err {why}"))
            }
        }
    }
    Ok(())
}
