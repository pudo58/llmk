//! D7: `llmk serve` mở model một lần rồi phục vụ lần lượt các yêu cầu đọc từ stdin.
//!
//! Mỗi dòng stdin là một lệnh. Mỗi dòng `gen` nhận đúng một dòng trả lời trên stdout, theo
//! thứ tự gửi:
//!
//! ```text
//! gen MAX_NEW ID ID ...   ->  ok ID ID ...        (chỉ các token mới sinh)
//!                             stopped ID ID ...   (bị `stop` cắt, kèm phần đã sinh)
//!                             err LÝ DO
//! stop                    ->  dừng mọi yêu cầu đã gửi trước dòng này mà chưa xong
//! quit                    ->  thoát
//! ```
//!
//! `stop` không có dòng trả lời riêng: yêu cầu đang chạy trả `stopped` kèm phần đã sinh, yêu
//! cầu còn xếp hàng trả `stopped` rỗng. Yêu cầu gửi sau `stop` chạy bình thường.
//! Hết stdin thì thoát sau khi xong các yêu cầu đã nhận. Mỗi yêu cầu bắt đầu từ chuỗi rỗng
//! (`DecodeSession::run`), nên kết quả không phụ thuộc yêu cầu trước. Xem `docs/D7.md`.

use std::io::{BufRead, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

use llmk_core::{open, plan_file};
use llmk_decoder::DecodeSession;

use crate::args::Job;
use crate::error::Stop;

/// `gen MAX_NEW ID ID ...` thành `(max_new, ids)`.
fn parse_gen(line: &str) -> Result<(u32, Vec<u32>), String> {
    let mut words = line.split_whitespace();
    match words.next() {
        Some("gen") => {}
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
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else {
                break;
            };
            let text = line.trim();
            if text == "stop" {
                mark.store(seen, Ordering::Release);
            } else if !text.is_empty() {
                seen += 1;
                if tx.send((seen, text.to_string())).is_err() {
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
    say("ready");
    for (seq, line) in rx {
        if line == "quit" {
            break;
        }
        let stopped = || stop_upto.load(Ordering::Acquire) >= seq;
        let answer = match parse_gen(&line) {
            Err(why) => format!("err {why}"),
            Ok(_) if stopped() => "stopped".to_string(),
            Ok((max_new, ids)) => match session.run(&ids, job.ctx, max_new, &stopped) {
                Ok((all, timing)) => {
                    crate::print::eprint_timing(&timing);
                    let head = if timing.stopped { "stopped" } else { "ok" };
                    reply(head, &all[ids.len().min(all.len())..])
                }
                Err(err) => format!("err {err}"),
            },
        };
        say(&answer);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_lines_are_parsed_strictly() {
        assert_eq!(parse_gen("gen 4 1 2 3"), Ok((4, vec![1, 2, 3])));
        assert_eq!(parse_gen("  gen   1   7 "), Ok((1, vec![7])));
        for bad in [
            "",
            "run 4 1",
            "gen",
            "gen 0 1",
            "gen x 1",
            "gen 4",
            "gen 4 1 -2",
            "gen 4 1 2.5",
        ] {
            assert!(parse_gen(bad).is_err(), "{bad}");
        }
        assert_eq!(reply("ok", &[]), "ok");
        assert_eq!(reply("stopped", &[5, 6]), "stopped 5 6");
    }
}
