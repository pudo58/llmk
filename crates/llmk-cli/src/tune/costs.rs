//! `llmk tune --costs`: đo trên máy này các hệ số của công thức chi phí (`docs/DEVELOPER.vi.md`, mục Ước
//! lượng tốc độ). Chỉ đo và in, không lưu và không đổi cấu hình nào.
//!
//! Mỗi phiên là một tiến trình `llmk serve`: đọc phần đầu prompt, rồi các lượt `next` nối thêm vài token
//! của phần còn lại và viết vài token. Ba cấu hình chạy cùng một chuỗi lượt nên so được từng lượt: nền (nấc
//! K/V lớn nhất), nấc K/V nhỏ nhất (ra `R`) và cache expert còn 3/4 (ra `c`). Phiên nền chạy thêm các lượt
//! nhiều cỡ để ra `a`, `b`, `F`.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use super::*;
use crate::args::Prompt;
use llmk_consts::cli::serve::{NEXT, OK, QUIT, READY};
use llmk_consts::cli::tune::*;
use llmk_consts::decoder::decode::STEP_MAX;
use llmk_consts::decoder::gpu::drv::attn::{
    KV_MOVE_MS, KV_STEP_AREA, KV_STEP_CACHE, KV_STEP_MAX, KV_STEP_MIN, VRAM_BYTE_MS,
};

mod fit;
use fit::*;
mod report;
use report::*;
#[cfg(test)]
mod tests;

/// Một lượt `next`: đọc `new` token trong `read` giây rồi viết `written` token trong `write` giây.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Round {
    new: usize,
    read: f64,
    written: usize,
    write: f64,
    /// K/V trên card được nới trong lượt này.
    moved: bool,
}

impl Round {
    fn secs(&self) -> f64 {
        self.read + self.write
    }
}

/// Điều card báo sau lượt gần nhất.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Card {
    /// Số ô cache expert lúc viết.
    cap: usize,
    /// Byte của một ô.
    slot: f64,
    /// Byte K/V của một vị trí.
    kv_row: usize,
    /// Số vị trí K/V đang cấp.
    kv_cap: usize,
}

/// Số lượt ngắn và số vòng nhiều cỡ của một phiên.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plan {
    short: usize,
    cycles: usize,
}

/// Một phiên đã đo.
#[derive(Clone, Debug, Default)]
struct Trace {
    /// Số vị trí đã có trước lượt ngắn đầu tiên.
    start: usize,
    short: Vec<Round>,
    mixed: Vec<Round>,
    card: Card,
}

impl Trace {
    /// Tổng giây của các lượt ngắn được tính.
    fn secs(&self) -> f64 {
        self.short.iter().skip(COST_WARM).map(Round::secs).sum()
    }
}

/// `a`, `b`, `F` của hai đường đọc nối tiếp, tính bằng ms.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Paths {
    a: f64,
    b: f64,
    f: f64,
}

/// Hai biến mà phép đo đặt cho tiến trình con.
#[derive(Clone, Copy)]
struct Setting {
    /// Nấc nới K/V.
    step: usize,
    /// Trần cache expert, `None` là để nguyên.
    cap: Option<usize>,
}

/// Phần dùng chung của mọi phiên.
struct Probe<'a> {
    exe: &'a Path,
    job: &'a Job,
    /// Phần đầu prompt, đọc một lần lúc mở phiên.
    head: &'a [u32],
    /// Phần còn lại, nối dần vào từng lượt và lặp lại khi hết.
    tail: &'a [u32],
    plan: Plan,
}

/// Các phiên của mọi vòng. `capped` rỗng khi card không có cache expert.
#[derive(Default)]
struct Runs {
    base: Vec<Trace>,
    small: Vec<Trace>,
    capped: Vec<Trace>,
}

/// Một tiến trình `llmk serve` đang mở. Khi thả thì gửi `quit` rồi đợi nó thoát.
struct Session {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    /// Từng dòng stderr của tiến trình con.
    notes: mpsc::Receiver<String>,
    /// Dòng stderr gần nhất không phải số đo, để báo khi tiến trình con thoát giữa chừng.
    last: String,
    card: Card,
}

impl Session {
    fn open(exe: &Path, job: &Job, set: Setting) -> Result<Self, String> {
        let mut cmd = Command::new(exe);
        cmd.arg("serve")
            .arg("--model")
            .arg(&job.model)
            .args(["--ctx", &job.ctx.to_string()])
            .args(["--ram", &job.ram.to_string()])
            .arg("--gpu");
        if job.state > 0 {
            cmd.args(["--state", &job.state.to_string()]);
        }
        for var in QUIET {
            cmd.env_remove(var.name);
        }
        // Chế độ tất định không giữ gì giữa hai yêu cầu, `next` sẽ đọc lại từ đầu.
        cmd.env_remove(llmk_env::DETERMINISTIC.name);
        cmd.env(llmk_env::GPU_MEM.name, "1")
            .env(llmk_env::GPU_KV_STEP.name, set.step.to_string());
        if let Some(cap) = set.cap {
            cmd.env(llmk_env::GPU_EXPERT_CAP.name, cap.to_string());
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().map_err(|err| {
            llmk_env::text!(
                "không chạy được {}: {err}",
                "cannot run {}: {err}",
                exe.display()
            )
        })?;
        let pipes = (child.stdin.take(), child.stdout.take(), child.stderr.take());
        let (Some(stdin), Some(stdout), Some(stderr)) = pipes else {
            let _ = child.kill();
            return Err(
                llmk_env::tr!("không mở được ống tới serve", "cannot open pipes to serve").into(),
            );
        };
        let (tx, notes) = mpsc::channel();
        // Luồng riêng đọc stderr: ống stderr đầy sẽ chặn `serve`.
        std::thread::spawn(move || {
            let mut stderr = BufReader::new(stderr);
            let mut line = Vec::new();
            while stderr.read_until(b'\n', &mut line).is_ok_and(|n| n > 0) {
                let text = String::from_utf8_lossy(&line).trim_end().to_string();
                if tx.send(text).is_err() {
                    break;
                }
                line.clear();
            }
        });
        let mut session = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            notes,
            last: String::new(),
            card: Card::default(),
        };
        let ready = session.line()?;
        if ready != READY {
            return Err(llmk_env::text!(
                "serve mở đầu bằng `{ready}`",
                "serve started with `{ready}`"
            ));
        }
        Ok(session)
    }

    /// Một dòng stdout của tiến trình con.
    fn line(&mut self) -> Result<String, String> {
        let mut text = String::new();
        if self.stdout.read_line(&mut text).is_ok_and(|n| n > 0) {
            return Ok(text.trim_end().to_string());
        }
        Err(self.gone())
    }

    /// Thông báo khi tiến trình con thoát giữa chừng, kèm dòng stderr cuối của nó.
    fn gone(&mut self) -> String {
        while let Ok(note) = self.notes.recv_timeout(Duration::from_millis(200)) {
            self.last = note;
        }
        llmk_env::text!(
            "serve thoát giữa chừng: {}",
            "serve exited early: {}",
            self.last
        )
    }

    /// Gửi `ids` bằng lệnh `next`, trả các token được viết và số đo của lượt.
    fn next(&mut self, ids: &[u32]) -> Result<(Vec<u32>, Round), String> {
        let mut line = format!("{NEXT} {COST_WRITE}");
        for id in ids {
            line.push(' ');
            line.push_str(&id.to_string());
        }
        line.push('\n');
        if self.stdin.write_all(line.as_bytes()).is_err() || self.stdin.flush().is_err() {
            return Err(self.gone());
        }
        let reply = self.line()?;
        let mut words = reply.split_whitespace();
        if words.next() != Some(OK) {
            return Err(llmk_env::text!(
                "serve trả lời: {reply}",
                "serve answered: {reply}"
            ));
        }
        let written: Option<Vec<u32>> = words.map(|word| word.parse().ok()).collect();
        let written = written.ok_or(llmk_env::tr!(
            "serve trả ID không hợp lệ",
            "serve returned an invalid ID"
        ))?;
        // Dòng bộ nhớ của lượt này đến trước câu trả lời, ba dòng thời gian đến sau.
        let held = self.card.kv_cap;
        let mut round = Round::default();
        loop {
            let Ok(note) = self.notes.recv() else {
                return Err(self.gone());
            };
            if let Some((tokens, secs)) = stamp(&note, "prefill:") {
                (round.new, round.read) = (tokens, secs);
            } else if let Some((tokens, secs)) = stamp(&note, "generate:") {
                (round.written, round.write) = (tokens, secs);
            } else if note.starts_with("finish:") {
                round.moved = held > 0 && self.card.kv_cap > held;
                return Ok((written, round));
            } else if let Some(card) = card(&note) {
                self.card = card;
            } else if !note.starts_with("LLMK_GPU_MEM") {
                self.last = note;
            }
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "{QUIT}");
        let _ = self.stdin.flush();
        let asked = Instant::now();
        while asked.elapsed() < COST_QUIT && matches!(self.child.try_wait(), Ok(None)) {
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Chạy một phiên: phần đầu prompt, `plan.short` lượt ngắn, rồi `cycles` vòng nhiều cỡ.
fn trace(probe: &Probe<'_>, set: Setting, cycles: usize) -> Result<Trace, String> {
    let mut session = Session::open(probe.exe, probe.job, set)?;
    let mut ids = probe.head.to_vec();
    let (written, _) = session.next(&ids)?;
    ids.extend(written);
    std::thread::sleep(COST_SETTLE);
    let mut out = Trace {
        start: ids.len(),
        ..Trace::default()
    };
    let sizes = std::iter::repeat_n(COST_READ, probe.plan.short)
        .chain((0..cycles).flat_map(|_| COST_SIZES.map(size)));
    let mut text = probe.tail.iter().copied().cycle();
    for (i, new) in sizes.enumerate() {
        ids.extend(text.by_ref().take(new));
        let (written, round) = session.next(&ids)?;
        // Không giữ được phần đã đọc thì mỗi lượt đọc lại từ đầu, số đo không còn nghĩa.
        if round.new > new + COST_WRITE as usize {
            return Err(llmk_env::text!(
                "serve đọc lại {} token ở một lượt chỉ nối thêm {new}: model hoặc cấu hình này không giữ phần đã đọc, nên không đo được",
                "serve read {} tokens again in a turn that appended only {new}: this model or setup does not keep what was read, so nothing can be measured",
                round.new
            ));
        }
        ids.extend(written);
        if i < probe.plan.short {
            out.short.push(round);
        } else {
            out.mixed.push(round);
        }
    }
    out.card = session.card;
    Ok(out)
}

/// Mỗi vòng chạy ba phiên xen kẽ: nền, nấc K/V nhỏ nhất, cache expert nhỏ hơn.
fn run_all(probe: &Probe<'_>, repeats: u32) -> Result<Runs, String> {
    let mut runs = Runs::default();
    for round in 1..=repeats {
        let wide = Setting {
            step: KV_STEP_MAX,
            cap: None,
        };
        let base = trace(probe, wide, probe.plan.cycles)?;
        let small = trace(
            probe,
            Setting {
                step: KV_STEP_MIN,
                ..wide
            },
            0,
        )?;
        // Mọi vòng bớt cùng một số ô, tính theo phiên nền đầu tiên.
        let full = runs.base.first().unwrap_or(&base).card.cap;
        let cap = full * COST_CAP.0 / COST_CAP.1;
        let capped = match cap {
            0 => None,
            cap => Some(trace(
                probe,
                Setting {
                    cap: Some(cap),
                    ..wide
                },
                0,
            )?),
        };
        progress(
            round,
            repeats,
            &base,
            &small,
            capped.as_ref().map(|c| (cap, c)),
        );
        runs.base.push(base);
        runs.small.push(small);
        runs.capped.extend(capped);
    }
    Ok(runs)
}

pub(crate) fn costs(mut tune: TuneJob, input: Prompt) -> Result<(), Stop> {
    let job = &mut tune.job;
    if !job.model.is_file() {
        return Err(Stop::Data(llmk_env::text!(
            "không thấy model {}",
            "model {} not found",
            job.model.display()
        )));
    }
    let (text, _) = load_prompt(&job.model, input)?;
    if text.len() < COST_PROMPT_MIN {
        return Err(Stop::Usage(llmk_env::text!(
            "--costs cần prompt từ {COST_PROMPT_MIN} token, prompt này có {}",
            "--costs needs a prompt of at least {COST_PROMPT_MIN} tokens, this one has {}",
            text.len()
        )));
    }
    // Một phần ba đầu là prompt, phần còn lại là văn bản nối dần vào các lượt.
    let (head, tail) = text.split_at(text.len() / 3);
    let turn = crate::auto::Turn {
        prompt: head.len(),
        new: full_len() as u32,
    };
    crate::auto::settle(job, Some(turn))?;
    let job = &tune.job;
    if !job.gpu {
        return Err(Stop::Usage(
            llmk_env::tr!(
                "--costs chỉ đo khi chạy bằng card",
                "--costs only measures runs on the card"
            )
            .into(),
        ));
    }
    let plan = plan(head.len(), job.ctx).ok_or_else(|| {
        Stop::Usage(llmk_env::text!(
            "ngữ cảnh {} không đủ chỗ: sau {} token prompt cần ít nhất {} vị trí",
            "a context of {} has no room: after {} prompt tokens it needs at least {} positions",
            job.ctx,
            head.len(),
            COST_WRITE as usize + 1 + COST_ROUNDS_MIN * round_len() + cycle_len()
        ))
    })?;
    let key = key(job).map_err(Stop::Data)?;
    let exe = std::env::current_exe().map_err(|err| Stop::Data(err.to_string()))?;
    let probe = Probe {
        exe: &exe,
        job,
        head,
        tail,
        plan,
    };
    intro(&key, &probe, tune.repeats);
    let runs = run_all(&probe, tune.repeats).map_err(Stop::Data)?;
    report(&runs);
    Ok(())
}
