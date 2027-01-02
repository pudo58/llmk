//! D6: `llmk tune` đo vài cấu hình `LLMK_*` trên máy này bằng chính lệnh `bench`, chỉ giữ cấu
//! hình sinh đúng ID và thắng ổn định, rồi lưu theo card, driver, model và trần RAM.
//! `llmk run|bench --tuned` đọc lại file đó. Biến người dùng đã đặt luôn thắng giá trị tune.
//! Xem `docs/GUIDE.vi.md`.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::args::{Job, TuneJob};
use crate::error::Stop;
use crate::ids::read_ids;
use llmk_consts::cli::tune::{FIXED, GPU_TRIALS, MAGIC, PREFILL_FLOOR, QUIET};

mod measure;
pub(crate) use measure::*;
mod costs;
pub(crate) use costs::costs;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    /// `gpu` hoặc `cpu`.
    pub backend: String,
    pub device: String,
    pub driver: String,
    /// Tên file model.
    pub model: String,
    /// Kích thước và hash phần đầu file model.
    pub model_id: String,
    pub ram: u64,
    /// Ngữ cảnh lúc đo. 0: mục ghi khi khoá chưa có ngữ cảnh, khớp mọi ngữ cảnh.
    pub ctx: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Entry {
    pub key: Key,
    pub set: Vec<(String, String)>,
    pub base: f64,
    pub tuned: f64,
    pub runs: u32,
    pub prompt: usize,
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct TuneFile {
    pub entries: Vec<Entry>,
}

#[derive(Default)]
struct Draft {
    backend: Option<String>,
    device: Option<String>,
    driver: Option<String>,
    model: Option<String>,
    model_id: Option<String>,
    ram: Option<u64>,
    ctx: Option<u32>,
    set: Vec<(String, String)>,
    base: Option<f64>,
    tuned: Option<f64>,
    runs: Option<u32>,
    prompt: Option<usize>,
}

impl Draft {
    fn finish(self) -> Result<Entry, String> {
        fn need<T>(value: Option<T>, name: &str) -> Result<T, String> {
            value.ok_or_else(|| llmk_env::text!("thiếu `{name}`", "missing `{name}`"))
        }
        Ok(Entry {
            key: Key {
                backend: need(self.backend, "backend")?,
                device: need(self.device, "device")?,
                driver: need(self.driver, "driver")?,
                model: need(self.model, "model")?,
                model_id: need(self.model_id, "model_id")?,
                ram: need(self.ram, "ram")?,
                ctx: self.ctx.unwrap_or(0),
            },
            set: self.set,
            base: need(self.base, "base_tok_s")?,
            tuned: need(self.tuned, "tuned_tok_s")?,
            runs: need(self.runs, "runs")?,
            prompt: need(self.prompt, "prompt_ids")?,
        })
    }
}

/// Kiểm một cặp `TÊN=GIÁ_TRỊ` theo registry `llmk_env`.
fn check_setting(name: &str, value: &str) -> Result<&'static llmk_env::Var, String> {
    let var = llmk_env::find(name)
        .ok_or_else(|| llmk_env::text!("{name}: biến không tồn tại", "{name}: no such variable"))?;
    if !llmk_consts::cli::tune::TUNABLE
        .iter()
        .any(|v| v.name == name)
    {
        return Err(llmk_env::text!(
            "{name}: không phải tham số hiệu năng cho tune",
            "{name}: not a performance setting for tune"
        ));
    }
    if value.trim().is_empty() {
        return Err(llmk_env::text!(
            "{name}: thiếu giá trị",
            "{name}: missing value"
        ));
    }
    var.validate(value)
        .map_err(|why| format!("{name}={value}: {why}"))?;
    Ok(var)
}

impl TuneFile {
    /// File sai ở bất kỳ dòng nào thì bị từ chối cả file, không dùng nửa chừng.
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let mut lines = text
            .lines()
            .enumerate()
            .map(|(i, line)| (i + 1, line.trim()))
            .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'));
        match lines.next() {
            Some((_, MAGIC)) => {}
            Some((at, _)) => {
                return Err(llmk_env::text!(
                    "dòng {at}: cần `{MAGIC}`",
                    "line {at}: needs `{MAGIC}`"
                ));
            }
            None => {
                return Err(llmk_env::text!(
                    "file rỗng, cần `{MAGIC}`",
                    "empty file, needs `{MAGIC}`"
                ));
            }
        }
        let mut entries = Vec::new();
        let mut draft: Option<Draft> = None;
        for (at, line) in lines {
            let fail = |why: String| llmk_env::text!("dòng {at}: {why}", "line {at}: {why}");
            match (line, draft.as_mut()) {
                ("entry", None) => draft = Some(Draft::default()),
                ("entry", Some(_)) => {
                    return Err(fail(
                        llmk_env::tr!("thiếu `end` trước `entry`", "missing `end` before `entry`")
                            .into(),
                    ));
                }
                ("end", Some(_)) => {
                    let done = draft.take().expect("đang trong entry");
                    entries.push(done.finish().map_err(fail)?);
                }
                (_, None) => {
                    return Err(fail(llmk_env::text!(
                        "`{line}` nằm ngoài entry",
                        "`{line}` is outside an entry"
                    )));
                }
                (_, Some(draft)) => {
                    let (name, value) = line.split_once('=').ok_or_else(|| {
                        fail(llmk_env::text!(
                            "cần `tên=giá trị`, nhận `{line}`",
                            "needs `name=value`, got `{line}`"
                        ))
                    })?;
                    let number = || {
                        value
                            .parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite() && *v >= 0.0)
                            .ok_or_else(|| {
                                fail(llmk_env::text!(
                                    "{name}: `{value}` không phải số",
                                    "{name}: `{value}` is not a number"
                                ))
                            })
                    };
                    let whole = || {
                        value.parse::<u64>().map_err(|_| {
                            fail(llmk_env::text!(
                                "{name}: `{value}` không phải số nguyên",
                                "{name}: `{value}` is not a whole number"
                            ))
                        })
                    };
                    let text = || {
                        if value.is_empty() {
                            Err(fail(llmk_env::text!(
                                "{name}: thiếu giá trị",
                                "{name}: missing value"
                            )))
                        } else {
                            Ok(Some(value.to_string()))
                        }
                    };
                    match name {
                        "backend" if matches!(value, "gpu" | "cpu") => draft.backend = text()?,
                        "backend" => {
                            return Err(fail(llmk_env::text!(
                                "backend `{value}` không rõ",
                                "unknown backend `{value}`"
                            )));
                        }
                        "device" => draft.device = text()?,
                        "driver" => draft.driver = text()?,
                        "model" => draft.model = text()?,
                        "model_id" => draft.model_id = text()?,
                        "ram" => draft.ram = Some(whole()?),
                        "ctx" => {
                            let ctx = u32::try_from(whole()?).ok().filter(|&ctx| ctx > 0);
                            draft.ctx = Some(ctx.ok_or_else(|| {
                                fail(llmk_env::text!(
                                    "ctx: `{value}` ngoài khoảng",
                                    "ctx: `{value}` is out of range"
                                ))
                            })?);
                        }
                        "base_tok_s" => draft.base = Some(number()?),
                        "tuned_tok_s" => draft.tuned = Some(number()?),
                        "runs" => draft.runs = Some(whole()? as u32),
                        "prompt_ids" => draft.prompt = Some(whole()? as usize),
                        "set" => {
                            let (var, setting) = value.split_once('=').ok_or_else(|| {
                                fail(llmk_env::text!(
                                    "set cần `TÊN=GIÁ_TRỊ`: `{value}`",
                                    "set needs `NAME=VALUE`: `{value}`"
                                ))
                            })?;
                            check_setting(var, setting).map_err(fail)?;
                            draft.set.push((var.to_string(), setting.to_string()));
                        }
                        _ => {
                            return Err(fail(llmk_env::text!(
                                "trường `{name}` không rõ",
                                "unknown field `{name}`"
                            )));
                        }
                    }
                }
            }
        }
        if draft.is_some() {
            return Err(llmk_env::tr!(
                "thiếu `end` ở cuối file",
                "missing `end` at the end of the file"
            )
            .into());
        }
        Ok(Self { entries })
    }

    pub(crate) fn render(&self) -> String {
        let mut out = llmk_env::text!(
            "{MAGIC}\n# Do `llmk tune` ghi. Xoá file này để về cấu hình mặc định.\n",
            "{MAGIC}\n# Written by `llmk tune`. Delete this file to go back to the default settings.\n"
        );
        for entry in &self.entries {
            let key = &entry.key;
            out.push_str(&format!(
                "\nentry\nbackend={}\ndevice={}\ndriver={}\nmodel={}\nmodel_id={}\nram={}\n",
                key.backend, key.device, key.driver, key.model, key.model_id, key.ram
            ));
            if key.ctx > 0 {
                out.push_str(&format!("ctx={}\n", key.ctx));
            }
            for (name, value) in &entry.set {
                out.push_str(&format!("set={name}={value}\n"));
            }
            out.push_str(&format!(
                "base_tok_s={:.2}\ntuned_tok_s={:.2}\nruns={}\nprompt_ids={}\nend\n",
                entry.base, entry.tuned, entry.runs, entry.prompt
            ));
        }
        out
    }

    /// Chỉ trả cấu hình khớp đủ card, driver, model, trần RAM và ngữ cảnh. Mục không ghi ngữ cảnh khớp mọi
    /// ngữ cảnh, xét sau mục đúng ngữ cảnh. `Err` nêu chỗ lệch.
    pub(crate) fn lookup(&self, key: &Key) -> Result<&Entry, String> {
        let any = Key {
            ctx: 0,
            ..key.clone()
        };
        let exact = |want: &Key| self.entries.iter().find(|e| e.key == *want);
        if let Some(entry) = exact(key).or_else(|| exact(&any)) {
            return Ok(entry);
        }
        let near = self
            .entries
            .iter()
            .find(|e| e.key.backend == key.backend && e.key.model == key.model);
        let Some(near) = near else {
            return Err(llmk_env::text!(
                "chưa có cấu hình {} cho {}",
                "no {} settings for {} yet",
                key.backend,
                key.model
            ));
        };
        let mut diff = Vec::new();
        let mut note = |name: &str, now: &str, then: &str| {
            if now != then {
                diff.push(llmk_env::text!(
                    "{name} hiện là {now}, lúc tune là {then}",
                    "{name} is now {now}, was {then} when tuned"
                ));
            }
        };
        note("card", &key.device, &near.key.device);
        note("driver", &key.driver, &near.key.driver);
        note("model", &key.model_id, &near.key.model_id);
        note(
            llmk_env::tr!("trần RAM", "RAM budget"),
            &key.ram.to_string(),
            &near.key.ram.to_string(),
        );
        if near.key.ctx > 0 {
            note(
                llmk_env::tr!("ngữ cảnh", "context"),
                &key.ctx.to_string(),
                &near.key.ctx.to_string(),
            );
        }
        Err(diff.join("; "))
    }

    /// Ghi `entry`, thay mục cùng khoá. Mục cùng backend và tên model mà khác card, driver
    /// hoặc nội dung model là cấu hình của phần cứng hay model cũ: bỏ. Trả số mục cũ đã bỏ.
    pub(crate) fn upsert(&mut self, entry: Entry) -> usize {
        let key = entry.key.clone();
        let stale = |old: &Key| {
            old.backend == key.backend
                && old.model == key.model
                && (old.device != key.device
                    || old.driver != key.driver
                    || old.model_id != key.model_id)
        };
        let dropped = self.entries.iter().filter(|e| stale(&e.key)).count();
        self.entries
            .retain(|old| !stale(&old.key) && old.key != key);
        self.entries.push(entry);
        dropped
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    match sorted.len() {
        0 => 0.0,
        n if n % 2 == 1 => sorted[n / 2],
        n => (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0,
    }
}

/// Thắng ổn định: trung vị tỉ số theo cặp đạt `gain` và không cặp nào thua mặc định.
pub(crate) fn wins(base: &[f64], cand: &[f64], gain: f64) -> bool {
    if base.is_empty() || base.len() != cand.len() {
        return false;
    }
    let ratios: Vec<f64> = base
        .iter()
        .zip(cand)
        .map(|(b, c)| if *b > 0.0 { c / b } else { 1.0 })
        .collect();
    let floor = (1.0 + gain).min(1.0);
    ratios.iter().all(|r| *r >= floor) && median(&ratios) >= 1.0 + gain
}

/// Tỉ số trung vị prefill so với mặc định không dưới `PREFILL_FLOOR`. Prompt một token không có
/// prefill nên không xét. `gain` âm (chỉ dùng để thử) nới sàn theo.
pub(crate) fn prefill_ok(base: f64, cand: f64, gain: f64) -> bool {
    base <= 0.0 || cand / base >= PREFILL_FLOOR.min(1.0 + gain)
}

/// Prompt cho lượt kiểm ID: 128 ID đầu lặp lại tới 512 ID (hoặc vừa `ctx`). Đoạn lặp làm model
/// chép lại, nhờ đó các đường dự đoán và xác minh nhiều token thật sự chạy trong lượt kiểm.
pub(crate) fn check_plan(ids: &[u32], ctx: u32) -> (Vec<u32>, u32) {
    let new = (ctx / 4).clamp(1, 64);
    let len = (ctx.saturating_sub(new + 1) as usize).clamp(1, 512);
    let unit = &ids[..ids.len().min(128)];
    (unit.iter().copied().cycle().take(len).collect(), new)
}

/// Số trong `(… token/s)` của dòng bắt đầu bằng `label`, bản tiếng Việt hay tiếng Anh.
fn rate(stderr: &str, label: &str) -> Option<f64> {
    let line = stderr.lines().find(|line| line.starts_with(label))?;
    let (_, tail) = line.rsplit_once('(')?;
    tail.split_whitespace().next()?.parse().ok()
}

fn token_ids(stdout: &str) -> Option<Vec<u32>> {
    let (_, tail) = stdout.split_once("\"token_ids\":[")?;
    let (body, _) = tail.split_once(']')?;
    if body.trim().is_empty() {
        return Some(Vec::new());
    }
    body.split(',').map(|id| id.trim().parse().ok()).collect()
}

struct Run {
    ids: Vec<u32>,
    generate: f64,
    prefill: f64,
}

struct Bench<'a> {
    exe: &'a Path,
    job: &'a Job,
    /// Mọi biến tune quản lý: xoá khỏi tiến trình con trước khi đặt cấu hình đang thử.
    managed: Vec<&'static llmk_env::Var>,
}

impl Bench<'_> {
    fn run(
        &self,
        ids_file: &Path,
        max_new: u32,
        set: &[(String, String)],
        fixed: bool,
    ) -> Result<Run, String> {
        let job = self.job;
        let mut cmd = Command::new(self.exe);
        cmd.arg("bench")
            .arg("--model")
            .arg(&job.model)
            .arg("--ids-file")
            .arg(ids_file)
            .args(["--ctx", &job.ctx.to_string()])
            .args(["--max-new", &max_new.to_string()])
            .args(["--ram", &job.ram.to_string()]);
        if job.state > 0 {
            cmd.args(["--state", &job.state.to_string()]);
        }
        if job.gpu {
            cmd.arg("--gpu");
        }
        for var in QUIET.iter().chain(&self.managed) {
            cmd.env_remove(var.name);
        }
        if fixed {
            for (var, value) in FIXED {
                cmd.env(var.name, value);
            }
        }
        for (name, value) in set {
            cmd.env(name, value);
        }
        let out = cmd.output().map_err(|err| {
            llmk_env::text!(
                "không chạy được {}: {err}",
                "cannot run {}: {err}",
                self.exe.display()
            )
        })?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success() {
            let last = stderr
                .lines()
                .last()
                .unwrap_or(llmk_env::tr!("không có thông báo", "no message"));
            return Err(llmk_env::text!(
                "bench thoát với {}: {last}",
                "bench exited with {}: {last}",
                out.status
            ));
        }
        let ids = token_ids(&String::from_utf8_lossy(&out.stdout)).ok_or(llmk_env::tr!(
            "bench không in token_ids",
            "bench did not print token_ids"
        ))?;
        let generate = rate(&stderr, "generate:").ok_or(llmk_env::tr!(
            "bench không in tốc độ generate",
            "bench did not print the generate speed"
        ))?;
        let prefill = rate(&stderr, "prefill:").ok_or(llmk_env::tr!(
            "bench không in tốc độ prefill",
            "bench did not print the prefill speed"
        ))?;
        Ok(Run {
            ids,
            generate,
            prefill,
        })
    }
}

fn label(set: &[(String, String)]) -> String {
    if set.is_empty() {
        return llmk_env::tr!("mặc định", "default").into();
    }
    let parts: Vec<String> = set.iter().map(|(n, v)| format!("{n}={v}")).collect();
    parts.join(" ")
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn key(job: &Job) -> Result<Key, String> {
    use std::io::Read;
    let mut file = std::fs::File::open(&job.model).map_err(|err| {
        llmk_env::text!(
            "không mở được {}: {err}",
            "cannot open {}: {err}",
            job.model.display()
        )
    })?;
    let len = file.metadata().map_err(|err| err.to_string())?.len();
    let mut head = Vec::new();
    file.by_ref()
        .take(1 << 20)
        .read_to_end(&mut head)
        .map_err(|err| err.to_string())?;
    let (device, driver) = if job.gpu {
        let gpu = llmk_decoder::gpu_identity()?;
        (
            format!("{} ({} MiB)", gpu.name, gpu.total_bytes >> 20),
            gpu.driver,
        )
    } else {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        (format!("cpu ({threads} luồng)"), "-".to_string())
    };
    Ok(Key {
        backend: if job.gpu { "gpu" } else { "cpu" }.into(),
        device,
        driver,
        model: job
            .model
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        model_id: format!("{len}-{:016x}", fnv(&head)),
        ram: job.ram,
        ctx: job.ctx,
    })
}

fn tune_path(job: &Job) -> PathBuf {
    job.tune_file.clone().unwrap_or_else(|| {
        let mut name = job.model.clone().into_os_string();
        name.push(".llmk-tune");
        PathBuf::from(name)
    })
}

/// `--tuned`: áp cấu hình đã lưu. Thiếu file, file hỏng hoặc không khớp máy thì chạy mặc định.
/// `quiet`: người dùng không yêu cầu nên không báo khi chưa có cấu hình cho máy này.
pub(crate) fn apply(job: &Job, quiet: bool) {
    let path = tune_path(job);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && quiet => return,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            llmk_env::say!(
                "llmk: tune: chưa có {}, chạy mặc định (tạo bằng `llmk tune`)",
                "llmk: tune: {} does not exist yet, running with defaults (create it with `llmk tune`)",
                path.display()
            );
            return;
        }
        Err(err) => {
            llmk_env::say!(
                "llmk: tune: không đọc được {} ({err}), chạy mặc định",
                "llmk: tune: cannot read {} ({err}), running with defaults",
                path.display()
            );
            return;
        }
    };
    let file = match TuneFile::parse(&text) {
        Ok(file) => file,
        Err(why) => {
            llmk_env::say!(
                "llmk: tune: {} hỏng ({why}), chạy mặc định",
                "llmk: tune: {} is corrupt ({why}), running with defaults",
                path.display()
            );
            return;
        }
    };
    let found = key(job).and_then(|key| file.lookup(&key).cloned());
    let entry = match found {
        Ok(entry) => entry,
        Err(_) if quiet => return,
        Err(why) => {
            llmk_env::say!(
                "llmk: tune: không có cấu hình khớp ({why}), chạy mặc định",
                "llmk: tune: no matching settings ({why}), running with defaults"
            );
            return;
        }
    };
    if entry.set.is_empty() {
        if quiet {
            return;
        }
        llmk_env::say!(
            "llmk: tune: mặc định là cấu hình nhanh nhất lúc đo, không đổi gì",
            "llmk: tune: the defaults were the fastest settings when measured, nothing changed"
        );
        return;
    }
    for (name, value) in &entry.set {
        // `parse` đã kiểm tên biến và giá trị.
        let Some(var) = llmk_env::find(name) else {
            continue;
        };
        if llmk_env::set_tuned(var, value) {
            llmk_env::say!(
                "llmk: tune: áp dụng {name}={value}",
                "llmk: tune: applying {name}={value}"
            );
        } else {
            llmk_env::say!(
                "llmk: tune: giữ {name} người dùng đã đặt, bỏ qua {name}={value}",
                "llmk: tune: keeping {name} as you set it, ignoring {name}={value}"
            );
        }
    }
    llmk_env::say!(
        "llmk: tune: lúc đo {:.2} → {:.2} token/s",
        "llmk: tune: when measured, {:.2} → {:.2} tokens/s",
        entry.base,
        entry.tuned
    );
}

#[cfg(test)]
mod tests;
