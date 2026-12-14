//! D6: `llmk tune` đo vài cấu hình `LLMK_*` trên máy này bằng chính lệnh `bench`, chỉ giữ cấu
//! hình sinh đúng ID và thắng ổn định, rồi lưu theo card, driver, model và trần RAM.
//! `llmk run|bench --tuned` đọc lại file đó. Biến người dùng đã đặt luôn thắng giá trị tune.
//! Xem `docs/D6.md`.

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::args::{Job, TuneJob};
use crate::error::Stop;
use crate::ids::read_ids;

const MAGIC: &str = "llmk-tune 1";

/// Cấu hình thử mặc định trên GPU. Mỗi mục là một biến đang mặc định tắt.
const GPU_TRIALS: &[(&llmk_env::Var, &str)] = &[
    (&llmk_env::VERIFY, "14"),
    (&llmk_env::GPU_G3, "3"),
    (&llmk_env::GPU_G4, "1"),
];

/// Biến làm lệch phép đo hoặc ghi file của người dùng: bỏ khỏi tiến trình con.
const QUIET: &[&llmk_env::Var] = &[
    &llmk_env::PROFILE,
    &llmk_env::TIMING,
    &llmk_env::PLAN,
    &llmk_env::LOGITS_DUMP,
    &llmk_env::GPU_KERNEL_PROFILE,
    &llmk_env::GPU_MEM,
];

/// Chính sách expert cố định cho lượt kiểm ID: mọi expert routed tính trên CPU, nên hai lượt
/// chạy cùng cấu hình cho cùng ID và ID khác nhau là do cấu hình đang thử.
const FIXED: &[(&llmk_env::Var, &str)] = &[
    (&llmk_env::GPU_INSERT, "0"),
    (&llmk_env::PREFILL_GPU, "0"),
    (&llmk_env::PREFILL_WARM, "0"),
];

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
    set: Vec<(String, String)>,
    base: Option<f64>,
    tuned: Option<f64>,
    runs: Option<u32>,
    prompt: Option<usize>,
}

impl Draft {
    fn finish(self) -> Result<Entry, String> {
        fn need<T>(value: Option<T>, name: &str) -> Result<T, String> {
            value.ok_or_else(|| format!("thiếu `{name}`"))
        }
        Ok(Entry {
            key: Key {
                backend: need(self.backend, "backend")?,
                device: need(self.device, "device")?,
                driver: need(self.driver, "driver")?,
                model: need(self.model, "model")?,
                model_id: need(self.model_id, "model_id")?,
                ram: need(self.ram, "ram")?,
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
    let var = llmk_env::find(name).ok_or_else(|| format!("{name}: biến không tồn tại"))?;
    if value.trim().is_empty() {
        return Err(format!("{name}: thiếu giá trị"));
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
            Some((at, _)) => return Err(format!("dòng {at}: cần `{MAGIC}`")),
            None => return Err(format!("file rỗng, cần `{MAGIC}`")),
        }
        let mut entries = Vec::new();
        let mut draft: Option<Draft> = None;
        for (at, line) in lines {
            let fail = |why: String| format!("dòng {at}: {why}");
            match (line, draft.as_mut()) {
                ("entry", None) => draft = Some(Draft::default()),
                ("entry", Some(_)) => return Err(fail("thiếu `end` trước `entry`".into())),
                ("end", Some(_)) => {
                    let done = draft.take().expect("đang trong entry");
                    entries.push(done.finish().map_err(fail)?);
                }
                (_, None) => return Err(fail(format!("`{line}` nằm ngoài entry"))),
                (_, Some(draft)) => {
                    let (name, value) = line
                        .split_once('=')
                        .ok_or_else(|| fail(format!("cần `tên=giá trị`, nhận `{line}`")))?;
                    let number = || {
                        value
                            .parse::<f64>()
                            .ok()
                            .filter(|v| v.is_finite() && *v >= 0.0)
                            .ok_or_else(|| fail(format!("{name}: `{value}` không phải số")))
                    };
                    let whole = || {
                        value
                            .parse::<u64>()
                            .map_err(|_| fail(format!("{name}: `{value}` không phải số nguyên")))
                    };
                    let text = || {
                        if value.is_empty() {
                            Err(fail(format!("{name}: thiếu giá trị")))
                        } else {
                            Ok(Some(value.to_string()))
                        }
                    };
                    match name {
                        "backend" if matches!(value, "gpu" | "cpu") => draft.backend = text()?,
                        "backend" => return Err(fail(format!("backend `{value}` không rõ"))),
                        "device" => draft.device = text()?,
                        "driver" => draft.driver = text()?,
                        "model" => draft.model = text()?,
                        "model_id" => draft.model_id = text()?,
                        "ram" => draft.ram = Some(whole()?),
                        "base_tok_s" => draft.base = Some(number()?),
                        "tuned_tok_s" => draft.tuned = Some(number()?),
                        "runs" => draft.runs = Some(whole()? as u32),
                        "prompt_ids" => draft.prompt = Some(whole()? as usize),
                        "set" => {
                            let (var, setting) = value
                                .split_once('=')
                                .ok_or_else(|| fail(format!("set cần `TÊN=GIÁ_TRỊ`: `{value}`")))?;
                            check_setting(var, setting).map_err(fail)?;
                            draft.set.push((var.to_string(), setting.to_string()));
                        }
                        _ => return Err(fail(format!("trường `{name}` không rõ"))),
                    }
                }
            }
        }
        if draft.is_some() {
            return Err("thiếu `end` ở cuối file".into());
        }
        Ok(Self { entries })
    }

    pub(crate) fn render(&self) -> String {
        let mut out =
            format!("{MAGIC}\n# Do `llmk tune` ghi. Xoá file này để về cấu hình mặc định.\n");
        for entry in &self.entries {
            let key = &entry.key;
            out.push_str(&format!(
                "\nentry\nbackend={}\ndevice={}\ndriver={}\nmodel={}\nmodel_id={}\nram={}\n",
                key.backend, key.device, key.driver, key.model, key.model_id, key.ram
            ));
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

    /// Chỉ trả cấu hình khớp đủ card, driver, model và trần RAM. `Err` nêu chỗ lệch.
    pub(crate) fn lookup(&self, key: &Key) -> Result<&Entry, String> {
        if let Some(entry) = self.entries.iter().find(|e| e.key == *key) {
            return Ok(entry);
        }
        let near = self
            .entries
            .iter()
            .find(|e| e.key.backend == key.backend && e.key.model == key.model);
        let Some(near) = near else {
            return Err(format!(
                "chưa có cấu hình {} cho {}",
                key.backend, key.model
            ));
        };
        let mut diff = Vec::new();
        let mut note = |name: &str, now: &str, then: &str| {
            if now != then {
                diff.push(format!("{name} hiện là {now}, lúc tune là {then}"));
            }
        };
        note("card", &key.device, &near.key.device);
        note("driver", &key.driver, &near.key.driver);
        note("model", &key.model_id, &near.key.model_id);
        note("trần RAM", &key.ram.to_string(), &near.key.ram.to_string());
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

/// Prompt cho lượt kiểm ID: 128 ID đầu lặp lại tới 512 ID (hoặc vừa `ctx`). Đoạn lặp làm model
/// chép lại, nhờ đó các đường dự đoán và xác minh nhiều token thật sự chạy trong lượt kiểm.
pub(crate) fn check_plan(ids: &[u32], ctx: u32) -> (Vec<u32>, u32) {
    let new = (ctx / 4).clamp(1, 64);
    let len = (ctx.saturating_sub(new + 1) as usize).clamp(1, 512);
    let unit = &ids[..ids.len().min(128)];
    (unit.iter().copied().cycle().take(len).collect(), new)
}

/// Số trong `(… token/s)` của dòng bắt đầu bằng `label`.
fn rate(stderr: &str, label: &str) -> Option<f64> {
    let line = stderr.lines().find(|line| line.starts_with(label))?;
    let (_, tail) = line.rsplit_once('(')?;
    tail.strip_suffix(" token/s)")?.parse().ok()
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
        let out = cmd
            .output()
            .map_err(|err| format!("không chạy được {}: {err}", self.exe.display()))?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success() {
            let last = stderr.lines().last().unwrap_or("không có thông báo");
            return Err(format!("bench thoát với {}: {last}", out.status));
        }
        let ids =
            token_ids(&String::from_utf8_lossy(&out.stdout)).ok_or("bench không in token_ids")?;
        let generate = rate(&stderr, "generate:").ok_or("bench không in tốc độ generate")?;
        Ok(Run { ids, generate })
    }
}

fn label(set: &[(String, String)]) -> String {
    if set.is_empty() {
        return "mặc định".into();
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
    let mut file = std::fs::File::open(&job.model)
        .map_err(|err| format!("không mở được {}: {err}", job.model.display()))?;
    let len = file.metadata().map_err(|err| err.to_string())?.len();
    let mut head = Vec::new();
    file.by_ref()
        .take(1 << 20)
        .read_to_end(&mut head)
        .map_err(|err| err.to_string())?;
    let (device, driver) = if job.gpu {
        let gpu = llmk_qwen4::gpu_identity()?;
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
pub(crate) fn apply(job: &Job) {
    let path = tune_path(job);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            eprintln!(
                "llmk: tune: chưa có {}, chạy mặc định (tạo bằng `llmk tune`)",
                path.display()
            );
            return;
        }
        Err(err) => {
            eprintln!(
                "llmk: tune: không đọc được {} ({err}), chạy mặc định",
                path.display()
            );
            return;
        }
    };
    let file = match TuneFile::parse(&text) {
        Ok(file) => file,
        Err(why) => {
            eprintln!("llmk: tune: {} hỏng ({why}), chạy mặc định", path.display());
            return;
        }
    };
    let found = key(job).and_then(|key| file.lookup(&key).cloned());
    let entry = match found {
        Ok(entry) => entry,
        Err(why) => {
            eprintln!("llmk: tune: không có cấu hình khớp ({why}), chạy mặc định");
            return;
        }
    };
    if entry.set.is_empty() {
        eprintln!("llmk: tune: mặc định là cấu hình nhanh nhất lúc đo, không đổi gì");
        return;
    }
    for (name, value) in &entry.set {
        // `parse` đã kiểm tên biến và giá trị.
        let Some(var) = llmk_env::find(name) else {
            continue;
        };
        if llmk_env::set_tuned(var, value) {
            eprintln!("llmk: tune: áp dụng {name}={value}");
        } else {
            eprintln!("llmk: tune: giữ {name} người dùng đã đặt, bỏ qua {name}={value}");
        }
    }
    eprintln!(
        "llmk: tune: lúc đo {:.2} → {:.2} token/s",
        entry.base, entry.tuned
    );
}

struct Trial {
    set: Vec<(String, String)>,
    /// `Err` nêu lý do loại.
    state: Result<(), String>,
    rates: Vec<f64>,
}

fn first_diff(a: &[u32], b: &[u32]) -> String {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(at) => format!("ID thứ {} khác mặc định", at + 1),
        None => format!("số ID khác mặc định ({} so với {})", a.len(), b.len()),
    }
}

pub(crate) fn tune(tune: TuneJob) -> Result<(), Stop> {
    let job = &tune.job;
    if !job.model.is_file() {
        return Err(Stop::Data(format!(
            "không thấy model {}",
            job.model.display()
        )));
    }
    if job.ctx == 0 || job.max_new == 0 {
        return Err(Stop::Usage("ctx và max-new phải lớn hơn 0".into()));
    }
    let prompt = read_ids(&job.ids)?;
    if prompt.is_empty() {
        return Err(Stop::Data("file ID rỗng".into()));
    }
    let mut settings: Vec<(String, String)> = Vec::new();
    if job.gpu {
        for (var, value) in GPU_TRIALS {
            settings.push((var.name.to_string(), value.to_string()));
        }
    }
    for (name, value) in &tune.extra {
        check_setting(name, value).map_err(Stop::Usage)?;
        if !settings.contains(&(name.clone(), value.clone())) {
            settings.push((name.clone(), value.clone()));
        }
    }
    let mut managed: Vec<&'static llmk_env::Var> = Vec::new();
    let mut trials: Vec<Trial> = Vec::new();
    for (name, value) in settings {
        let var = llmk_env::find(&name).expect("đã kiểm tên biến");
        if var.is_user_set() {
            eprintln!(
                "llmk tune: {name} đã đặt trong môi trường, giữ nguyên và không thử {name}={value}"
            );
            continue;
        }
        if !managed.iter().any(|v| v.name == var.name) {
            managed.push(var);
        }
        trials.push(Trial {
            set: vec![(name, value)],
            state: Ok(()),
            rates: Vec::new(),
        });
    }
    let key = key(job).map_err(Stop::Data)?;
    let path = tune_path(job);
    let exe = std::env::current_exe().map_err(|err| Stop::Data(err.to_string()))?;
    let bench = Bench {
        exe: &exe,
        job,
        managed,
    };
    eprintln!(
        "llmk tune: {} · driver {} · {} · RAM {} byte · {} cấu hình thử, {} lượt mỗi cấu hình",
        key.device,
        key.driver,
        key.model,
        key.ram,
        trials.len(),
        tune.repeats
    );

    // 1. Kiểm ID với chính sách expert cố định.
    let dir = std::env::temp_dir().join(format!("llmk-tune-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|err| Stop::Data(err.to_string()))?;
    let check_file = dir.join("check.ids");
    let (check_ids, check_new) = check_plan(&prompt, job.ctx);
    let body: Vec<String> = check_ids.iter().map(u32::to_string).collect();
    std::fs::write(&check_file, body.join(" ")).map_err(|err| Stop::Data(err.to_string()))?;
    let outcome = measure(&tune, &bench, &mut trials, &check_file, check_new);
    let _ = std::fs::remove_dir_all(&dir);
    let (base_rates, chosen) = outcome.map_err(Stop::Data)?;

    // 4. Lưu.
    let base = median(&base_rates);
    let (set, tuned) = match chosen {
        Some((set, rates)) => (set, median(&rates)),
        None => (Vec::new(), base),
    };
    let mut file = match std::fs::read_to_string(&path) {
        Ok(text) => TuneFile::parse(&text).unwrap_or_else(|why| {
            let mut bad = path.clone().into_os_string();
            bad.push(".bad");
            let kept = std::fs::rename(&path, &bad).is_ok();
            eprintln!(
                "llmk tune: {} hỏng ({why}), ghi file mới{}",
                path.display(),
                if kept {
                    ", bản cũ đổi tên thành .bad"
                } else {
                    ""
                }
            );
            TuneFile::default()
        }),
        Err(_) => TuneFile::default(),
    };
    let dropped = file.upsert(Entry {
        key,
        set: set.clone(),
        base,
        tuned,
        runs: tune.repeats,
        prompt: prompt.len(),
    });
    std::fs::write(&path, file.render())
        .map_err(|err| Stop::Data(format!("không ghi được {}: {err}", path.display())))?;
    println!(
        "chọn: {} ({base:.2} → {tuned:.2} token/s), lưu vào {}{}",
        label(&set),
        path.display(),
        if dropped > 0 {
            format!(", bỏ {dropped} cấu hình cũ")
        } else {
            String::new()
        }
    );
    println!("dùng: thêm --tuned vào lệnh run hoặc bench");
    Ok(())
}

type Chosen = Option<(Vec<(String, String)>, Vec<f64>)>;

/// Các bước đo của `tune`. Trả tốc độ mặc định và cấu hình được chọn (nếu có).
fn measure(
    tune: &TuneJob,
    bench: &Bench<'_>,
    trials: &mut [Trial],
    check_file: &Path,
    check_new: u32,
) -> Result<(Vec<f64>, Chosen), String> {
    let job = bench.job;
    let reference = bench
        .run(check_file, check_new, &[], true)
        .map_err(|err| format!("lượt kiểm mặc định: {err}"))?;
    let again = bench
        .run(check_file, check_new, &[], true)
        .map_err(|err| format!("lượt kiểm mặc định: {err}"))?;
    if again.ids != reference.ids {
        return Err(format!(
            "cấu hình mặc định không lặp lại được ở lượt kiểm ({}), không có chuẩn để so",
            first_diff(&again.ids, &reference.ids)
        ));
    }
    for trial in trials.iter_mut() {
        trial.state = match bench.run(check_file, check_new, &trial.set, true) {
            Ok(run) if run.ids == reference.ids => Ok(()),
            Ok(run) => Err(first_diff(&run.ids, &reference.ids)),
            Err(err) => Err(err),
        };
        eprintln!(
            "llmk tune: kiểm ID {}: {}",
            label(&trial.set),
            trial
                .state
                .as_ref()
                .map_or_else(String::clone, |_| "đạt".into())
        );
    }

    // 2. Đo tốc độ theo vòng, mỗi vòng xoay thứ tự để tải nền chia đều cho các cấu hình.
    let mut base_rates = Vec::new();
    for round in 0..tune.repeats as usize {
        let live: Vec<usize> = (0..trials.len())
            .filter(|&i| trials[i].state.is_ok())
            .collect();
        let slots = live.len() + 1;
        for slot in 0..slots {
            match (slot + round) % slots {
                0 => {
                    let run = bench
                        .run(&job.ids, job.max_new, &[], false)
                        .map_err(|err| format!("đo mặc định: {err}"))?;
                    eprintln!(
                        "llmk tune: vòng {} mặc định {:.2} token/s",
                        round + 1,
                        run.generate
                    );
                    base_rates.push(run.generate);
                }
                pick => {
                    let trial = &mut trials[live[pick - 1]];
                    match bench.run(&job.ids, job.max_new, &trial.set, false) {
                        Ok(run) => {
                            eprintln!(
                                "llmk tune: vòng {} {} {:.2} token/s",
                                round + 1,
                                label(&trial.set),
                                run.generate
                            );
                            trial.rates.push(run.generate);
                        }
                        Err(err) => trial.state = Err(err),
                    }
                }
            }
        }
    }
    println!(
        "{:<34} {:>10} {:>8}  kết quả",
        "cấu hình", "token/s", "tỉ số"
    );
    let base = median(&base_rates);
    println!("{:<34} {:>10.2} {:>8.3}  chuẩn", "mặc định", base, 1.0);
    let mut winners: Vec<usize> = Vec::new();
    for (i, trial) in trials.iter_mut().enumerate() {
        if trial.state.is_ok() && !wins(&base_rates, &trial.rates, tune.min_gain) {
            trial.state = Err("không thắng ổn định".into());
        }
        let mid = median(&trial.rates);
        println!(
            "{:<34} {:>10.2} {:>8.3}  {}",
            label(&trial.set),
            mid,
            if base > 0.0 { mid / base } else { 0.0 },
            trial
                .state
                .as_ref()
                .map_or_else(|why| format!("loại: {why}"), |_| "nhận".into())
        );
        if trial.state.is_ok() {
            winners.push(i);
        }
    }
    winners.sort_by(|&a, &b| median(&trials[b].rates).total_cmp(&median(&trials[a].rates)));
    let Some(&best) = winners.first() else {
        return Ok((base_rates, None));
    };
    let single = (trials[best].set.clone(), trials[best].rates.clone());
    if winners.len() < 2 {
        return Ok((base_rates, Some(single)));
    }

    // 3. Gộp các cấu hình thắng: chỉ nhận khi bản gộp qua kiểm ID, thắng mặc định và thắng
    // ổn định cả cấu hình đơn tốt nhất trong các vòng đo xen kẽ mới. Bản gộp chỉ ngang cấu
    // hình đơn thì giữ cấu hình đơn: ít biến hơn, ít chỗ sai hơn.
    let combo: Vec<(String, String)> = winners
        .iter()
        .flat_map(|&i| trials[i].set.iter().cloned())
        .collect();
    match bench.run(check_file, check_new, &combo, true) {
        Ok(run) if run.ids == reference.ids => {}
        Ok(run) => {
            println!(
                "{:<34} loại: {}",
                label(&combo),
                first_diff(&run.ids, &reference.ids)
            );
            return Ok((base_rates, Some(single)));
        }
        Err(err) => {
            println!("{:<34} loại: {err}", label(&combo));
            return Ok((base_rates, Some(single)));
        }
    }
    let (mut base2, mut best2, mut combo2) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..tune.repeats as usize {
        for slot in 0..3 {
            let (set, into): (&[(String, String)], &mut Vec<f64>) = match (slot + round) % 3 {
                0 => (&[], &mut base2),
                1 => (&single.0, &mut best2),
                _ => (&combo, &mut combo2),
            };
            match bench.run(&job.ids, job.max_new, set, false) {
                Ok(run) => {
                    eprintln!(
                        "llmk tune: vòng gộp {} {} {:.2} token/s",
                        round + 1,
                        label(set),
                        run.generate
                    );
                    into.push(run.generate);
                }
                Err(err) => {
                    println!("{:<34} loại: {err}", label(set));
                    return Ok((base_rates, Some(single)));
                }
            }
        }
    }
    let ok = wins(&base2, &combo2, tune.min_gain) && wins(&best2, &combo2, tune.min_gain);
    println!(
        "{:<34} {:>10.2} {:>8.3}  {}",
        label(&combo),
        median(&combo2),
        if median(&base2) > 0.0 {
            median(&combo2) / median(&base2)
        } else {
            0.0
        },
        if ok {
            "nhận".to_string()
        } else {
            format!(
                "loại: không thắng ổn định {} ({:.2} token/s cùng vòng)",
                label(&single.0),
                median(&best2)
            )
        }
    );
    if ok {
        Ok((base2, Some((combo, combo2))))
    } else {
        Ok((base_rates, Some(single)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> Key {
        Key {
            backend: "gpu".into(),
            device: "NVIDIA GeForce RTX 4060 (8188 MiB)".into(),
            driver: "581.42".into(),
            model: "m.gguf".into(),
            model_id: "100-00000000000000aa".into(),
            ram: 24 << 30,
        }
    }

    /// Tên biến không có trong registry (ghép lúc chạy để test registry không thấy nó).
    fn ghost() -> String {
        ["LLMK", "NO", "SUCH"].join("_")
    }

    fn entry(key: Key) -> Entry {
        Entry {
            key,
            set: vec![("LLMK_VERIFY".into(), "14".into())],
            base: 48.5,
            tuned: 58.25,
            runs: 3,
            prompt: 4000,
        }
    }

    #[test]
    fn file_round_trips() {
        let mut other = entry(key());
        other.key.ram = 8 << 30;
        other.set.clear();
        let file = TuneFile {
            entries: vec![entry(key()), other],
        };
        let text = file.render();
        assert_eq!(TuneFile::parse(&text).unwrap(), file);
        assert_eq!(TuneFile::parse(MAGIC).unwrap(), TuneFile::default());
    }

    #[test]
    fn damaged_files_are_rejected_whole() {
        let good = TuneFile {
            entries: vec![entry(key())],
        }
        .render();
        let broken = [
            String::new(),
            good.replacen(MAGIC, "llmk-tune 9", 1),
            good.replace("\nend\n", "\n"),
            good.replace("ram=", "ram=x"),
            good.replace("base_tok_s=48.50", "base_tok_s=NaN"),
            good.replace("driver=581.42\n", ""),
            good.replace("set=LLMK_VERIFY=14", &format!("set={}=1", ghost())),
            good.replace("set=LLMK_VERIFY=14", "set=LLMK_VERIFY=nhiều"),
            good.replace("set=LLMK_VERIFY=14", "set=LLMK_VERIFY"),
            good.replace("backend=gpu", "backend=tpu"),
            good.replace("runs=3", "lượt=3"),
            good.replace("\nentry\n", "\nentry\nentry\n"),
            format!("{good}model=x\n"),
            good[..good.len() / 2].to_string(),
        ];
        for text in broken {
            assert!(TuneFile::parse(&text).is_err(), "{text}");
        }
    }

    #[test]
    fn lookup_needs_every_key_field() {
        let file = TuneFile {
            entries: vec![entry(key())],
        };
        assert_eq!(file.lookup(&key()).unwrap().tuned, 58.25);
        let mut driver = key();
        driver.driver = "590.10".into();
        let why = file.lookup(&driver).unwrap_err();
        assert!(
            why.contains("driver hiện là 590.10, lúc tune là 581.42"),
            "{why}"
        );
        let mut model = key();
        model.model_id = "100-00000000000000bb".into();
        assert!(file.lookup(&model).unwrap_err().contains("model hiện là"));
        let mut ram = key();
        ram.ram = 8 << 30;
        assert!(file.lookup(&ram).unwrap_err().contains("trần RAM"));
        let mut card = key();
        card.device = "NVIDIA GeForce RTX 5070 (12282 MiB)".into();
        assert!(file.lookup(&card).unwrap_err().contains("card hiện là"));
        let mut cpu = key();
        cpu.backend = "cpu".into();
        assert!(
            file.lookup(&cpu)
                .unwrap_err()
                .contains("chưa có cấu hình cpu")
        );
    }

    #[test]
    fn upsert_replaces_and_drops_stale_entries() {
        let mut small = entry(key());
        small.key.ram = 8 << 30;
        let mut cpu = entry(key());
        cpu.key.backend = "cpu".into();
        let mut other_model = entry(key());
        other_model.key.model = "khác.gguf".into();
        let mut file = TuneFile {
            entries: vec![
                entry(key()),
                small.clone(),
                cpu.clone(),
                other_model.clone(),
            ],
        };
        // Cùng khoá: thay, không tính là bỏ cấu hình cũ khác máy.
        let mut again = entry(key());
        again.tuned = 60.0;
        assert_eq!(file.upsert(again.clone()), 0);
        assert_eq!(file.entries.len(), 4);
        assert_eq!(file.lookup(&key()).unwrap().tuned, 60.0);
        // Driver mới: mọi mục GPU của model này (cả trần RAM khác) là cấu hình cũ.
        let mut new_driver = entry(key());
        new_driver.key.driver = "590.10".into();
        assert_eq!(file.upsert(new_driver.clone()), 2);
        assert_eq!(file.entries, vec![cpu, other_model, new_driver]);
    }

    #[test]
    fn wins_needs_a_stable_gain() {
        assert!(wins(&[48.0, 48.5, 48.2], &[58.0, 57.0, 59.0], 0.03));
        // Trung vị đạt nhưng có một cặp thua mặc định.
        assert!(!wins(&[48.0, 48.5, 48.2], &[58.0, 47.0, 59.0], 0.03));
        // Hơn mặc định nhưng dưới ngưỡng.
        assert!(!wins(&[48.0, 48.5, 48.2], &[48.5, 49.0, 48.7], 0.03));
        assert!(!wins(&[48.0], &[], 0.03));
        assert!(!wins(&[], &[], 0.03));
        // Ngưỡng âm cho phép chậm hơn trong giới hạn đó.
        assert!(wins(&[48.0, 48.0], &[30.0, 40.0], -1.0));
        assert!(!wins(&[48.0, 48.0], &[30.0, 40.0], -0.2));
    }

    #[test]
    fn check_prompt_repeats_the_head_and_fits_ctx() {
        let ids: Vec<u32> = (0..4000).collect();
        let (prompt, new) = check_plan(&ids, 4352);
        assert_eq!((prompt.len(), new), (512, 64));
        assert_eq!(prompt[..128], ids[..128]);
        assert_eq!(prompt[128..256], ids[..128]);
        let (prompt, new) = check_plan(&[7], 64);
        assert_eq!((prompt, new), (vec![7; 47], 16));
        let (prompt, new) = check_plan(&[7, 8], 2);
        assert_eq!((prompt, new), (vec![7], 1));
    }

    #[test]
    fn bench_output_is_parsed() {
        let stderr = "llmk: GPU …\nprefill: 3999 token trong 12.13s (329.54 token/s)\ngenerate: 256 token trong 5.28s (48.47 token/s)\n";
        assert_eq!(rate(stderr, "generate:"), Some(48.47));
        assert_eq!(rate(stderr, "prefill:"), Some(329.54));
        assert_eq!(rate("generate: lỗi", "generate:"), None);
        assert_eq!(
            token_ids("{\"token_ids\":[1,22,333]}\n"),
            Some(vec![1, 22, 333])
        );
        assert_eq!(token_ids("{\"token_ids\":[]}"), Some(vec![]));
        assert_eq!(token_ids("{\"token_ids\":[1,x]}"), None);
        assert_eq!(token_ids("không có"), None);
    }

    #[test]
    fn settings_follow_the_registry() {
        assert!(check_setting("LLMK_VERIFY", "14").is_ok());
        assert!(check_setting("LLMK_VERIFY", "").is_err());
        assert!(check_setting("LLMK_VERIFY", "abc").is_err());
        assert!(check_setting("LLMK_GPU_ROUTE", "2").is_err());
        assert!(check_setting(&ghost(), "1").is_err());
    }
}
