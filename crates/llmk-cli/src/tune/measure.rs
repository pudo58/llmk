//! `llmk tune`: thử từng cấu hình, đo, so với nền và chọn.

use super::*;
use crate::args::{Prompt, PromptSource};
use crate::ids::format_ids;
use llmk_consts::cli::auto::NEW_FIXED;

pub(super) struct Trial {
    pub(super) set: Vec<(String, String)>,
    /// `Err` nêu lý do loại.
    pub(super) state: Result<(), String>,
    pub(super) runs: Samples,
}

/// Các lượt đo thật của một cấu hình, theo vòng.
#[derive(Clone, Default)]
pub(super) struct Samples {
    pub(super) rates: Vec<f64>,
    prefill: Vec<f64>,
    ids: Vec<Vec<u32>>,
}

impl Samples {
    fn push(&mut self, run: Run) {
        self.rates.push(run.generate);
        self.prefill.push(run.prefill);
        self.ids.push(run.ids);
    }

    /// Số vòng sinh ID khác lượt mặc định cùng vòng.
    fn differs(&self, base: &Self) -> usize {
        self.ids
            .iter()
            .zip(&base.ids)
            .filter(|(a, b)| a != b)
            .count()
    }

    /// Vì sao không nhận cấu hình này, `None` khi nó thắng `base`.
    fn loses(&self, base: &Self, gain: f64) -> Option<String> {
        if !wins(&base.rates, &self.rates, gain) {
            return Some(llmk_env::tr!("không thắng ổn định", "does not win consistently").into());
        }
        let (now, then) = (median(&self.prefill), median(&base.prefill));
        (!prefill_ok(then, now, gain)).then(|| {
            llmk_env::text!(
                "prefill chậm hơn mặc định ({:.0}%)",
                "prefill slower than default ({:.0}%)",
                100.0 * now / then
            )
        })
    }

    fn row(&self, name: &str, base: &Self, result: &str) {
        let ratio = |now: f64, then: f64| if then > 0.0 { now / then } else { 0.0 };
        let (rate, prefill) = (median(&self.rates), median(&self.prefill));
        println!(
            "{name:<34} {rate:>10.2} {:>8.3} {prefill:>10.2} {:>8.3}  {result}",
            ratio(rate, median(&base.rates)),
            ratio(prefill, median(&base.prefill)),
        );
    }
}

fn header() {
    llmk_env::show!(
        "{:<34} {:>10} {:>8} {:>10} {:>8}  kết quả",
        "{:<34} {:>10} {:>8} {:>10} {:>8}  result",
        llmk_env::tr!("cấu hình", "setting"),
        llmk_env::tr!("token/s", "tokens/s"),
        llmk_env::tr!("tỉ số", "ratio"),
        "prefill",
        llmk_env::tr!("tỉ số", "ratio")
    );
}

/// ID của lượt đo thật có thể khác mặc định dù đã qua lượt kiểm: chính sách expert mặc định
/// cũng đổi theo tốc độ máy. Chỉ báo, không loại.
fn note_ids(name: &str, runs: &Samples, base: &Samples) {
    let n = runs.differs(base);
    if n > 0 {
        llmk_env::show!(
            "{name:<34} sinh ID khác mặc định ở {n}/{} vòng đo",
            "{name:<34} generated IDs that differ from default in {n}/{} measurement rounds",
            runs.ids.len()
        );
    }
}

/// File tune đang có. Chỉ thiếu file mới coi là chưa có gì; không đọc được thì dừng trước khi đo.
fn load_file(path: &Path) -> Result<TuneFile, Stop> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(TuneFile::default()),
        Err(err) => {
            return Err(Stop::Data(llmk_env::text!(
                "không đọc được {}: {err}",
                "cannot read {}: {err}",
                path.display()
            )));
        }
    };
    let parsed = String::from_utf8(bytes)
        .map_err(|_| llmk_env::tr!("không phải UTF-8", "not UTF-8").to_string())
        .and_then(|text| TuneFile::parse(&text));
    let why = match parsed {
        Ok(file) => return Ok(file),
        Err(why) => why,
    };
    let mut bad = path.to_path_buf().into_os_string();
    bad.push(".bad");
    std::fs::rename(path, &bad).map_err(|err| {
        Stop::Data(llmk_env::text!(
            "{} hỏng ({why}) và không đổi tên được thành .bad: {err}",
            "{} is corrupt ({why}) and cannot be renamed to .bad: {err}",
            path.display()
        ))
    })?;
    llmk_env::say!(
        "llmk tune: {} hỏng ({why}), bản cũ đổi tên thành .bad",
        "llmk tune: {} is corrupt ({why}), old copy renamed to .bad",
        path.display()
    );
    Ok(TuneFile::default())
}

/// Ghi qua file tạm cùng thư mục rồi đổi tên, để file cũ còn nguyên nếu ghi dở.
fn save_file(path: &Path, text: &str) -> Result<(), Stop> {
    let tmp = temp_path(path);
    std::fs::write(&tmp, text)
        .and_then(|()| std::fs::rename(&tmp, path))
        .map_err(|err| {
            let _ = std::fs::remove_file(&tmp);
            Stop::Data(llmk_env::text!(
                "không ghi được {}: {err}",
                "cannot write {}: {err}",
                path.display()
            ))
        })
}

fn temp_path(path: &Path) -> PathBuf {
    let mut tmp = path.to_path_buf().into_os_string();
    tmp.push(format!(".{}.tmp", std::process::id()));
    PathBuf::from(tmp)
}

/// Thử tạo file cạnh file tune, để không đo xong mới biết không lưu được.
fn check_writable(path: &Path) -> Result<(), Stop> {
    let tmp = temp_path(path);
    std::fs::write(&tmp, "")
        .and_then(|()| std::fs::remove_file(&tmp))
        .map_err(|err| {
            Stop::Data(llmk_env::text!(
                "không ghi được cạnh {}: {err}",
                "cannot write next to {}: {err}",
                path.display()
            ))
        })
}

pub(super) fn first_diff(a: &[u32], b: &[u32]) -> String {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(at) => llmk_env::text!(
            "ID thứ {} khác mặc định",
            "ID at position {} differs from default",
            at + 1
        ),
        None => llmk_env::text!(
            "số ID khác mặc định ({} so với {})",
            "number of IDs differs from default ({} vs {})",
            a.len(),
            b.len()
        ),
    }
}

/// Giữ đường dẫn ID gốc cho bench. Với văn bản, thả tokenizer ngay sau khi mã hoá.
pub(super) fn load_prompt(
    model: &Path,
    input: Prompt,
) -> Result<(Vec<u32>, Option<PathBuf>), Stop> {
    if let PromptSource::Ids(path) = input.source {
        let ids = read_ids(&path)?;
        if ids.is_empty() {
            return Err(Stop::Data(
                llmk_env::tr!("file ID rỗng", "ID file is empty").into(),
            ));
        }
        return Ok((ids, Some(path)));
    }
    let (ids, _) = crate::text::load(model, input.source, input.special, input.chat.as_ref())?;
    if ids.is_empty() {
        return Err(Stop::Data(
            llmk_env::tr!(
                "prompt rỗng sau khi mã hoá",
                "prompt is empty after encoding"
            )
            .into(),
        ));
    }
    eprintln!("llmk tune: prompt {} token", ids.len());
    Ok((ids, None))
}

fn write_ids(path: PathBuf, ids: &[u32]) -> Result<PathBuf, String> {
    std::fs::write(&path, format_ids(ids, " ")).map_err(|err| err.to_string())?;
    Ok(path)
}

pub(crate) fn tune(mut tune: TuneJob, input: Prompt) -> Result<(), Stop> {
    let job = &mut tune.job;
    if !job.model.is_file() {
        return Err(Stop::Data(llmk_env::text!(
            "không thấy model {}",
            "model {} not found",
            job.model.display()
        )));
    }
    if job.ctx == 0 && !job.auto.ctx || job.max_new == 0 && !job.auto.max_new {
        return Err(Stop::Usage(
            llmk_env::tr!(
                "ctx và max-new phải lớn hơn 0",
                "ctx and max-new must be greater than 0"
            )
            .into(),
        ));
    }
    let (prompt, original) = load_prompt(&job.model, input)?;
    let turn = crate::auto::Turn {
        prompt: prompt.len(),
        new: NEW_FIXED,
    };
    crate::auto::settle(job, Some(turn))?;
    let job = &tune.job;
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
            llmk_env::say!(
                "llmk tune: {name} đã đặt trong môi trường, giữ nguyên và không thử {name}={value}",
                "llmk tune: {name} is set in the environment, keeping it and not trying {name}={value}"
            );
            continue;
        }
        if !managed.iter().any(|v| v.name == var.name) {
            managed.push(var);
        }
        trials.push(Trial {
            set: vec![(name, value)],
            state: Ok(()),
            runs: Samples::default(),
        });
    }
    let key = key(job).map_err(Stop::Data)?;
    let path = tune_path(job);
    check_writable(&path)?;
    let mut file = load_file(&path)?;
    let exe = std::env::current_exe().map_err(|err| Stop::Data(err.to_string()))?;
    let bench = Bench {
        exe: &exe,
        job,
        managed,
    };
    llmk_env::say!(
        "llmk tune: {} · driver {} · {} · RAM {} byte · {} cấu hình thử, {} lượt mỗi cấu hình",
        "llmk tune: {} · driver {} · {} · RAM {} bytes · {} settings to try, {} runs each",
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
    // Dọn thư mục cả khi ghi ID hoặc chạy bench thất bại.
    let outcome = (|| {
        let ids_file = match original {
            Some(path) => path,
            None => write_ids(dir.join("prompt.ids"), &prompt)?,
        };
        let (check_ids, check_new) = check_plan(&prompt, job.ctx);
        let check_file = write_ids(dir.join("check.ids"), &check_ids)?;
        let files = Files {
            ids: &ids_file,
            check: &check_file,
            check_new,
        };
        measure(&tune, &bench, &mut trials, files)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    let (base_runs, chosen) = outcome.map_err(Stop::Data)?;

    // 4. Lưu.
    let base = median(&base_runs.rates);
    let (set, tuned) = match chosen {
        Some((set, runs)) => (set, median(&runs.rates)),
        None => (Vec::new(), base),
    };
    let dropped = file.upsert(Entry {
        key,
        set: set.clone(),
        base,
        tuned,
        runs: tune.repeats,
        prompt: prompt.len(),
    });
    save_file(&path, &file.render())?;
    llmk_env::show!(
        "chọn: {} ({base:.2} → {tuned:.2} token/s), lưu vào {}{}",
        "selected: {} ({base:.2} → {tuned:.2} tokens/s), saved to {}{}",
        label(&set),
        path.display(),
        if dropped > 0 {
            llmk_env::text!(
                ", bỏ {dropped} cấu hình cũ",
                ", dropped {dropped} old entries"
            )
        } else {
            String::new()
        }
    );
    llmk_env::show!(
        "dùng: thêm --tuned vào lệnh run hoặc bench",
        "to use it: add --tuned to a run or bench command"
    );
    Ok(())
}

pub(super) type Chosen = Option<(Vec<(String, String)>, Samples)>;

/// Hai file ID của `tune`: prompt đo tốc độ và prompt kiểm ID (sinh `check_new` token).
#[derive(Clone, Copy)]
pub(super) struct Files<'a> {
    pub ids: &'a Path,
    pub check: &'a Path,
    pub check_new: u32,
}

/// Các bước đo của `tune`. Trả các lượt mặc định và cấu hình được chọn (nếu có).
pub(super) fn measure(
    tune: &TuneJob,
    bench: &Bench<'_>,
    trials: &mut [Trial],
    files: Files<'_>,
) -> Result<(Samples, Chosen), String> {
    let want = check_ids(bench, trials, files)?;
    let base = time_trials(tune, bench, trials, files.ids)?;
    header();
    base.row(
        llmk_env::tr!("mặc định", "default"),
        &base,
        llmk_env::tr!("chuẩn", "baseline"),
    );
    let winners = pick_winners(trials, &base, tune.min_gain);
    let Some(&best) = winners.first() else {
        return Ok((base, None));
    };
    let single = (trials[best].set.clone(), trials[best].runs.clone());
    if winners.len() < 2 {
        return Ok((base, Some(single)));
    }
    let combo: Vec<(String, String)> = winners
        .iter()
        .flat_map(|&i| trials[i].set.iter().cloned())
        .collect();
    match time_combo(tune, bench, files, &want, &single.0, &combo) {
        Some((base, runs)) => Ok((base, Some((combo, runs)))),
        None => Ok((base, Some(single))),
    }
}

/// Bước 1, kiểm ID: cấu hình thử phải sinh đúng các token của cấu hình mặc định. Trả các token đó.
fn check_ids(
    bench: &Bench<'_>,
    trials: &mut [Trial],
    files: Files<'_>,
) -> Result<Vec<u32>, String> {
    let default = || {
        bench
            .run(files.check, files.check_new, &[], true)
            .map_err(|err| llmk_env::text!("lượt kiểm mặc định: {err}", "default check run: {err}"))
    };
    let want = default()?.ids;
    let again = default()?.ids;
    if again != want {
        return Err(llmk_env::text!(
            "cấu hình mặc định không lặp lại được ở lượt kiểm ({}), không có chuẩn để so",
            "the default settings did not repeat in the check run ({}), no baseline to compare against",
            first_diff(&again, &want)
        ));
    }
    for trial in trials.iter_mut() {
        trial.state = match bench.run(files.check, files.check_new, &trial.set, true) {
            Ok(run) if run.ids == want => Ok(()),
            Ok(run) => Err(first_diff(&run.ids, &want)),
            Err(err) => Err(err),
        };
        llmk_env::say!(
            "llmk tune: kiểm ID {}: {}",
            "llmk tune: ID check {}: {}",
            label(&trial.set),
            trial
                .state
                .as_ref()
                .map_or_else(String::clone, |_| llmk_env::tr!("đạt", "passed").into())
        );
    }
    Ok(want)
}

/// Bước 2, đo tốc độ theo vòng, mỗi vòng xoay thứ tự để tải nền chia đều cho các cấu hình.
fn time_trials(
    tune: &TuneJob,
    bench: &Bench<'_>,
    trials: &mut [Trial],
    ids: &Path,
) -> Result<Samples, String> {
    let max_new = bench.job.max_new;
    let mut base = Samples::default();
    for round in 0..tune.repeats as usize {
        let live: Vec<usize> = (0..trials.len())
            .filter(|&i| trials[i].state.is_ok())
            .collect();
        let slots = live.len() + 1;
        for slot in 0..slots {
            match (slot + round) % slots {
                0 => {
                    let run = bench.run(ids, max_new, &[], false).map_err(|err| {
                        llmk_env::text!("đo mặc định: {err}", "measuring default: {err}")
                    })?;
                    llmk_env::say!(
                        "llmk tune: vòng {} mặc định {:.2} token/s",
                        "llmk tune: round {} default {:.2} tokens/s",
                        round + 1,
                        run.generate
                    );
                    base.push(run);
                }
                pick => {
                    let trial = &mut trials[live[pick - 1]];
                    match bench.run(ids, max_new, &trial.set, false) {
                        Ok(run) => {
                            llmk_env::say!(
                                "llmk tune: vòng {} {} {:.2} token/s",
                                "llmk tune: round {} {} {:.2} tokens/s",
                                round + 1,
                                label(&trial.set),
                                run.generate
                            );
                            trial.runs.push(run);
                        }
                        Err(err) => trial.state = Err(err),
                    }
                }
            }
        }
    }
    Ok(base)
}

/// In một dòng cho mỗi cấu hình và trả các cấu hình thắng mặc định, nhanh nhất trước.
fn pick_winners(trials: &mut [Trial], base: &Samples, min_gain: f64) -> Vec<usize> {
    let mut winners: Vec<usize> = Vec::new();
    for (i, trial) in trials.iter_mut().enumerate() {
        if trial.state.is_ok()
            && let Some(why) = trial.runs.loses(base, min_gain)
        {
            trial.state = Err(why);
        }
        let name = label(&trial.set);
        let result = match &trial.state {
            Ok(()) => llmk_env::tr!("nhận", "accepted").to_string(),
            Err(why) => llmk_env::text!("loại: {why}", "rejected: {why}"),
        };
        trial.runs.row(&name, base, &result);
        note_ids(&name, &trial.runs, base);
        if trial.state.is_ok() {
            winners.push(i);
        }
    }
    winners
        .sort_by(|&a, &b| median(&trials[b].runs.rates).total_cmp(&median(&trials[a].runs.rates)));
    winners
}

/// Bước 3, gộp các cấu hình thắng: chỉ nhận khi bản gộp qua kiểm ID, thắng mặc định và thắng ổn định cả
/// cấu hình đơn tốt nhất trong các vòng đo xen kẽ mới. Bản gộp chỉ ngang cấu hình đơn thì giữ cấu
/// hình đơn: ít biến hơn, ít chỗ sai hơn. Trả các lượt mặc định của vòng này và các lượt của bản gộp.
fn time_combo(
    tune: &TuneJob,
    bench: &Bench<'_>,
    files: Files<'_>,
    want: &[u32],
    single: &[(String, String)],
    combo: &[(String, String)],
) -> Option<(Samples, Samples)> {
    match bench.run(files.check, files.check_new, combo, true) {
        Ok(run) if run.ids == want => {}
        Ok(run) => {
            let diff = first_diff(&run.ids, want);
            llmk_env::show!(
                "{:<34} loại: {diff}",
                "{:<34} rejected: {diff}",
                label(combo)
            );
            return None;
        }
        Err(err) => {
            llmk_env::show!("{:<34} loại: {err}", "{:<34} rejected: {err}", label(combo));
            return None;
        }
    }
    let mut runs: [Samples; 3] = Default::default();
    let sets = [&[][..], single, combo];
    for round in 0..tune.repeats as usize {
        for slot in 0..3 {
            let pick = (slot + round) % 3;
            let set = sets[pick];
            match bench.run(files.ids, bench.job.max_new, set, false) {
                Ok(run) => {
                    llmk_env::say!(
                        "llmk tune: vòng gộp {} {} {:.2} token/s",
                        "llmk tune: combined round {} {} {:.2} tokens/s",
                        round + 1,
                        label(set),
                        run.generate
                    );
                    runs[pick].push(run);
                }
                Err(err) => {
                    llmk_env::show!("{:<34} loại: {err}", "{:<34} rejected: {err}", label(set));
                    return None;
                }
            }
        }
    }
    let [base, best, both] = runs;
    let name = label(combo);
    let ok =
        both.loses(&base, tune.min_gain).is_none() && wins(&best.rates, &both.rates, tune.min_gain);
    let result = if ok {
        llmk_env::tr!("nhận", "accepted").to_string()
    } else {
        llmk_env::text!(
            "loại: không thắng ổn định {} ({:.2} token/s cùng vòng)",
            "rejected: does not consistently beat {} ({:.2} tokens/s in the same rounds)",
            label(single),
            median(&best.rates)
        )
    };
    both.row(&name, &base, &result);
    note_ids(&name, &both, &base);
    ok.then_some((base, both))
}
