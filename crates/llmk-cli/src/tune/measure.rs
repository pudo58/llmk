//! `llmk tune`: thử từng cấu hình, đo, so với nền và chọn.

use super::*;
use crate::args::{Prompt, PromptSource};
use crate::ids::format_ids;

pub(super) struct Trial {
    pub(super) set: Vec<(String, String)>,
    /// `Err` nêu lý do loại.
    pub(super) state: Result<(), String>,
    pub(super) rates: Vec<f64>,
}

pub(super) fn first_diff(a: &[u32], b: &[u32]) -> String {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(at) => format!("ID thứ {} khác mặc định", at + 1),
        None => format!("số ID khác mặc định ({} so với {})", a.len(), b.len()),
    }
}

/// Giữ đường dẫn ID gốc cho bench. Với văn bản, thả tokenizer ngay sau khi mã hoá.
fn load_prompt(model: &Path, input: Prompt) -> Result<(Vec<u32>, Option<PathBuf>), Stop> {
    if let PromptSource::Ids(path) = input.source {
        let ids = read_ids(&path)?;
        if ids.is_empty() {
            return Err(Stop::Data("file ID rỗng".into()));
        }
        return Ok((ids, Some(path)));
    }
    let (ids, _) = crate::text::load(model, input.source, input.special, input.chat.as_ref())?;
    if ids.is_empty() {
        return Err(Stop::Data("prompt rỗng sau khi mã hoá".into()));
    }
    eprintln!("llmk tune: prompt {} token", ids.len());
    Ok((ids, None))
}

fn write_ids(path: PathBuf, ids: &[u32]) -> Result<PathBuf, String> {
    std::fs::write(&path, format_ids(ids, " ")).map_err(|err| err.to_string())?;
    Ok(path)
}

pub(crate) fn tune(tune: TuneJob, input: Prompt) -> Result<(), Stop> {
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
    let (prompt, original) = load_prompt(&job.model, input)?;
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
    // Dọn thư mục cả khi ghi ID hoặc chạy bench thất bại.
    let outcome = (|| {
        let ids_file = match original {
            Some(path) => path,
            None => write_ids(dir.join("prompt.ids"), &prompt)?,
        };
        let (check_ids, check_new) = check_plan(&prompt, job.ctx);
        let check_file = write_ids(dir.join("check.ids"), &check_ids)?;
        measure(
            &tune,
            &bench,
            &mut trials,
            &ids_file,
            &check_file,
            check_new,
        )
    })();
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

pub(super) type Chosen = Option<(Vec<(String, String)>, Vec<f64>)>;

/// Các bước đo của `tune`. Trả tốc độ mặc định và cấu hình được chọn (nếu có).
pub(super) fn measure(
    tune: &TuneJob,
    bench: &Bench<'_>,
    trials: &mut [Trial],
    ids_file: &Path,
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
                        .run(ids_file, job.max_new, &[], false)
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
                    match bench.run(ids_file, job.max_new, &trial.set, false) {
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
            match bench.run(ids_file, job.max_new, set, false) {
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
