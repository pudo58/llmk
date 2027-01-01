//! D6: `llmk tune` và `--tuned` trên GGUF toy (CPU). Tốc độ của model toy là nhiễu, nên các
//! test này ép ngưỡng (`--min-gain`) để kết quả chọn không phụ thuộc số đo.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use llmk_decoder::{ToyGgufSpec, write_toy_decode_gguf};

struct Toy {
    dir: PathBuf,
    model: PathBuf,
    ids: PathBuf,
}

impl Toy {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("llmk-cli-tune-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("toy.gguf");
        let ids = dir.join("prompt.ids");
        write_toy_decode_gguf(
            &model,
            ToyGgufSpec {
                hidden: 4,
                vocab: 4,
                with_block_group: true,
                block_count: 4,
                with_blk_moe: false,
                moe_layers: 0,
            },
        )
        .unwrap();
        std::fs::write(&ids, "1 2 3").unwrap();
        Self { dir, model, ids }
    }

    fn tune_file(&self) -> PathBuf {
        self.dir.join("toy.gguf.llmk-tune")
    }

    fn llmk(&self, cmd: &str, extra: &[&str], env: &[(&str, &str)]) -> Output {
        let mut run = Command::new(env!("CARGO_BIN_EXE_llmk"));
        run.args([
            cmd,
            "--model",
            self.model.to_str().unwrap(),
            "--ids-file",
            self.ids.to_str().unwrap(),
            "--ctx",
            "64",
            "--max-new",
            "4",
            "--ram",
            "2MiB",
        ])
        .args(extra);
        // Môi trường của người chạy test không được lẫn vào.
        llmk_env::scrub(&mut run);
        for (name, value) in env {
            run.env(name, value);
        }
        run.output().unwrap()
    }
}

impl Drop for Toy {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap()
}

/// Ngưỡng -100%: cấu hình thử qua kiểm ID là được chọn.
const ACCEPT: &[&str] = &[
    "--repeats",
    "2",
    "--min-gain",
    "-100",
    "--try",
    "LLMK_THREADS=1",
];

#[test]
fn tune_saves_a_config_that_tuned_runs_apply() {
    let toy = Toy::new("apply");
    let plain = toy.llmk("run", &[], &[]);
    assert!(plain.status.success(), "{}", text(&plain.stderr));

    let out = toy.llmk("tune", ACCEPT, &[]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    let report = text(&out.stdout);
    assert!(report.contains("chọn: LLMK_THREADS=1"), "{report}");
    let saved = read(&toy.tune_file());
    assert!(saved.starts_with("llmk-tune 1\n"), "{saved}");
    assert!(saved.contains("backend=cpu\n"), "{saved}");
    assert!(saved.contains("set=LLMK_THREADS=1\n"), "{saved}");
    assert!(saved.contains("runs=2\nprompt_ids=3\nend\n"), "{saved}");

    // `--tuned` áp cấu hình và không đổi token sinh ra.
    let tuned = toy.llmk("run", &["--tuned"], &[]);
    assert!(tuned.status.success(), "{}", text(&tuned.stderr));
    assert!(text(&tuned.stderr).contains("áp dụng LLMK_THREADS=1"));
    assert_eq!(tuned.stdout, plain.stdout);

    // Không có `--tuned` thì file không được đọc.
    assert!(!text(&plain.stderr).contains("tune"));
    let again = toy.llmk("run", &[], &[]);
    assert!(!text(&again.stderr).contains("tune"));

    // Biến người dùng đặt thắng giá trị tune.
    let user = toy.llmk("run", &["--tuned"], &[("LLMK_THREADS", "2")]);
    assert!(user.status.success());
    let note = text(&user.stderr);
    assert!(
        note.contains("giữ LLMK_THREADS người dùng đã đặt"),
        "{note}"
    );
    assert!(!note.contains("áp dụng"), "{note}");
    assert_eq!(user.stdout, plain.stdout);

    // Tune lại với ngưỡng không thể đạt: mục cũ bị thay bằng cấu hình mặc định.
    let out = toy.llmk(
        "tune",
        &[
            "--repeats",
            "1",
            "--min-gain",
            "1000000",
            "--try",
            "LLMK_THREADS=1",
        ],
        &[],
    );
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stdout).contains("chọn: mặc định"));
    let saved = read(&toy.tune_file());
    assert!(!saved.contains("set="), "{saved}");
    assert_eq!(saved.matches("\nentry\n").count(), 1, "{saved}");
    let tuned = toy.llmk("run", &["--tuned"], &[]);
    assert!(text(&tuned.stderr).contains("mặc định là cấu hình nhanh nhất"));
    assert_eq!(tuned.stdout, plain.stdout);
}

#[test]
fn tuned_run_falls_back_when_the_file_is_missing_damaged_or_stale() {
    let toy = Toy::new("fallback");
    let plain = toy.llmk("run", &[], &[]);
    assert!(plain.status.success());
    let expect_default = |why: &str| {
        let out = toy.llmk("run", &["--tuned"], &[]);
        assert!(out.status.success(), "{}", text(&out.stderr));
        let note = text(&out.stderr);
        assert!(note.contains(why), "cần `{why}` trong: {note}");
        assert!(note.contains("chạy mặc định"), "{note}");
        assert!(!note.contains("áp dụng"), "{note}");
        assert_eq!(out.stdout, plain.stdout);
    };

    expect_default("chưa có");

    std::fs::write(toy.tune_file(), "không phải file tune\n").unwrap();
    expect_default("hỏng (dòng 1");

    // File ở đường dẫn khác qua `--tune-file`, cũng thiếu.
    let elsewhere = toy.dir.join("khác.tune");
    let out = toy.llmk(
        "run",
        &["--tuned", "--tune-file", elsewhere.to_str().unwrap()],
        &[],
    );
    assert!(out.status.success());
    assert!(text(&out.stderr).contains("khác.tune"));

    // Tune đè lên file hỏng: file mới hợp lệ, bản hỏng được giữ lại.
    let out = toy.llmk("tune", ACCEPT, &[]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("hỏng"));
    let saved = read(&toy.tune_file());
    assert!(saved.contains("set=LLMK_THREADS=1\n"), "{saved}");
    let mut bad = toy.tune_file().into_os_string();
    bad.push(".bad");
    assert_eq!(read(Path::new(&bad)), "không phải file tune\n");

    // Model đổi nội dung (cùng tên): cấu hình cũ không được dùng.
    let stale = saved.replace("model_id=", "model_id=9");
    std::fs::write(toy.tune_file(), &stale).unwrap();
    expect_default("model hiện là");

    // Trần RAM khác: không khớp.
    let other_ram = saved.replace("ram=2097152", "ram=3145728");
    assert_ne!(other_ram, saved);
    std::fs::write(toy.tune_file(), &other_ram).unwrap();
    expect_default("trần RAM");

    // Tune lại sau khi model đổi: mục cũ bị bỏ, chỉ còn một mục.
    std::fs::write(toy.tune_file(), &stale).unwrap();
    let out = toy.llmk("tune", ACCEPT, &[]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stdout).contains("bỏ 1 cấu hình cũ"));
    let saved = read(&toy.tune_file());
    assert_eq!(saved.matches("\nentry\n").count(), 1, "{saved}");
    assert!(!saved.contains("model_id=9"), "{saved}");
}

#[test]
fn tune_rejects_unknown_settings_and_respects_user_variables() {
    let toy = Toy::new("reject");
    let ghost = ["LLMK", "NO", "SUCH"].join("_");
    let out = toy.llmk("tune", &["--try", &format!("{ghost}=1")], &[]);
    assert!(!out.status.success());
    assert!(text(&out.stderr).contains("biến không tồn tại"));
    assert!(!toy.tune_file().exists());

    let out = toy.llmk("tune", &["--try", "LLMK_THREADS=nhiều"], &[]);
    assert!(!out.status.success());
    assert!(!toy.tune_file().exists());

    // Biến đã đặt trong môi trường không được thử, nên không vào file.
    let out = toy.llmk("tune", ACCEPT, &[("LLMK_THREADS", "2")]);
    assert!(out.status.success(), "{}", text(&out.stderr));
    assert!(text(&out.stderr).contains("LLMK_THREADS đã đặt trong môi trường"));
    assert!(!read(&toy.tune_file()).contains("set="));
}

/// Không đặt gì: `run` tự áp cấu hình tune của đúng máy này, và im lặng khi chưa có.
#[test]
fn an_automatic_run_applies_the_saved_config() {
    let toy = Toy::new("auto");
    let llmk = |cmd: &str, extra: &[&str]| {
        let mut run = Command::new(env!("CARGO_BIN_EXE_llmk"));
        run.arg(cmd).arg("--model").arg(&toy.model);
        run.arg("--ids-file").arg(&toy.ids).args(extra);
        llmk_env::scrub(&mut run);
        let out = run.output().unwrap();
        assert!(out.status.success(), "{cmd}: {}", text(&out.stderr));
        (text(&out.stdout), text(&out.stderr))
    };
    let (plain, before) = llmk("run", &[]);
    assert!(!before.contains("tune:"), "{before}");
    llmk("tune", ACCEPT);
    let (tuned, after) = llmk("run", &[]);
    assert!(after.contains("áp dụng LLMK_THREADS=1"), "{after}");
    assert_eq!(plain, tuned);
}

/// `--costs` chỉ đo trên card và cần prompt đủ dài; cả hai lỗi đều không ghi file nào.
#[test]
fn costs_needs_a_long_prompt_and_the_card() {
    let toy = Toy::new("costs");
    let short = toy.llmk("tune", &["--costs"], &[]);
    assert!(!short.status.success());
    assert!(
        text(&short.stderr).contains("--costs cần prompt từ 64 token"),
        "{}",
        text(&short.stderr)
    );

    let long: Vec<String> = (0..96).map(|i| (i % 4).to_string()).collect();
    std::fs::write(&toy.ids, long.join(" ")).unwrap();
    let cpu = toy.llmk("tune", &["--costs"], &[]);
    assert!(!cpu.status.success());
    assert!(
        text(&cpu.stderr).contains("--costs chỉ đo khi chạy bằng card"),
        "{}",
        text(&cpu.stderr)
    );
    assert!(text(&cpu.stdout).is_empty());
    assert!(!toy.tune_file().exists());
}
