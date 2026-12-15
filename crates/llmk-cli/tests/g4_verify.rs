//! D5: bật cùng lúc `LLMK_GPU_G4=2` và `LLMK_VERIFY` phải sinh đúng chuỗi của đường mặc định.
//! Trước khi sửa, bước G4 ngay sau một lượt kiểm nạp embedding và PLE đã chuẩn bị cho token cũ.
//! Cần model thật và CUDA nên mặc định bỏ qua; cách chạy ở docs/D5.md.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Chính sách expert cố định: nơi tính từng expert không phụ thuộc lịch chép của tiến trình.
const FIXED: [(&str, &str); 4] = [
    ("LLMK_GPU_EXPERT_CAP", "512"),
    ("LLMK_GPU_INSERT", "0"),
    ("LLMK_PREFILL_GPU", "0"),
    ("LLMK_PREFILL_WARM", "0"),
];

/// Đoạn 400 ID của fixture lặp hai lần: model chép lại context nên cả bộ dự đoán của G4 lẫn
/// của lượt kiểm đều có việc.
fn prompt(dir: &Path) -> PathBuf {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ref/fixtures/d0/ids_400.txt");
    let ids = std::fs::read_to_string(fixture).unwrap();
    let path = dir.join("prompt.ids");
    std::fs::write(&path, format!("{} {}", ids.trim(), ids.trim())).unwrap();
    path
}

/// Chạy `llmk bench` với đúng các biến `LLMK_*` được nêu, trả `(stdout, stderr)`.
fn bench(model: &Path, ids: &Path, extra: &[(&str, &str)]) -> (String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_llmk"));
    llmk_env::scrub(&mut cmd);
    cmd.args(["bench", "--model"])
        .arg(model)
        .arg("--ids-file")
        .arg(ids)
        .args([
            "--ctx",
            "1088",
            "--max-new",
            "128",
            "--ram",
            "24GiB",
            "--gpu",
        ])
        .envs(FIXED)
        .envs(extra.iter().copied());
    let out = cmd.output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "llmk bench lỗi: {stderr}");
    (String::from_utf8(out.stdout).unwrap(), stderr)
}

/// Số đứng sau `key` trong dòng báo cáo của stderr, ví dụ `passes=`.
fn count(stderr: &str, key: &str) -> usize {
    let at = stderr
        .find(key)
        .unwrap_or_else(|| panic!("thiếu {key}: {stderr}"));
    stderr[at + key.len()..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap()
}

#[test]
#[ignore = "LLMK_GGUF, CUDA (see docs/D5.md)"]
fn g4_then_verify_then_g4_matches_single_steps() {
    let model = PathBuf::from(llmk_env::GGUF.os().unwrap());
    let dir = std::env::temp_dir().join(format!("llmk-cli-g4-verify-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let ids = prompt(&dir);

    let (plain, _) = bench(&model, &ids, &[]);
    let (both, report) = bench(&model, &ids, &[("LLMK_GPU_G4", "2"), ("LLMK_VERIFY", "14")]);
    // Cả hai đường phải thật sự chạy, nếu không phép so dưới đây không kiểm được gì.
    assert!(
        count(&report, "passes=") > 0,
        "không có lượt kiểm: {report}"
    );
    assert!(
        count(&report, "attempts=") > 0,
        "G4 không dự đoán: {report}"
    );
    assert_eq!(plain, both, "G4 + VERIFY sinh chuỗi khác đường mặc định");
    let _ = std::fs::remove_dir_all(&dir);
}
