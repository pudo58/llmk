//! E2E binary `llmk run` trên GGUF toy.

use std::process::Command;

use llmk_decoder::{ToyGgufSpec, write_toy_decode_gguf};

#[test]
fn llmk_run_succeeds_on_toy_model() {
    let dir = std::env::temp_dir().join(format!("llmk-cli-e2e-{}", std::process::id()));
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
    std::fs::write(&ids, "1").unwrap();
    let exe = env!("CARGO_BIN_EXE_llmk");
    let output = Command::new(exe)
        .args([
            "run",
            "--model",
            model.to_str().unwrap(),
            "--ids-file",
            ids.to_str().unwrap(),
            "--ctx",
            "64",
            "--max-new",
            "2",
            "--ram",
            "2MiB",
        ])
        .output()
        .expect("chạy llmk");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        output.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 3, "stdout={stdout}");
}

/// Chỉ cần model và prompt: llmk tự chọn RAM, ngữ cảnh, số token và nơi chạy.
#[test]
fn llmk_run_picks_its_own_configuration() {
    let dir = std::env::temp_dir().join(format!("llmk-cli-auto-{}", std::process::id()));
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
    let llmk = |extra: &[&str]| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_llmk"));
        cmd.arg("run").arg("--model").arg(&model);
        cmd.arg("--ids-file").arg(&ids).args(extra);
        llmk_env::scrub(&mut cmd);
        let out = cmd.output().expect("chạy llmk");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{extra:?}: {stderr}");
        (String::from_utf8(out.stdout).unwrap(), stderr)
    };
    let (auto, report) = llmk(&[]);
    let (cpu, _) = llmk(&["--cpu", "--ram", "auto"]);
    let (hand, quiet) = llmk(&["--ctx", "256", "--max-new", "128", "--ram", "2MiB"]);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(auto.lines().count(), 3 + 128);
    assert_eq!(auto, hand);
    assert_eq!(auto, cpu);
    assert!(report.contains("nạp hết model") && report.contains("ngữ cảnh 256"));
    assert!(report.contains("token/s"));
    assert!(!quiet.contains("tự chọn"), "{quiet}");
}
