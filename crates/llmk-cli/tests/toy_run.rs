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
