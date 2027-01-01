//! D7: `llmk serve` trên GGUF toy (CPU): nhiều yêu cầu lần lượt trên một model đã mở.

use std::io::Write;
use std::process::{Command, Stdio};

use llmk_decoder::{ToyGgufSpec, write_toy_decode_gguf};

fn llmk() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_llmk"));
    llmk_env::scrub(&mut cmd);
    cmd
}

#[test]
fn serve_answers_each_request_from_an_empty_sequence() {
    let dir = std::env::temp_dir().join(format!("llmk-cli-serve-{}", std::process::id()));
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

    // Chuẩn: mỗi prompt chạy trong một tiến trình `llmk run` riêng.
    let fresh = |prompt: &str, max_new: &str| {
        std::fs::write(&ids, prompt).unwrap();
        let out = llmk()
            .args(["run", "--model", model.to_str().unwrap()])
            .args(["--ids-file", ids.to_str().unwrap()])
            .args(["--ctx", "64", "--max-new", max_new, "--ram", "2MiB"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let all: Vec<String> = String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        let prompt_len = prompt.split_whitespace().count();
        format!("ok {}", all[prompt_len..].join(" "))
    };
    let a = fresh("1 2 3", "6");
    let b = fresh("2", "3");
    assert_eq!(a.split(' ').count(), 7);

    let mut child = llmk()
        .args(["serve", "--model", model.to_str().unwrap()])
        .args(["--ctx", "64", "--ram", "2MiB"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let long: Vec<String> = (0..70).map(|i| (i % 4).to_string()).collect();
    let script = [
        "gen 6 1 2 3".to_string(),
        "gen 3 2".to_string(),
        "gen 6 1 2 3".to_string(),
        "chào".to_string(),
        "gen 0 1".to_string(),
        "gen 4".to_string(),
        "gen 4 1 x".to_string(),
        format!("gen 4 {}", long.join(" ")),
        "gen 6 1 2 3".to_string(),
        "quit".to_string(),
        "gen 3 2".to_string(),
    ];
    child
        .stdin
        .take()
        .unwrap()
        .write_all(script.join("\n").as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let lines: Vec<String> = String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(lines[0], "ready");
    // A, B, A: kết quả không phụ thuộc yêu cầu trước và trùng tiến trình riêng.
    assert_eq!(lines[1], a);
    assert_eq!(lines[2], b);
    assert_eq!(lines[3], a);
    for (line, why) in lines[4..9].iter().zip([
        "lệnh không rõ",
        "MAX_NEW",
        "ít nhất một ID",
        "ID không hợp lệ",
        "prompt dài hơn ctx",
    ]) {
        assert!(line.starts_with("err ") && line.contains(why), "{line}");
    }
    // Sau các yêu cầu lỗi server vẫn trả đúng. `quit` bỏ phần sau.
    assert_eq!(lines[9], a);
    assert_eq!(lines.len(), 10, "{lines:?}");

    // `stop` dừng những gì gửi trước nó và không chạm yêu cầu gửi sau. Yêu cầu đầu có thể đã
    // xong trước khi `stop` được đọc, nên nó là `ok` đầy đủ hoặc `stopped` với một tiền tố.
    let mut child = llmk()
        .args(["serve", "--model", model.to_str().unwrap()])
        .args(["--ctx", "64", "--ram", "2MiB"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"gen 6 1 2 3\nstop\ngen 3 2\nstop\nstop\ngen 6 1 2 3\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 4, "{lines:?}");
    for (line, full) in [(lines[1], &a), (lines[2], &b)] {
        let cut = line.strip_prefix("stopped").map(str::trim);
        assert!(
            line == full || cut.is_some_and(|ids| full[3..].starts_with(ids)),
            "{line} so với {full}"
        );
    }
    assert_eq!(lines[3], a, "yêu cầu gửi sau `stop` không bị dừng");
    let _ = std::fs::remove_dir_all(&dir);
}

/// GGUF toy chạy CPU không giữ hội thoại giữa hai yêu cầu, nên `next` phải trả đúng kết quả của `gen`.
#[test]
fn next_answers_like_gen_when_nothing_is_kept() {
    let dir = std::env::temp_dir().join(format!("llmk-cli-serve-next-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("toy.gguf");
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
    let serve = |script: &str| {
        let mut child = llmk()
            .args(["serve", "--model", model.to_str().unwrap()])
            .args(["--ctx", "64", "--ram", "2MiB"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(script.as_bytes()).unwrap();
        drop(stdin);
        let out = child.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{err}");
        let lines: Vec<String> = String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        (lines, err)
    };
    let (first, _) = serve("gen 6 1 2 3\n");
    let written = first[1].strip_prefix("ok ").unwrap();
    assert_eq!(written.split(' ').count(), 6);
    let longer = format!("3 1 2 3 {written} 1 2");
    let (fresh, _) = serve(&format!("gen {longer}\n"));

    let script =
        format!("next 6 1 2 3\nnext {longer}\nnext 0 1\nnext 4 1 x\ngen 6 1 2 3\nnext {longer}\n");
    let (lines, err) = serve(&script);
    assert_eq!(lines.len(), 7, "{lines:?}");
    assert_eq!(lines[1], first[1]);
    assert_eq!(lines[2], fresh[1]);
    assert_eq!(lines[2].split(' ').count(), 4, "{}", lines[2]);
    assert!(lines[3].contains("MAX_NEW"), "{}", lines[3]);
    assert!(lines[4].contains("ID không hợp lệ"), "{}", lines[4]);
    // `gen` sau `next` vẫn bắt đầu từ chuỗi rỗng, và `next` sau `gen` cũng vậy.
    assert_eq!(lines[5], first[1]);
    assert_eq!(lines[6], fresh[1]);
    // Mỗi yêu cầu chạy được in đủ ba dòng thời gian, thứ mà `tune --costs` đọc.
    assert_eq!(err.matches("prefill: ").count(), 4, "{err}");
    assert_eq!(err.matches("finish: ").count(), 4, "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}
