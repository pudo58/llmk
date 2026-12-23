use super::*;
use std::io::Write;
use std::process::Stdio;

fn serve(f: &Fixture, script: &str) -> Output {
    let mut child = f
        .command("serve", &["--ctx", "64", "--ram", "2MiB"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(script.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

// Trên bốn byte này, token sinh ra luôn lặp ID cuối prompt.
fn echo() -> [TensorOut; 2] {
    let mut tensors = weights();
    for (col, &id) in b" A\t\n".iter().enumerate() {
        let pos = (usize::from(id) * 4 + col) * 4;
        for t in &mut tensors {
            t.data[pos..pos + 4].copy_from_slice(&1f32.to_le_bytes());
        }
    }
    tensors
}

#[test]
fn interleaved_text_and_ids_match_run() {
    let f = Fixture::new("serve");
    f.model("qwen4", &echo());
    let prompt = "  Hà<tag>\t\n\\\rA";
    let run = f.ok("run", &["--prompt", prompt]);
    assert_eq!(run.stdout, b"AAAAA");
    let out = serve(
        &f,
        " gen  2\t32 \r\n\ttext 5   Hà<tag>\\t\\n\\\\\\rA\r\ngen 3 10\n quit \ntext 1 A\n",
    );
    let expected = format!(
        "ready\nok 32 32\nok-text {}\nok 10 10 10\n",
        String::from_utf8(run.stdout).unwrap()
    );
    assert_eq!(out.stdout, expected.as_bytes());
}

#[test]
fn escaped_prefixes_match_tokenize() {
    let f = Fixture::new("serve-bytes");
    f.model("qwen4", &echo());
    let prompt = "  A\t\n  ";
    let ids = f.ok("tokenize", &["--prompt", prompt]).stdout;
    assert_eq!(ids, b"32 32 65 9 10 32 32\n");

    // Mỗi tiền tố cho biết ID ở một vị trí và số ID đứng trước nó.
    let mut script = String::new();
    let mut prefix = String::new();
    for piece in [" ", " ", "A", "\\t", "\\n", " ", " "] {
        prefix.push_str(piece);
        script.push_str(&format!("text 1 {prefix}\r\n"));
    }
    let out = serve(&f, &script);
    let stdout = String::from_utf8(out.stdout).unwrap();
    let actual = stdout
        .strip_prefix("ready\n")
        .unwrap()
        .lines()
        .map(|line| {
            let byte = match line.strip_prefix("ok-text ").unwrap() {
                "\\t" => b'\t',
                "\\n" => b'\n',
                s if s.len() == 1 => s.as_bytes()[0],
                s => panic!("{s:?}"),
            };
            byte.to_string()
        })
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(format!("{actual}\n").as_bytes(), ids);
    let log = String::from_utf8(out.stderr).unwrap();
    let counts: Vec<usize> = log
        .lines()
        .filter_map(|line| line.strip_prefix("prefill: "))
        .map(|line| line.split_whitespace().next().unwrap().parse().unwrap())
        .collect();
    assert_eq!(counts, [0, 1, 2, 3, 4, 5, 6]);
}

#[test]
fn stop_only_applies_to_earlier_text_requests() {
    let f = Fixture::new("serve-stop");
    f.model("qwen4", &echo());
    let out = serve(&f, "text 64 A\ntext 5 A\n  stop \r\ntext 2 A\n");
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<_> = stdout.lines().collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0], "ready");
    // Có thể đã xong khi luồng đọc nhận stop.
    for (line, n) in [(lines[1], 64), (lines[2], 5)] {
        let full = "A".repeat(n);
        assert!(
            line == format!("ok-text {full}")
                || line == "stopped-text"
                || line
                    .strip_prefix("stopped-text ")
                    .is_some_and(|part| !part.is_empty() && full.starts_with(part)),
            "{line:?}"
        );
    }
    assert_eq!(lines[3], "ok-text AA");
}

#[test]
fn text_errors_do_not_end_the_session() {
    let f = Fixture::new("serve-errors");
    f.model("qwen4", &echo());
    let out = serve(&f, "text 4\nchat 1 off\ntext 4 \\q\ntext 1 Z\ntext 1 A\n");
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<_> = stdout.lines().collect();
    assert_eq!(lines[0], "ready");
    for (line, why) in lines[1..4].iter().zip(["rỗng", "template", "escape"]) {
        assert!(line.starts_with("err ") && line.contains(why), "{line}");
    }
    assert_eq!(&lines[4..], ["ok-text", "ok-text A"]);

    fs::write(f.0.join("m.gguf"), write_gguf(&[], &echo()).unwrap()).unwrap();
    let out = serve(&f, "text 1 A\ngen 2 65\nchat 2 on x\ntext 2 A\ngen 1 9\n");
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<_> = stdout.lines().collect();
    assert!(lines[1].starts_with("err ") && lines[1].contains(MODEL));
    assert_eq!(
        lines,
        ["ready", lines[1], "ok 65 65", lines[1], lines[1], "ok 9"]
    );
}

#[test]
fn api_refuses_a_model_without_a_chat_template() {
    let f = Fixture::new("api");
    f.model("qwen4", &echo());
    let args = ["--port", "0", "--ctx", "64", "--ram", "2MiB"];
    assert!(f.data_error("api", &args).contains("template"));
    // Cổng bận thì báo trước khi mở model.
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port().to_string();
    let err = f.data_error("api", &["--port", &port, "--ctx", "64", "--ram", "2MiB"]);
    assert!(err.contains("--port"), "{err}");
}
