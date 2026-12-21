//! CLI trên GGUF chỉ chứa tokenizer và trên model nhỏ chạy CPU.

use llmk_consts::tok::{EOS, GPT2_BYTE, MERGES, MODEL, PRE, TOKEN_TYPE, TOKENS};
use llmk_core::{GgmlType, OutValue, TensorOut, write_gguf};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

#[path = "text/serve.rs"]
mod serve;

struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("llmk-text-{}-{name}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn model(&self, pre: &str, tensors: &[TensorOut]) {
        let mut tokens = vec![String::new(); 256];
        for (code, byte) in GPT2_BYTE.iter().enumerate() {
            if let Some(b) = byte {
                tokens[*b as usize] = char::from_u32(code as u32).unwrap().to_string();
            }
        }
        tokens.extend(["<eos>".into(), "<tag>".into()]);
        let mut kinds = vec![1; 256];
        kinds.extend([3, 4]);
        let meta = [
            (MODEL.into(), OutValue::Str("gpt2".into())),
            (PRE.into(), OutValue::Str(pre.into())),
            (TOKENS.into(), OutValue::StrArray(tokens)),
            (TOKEN_TYPE.into(), OutValue::I32Array(kinds)),
            (MERGES.into(), OutValue::StrArray(vec![])),
            (EOS.into(), OutValue::U32(256)),
        ];
        fs::write(self.0.join("m.gguf"), write_gguf(&meta, tensors).unwrap()).unwrap();
    }

    fn command(&self, cmd: &str, args: &[&str]) -> Command {
        let mut child = Command::new(env!("CARGO_BIN_EXE_llmk"));
        llmk_env::scrub(&mut child);
        child
            .current_dir(&self.0)
            .args([cmd, "--model", "m.gguf"])
            .args(args);
        if matches!(cmd, "run" | "bench" | "tune") {
            child.args(["--ctx", "64", "--max-new", "5", "--ram", "2MiB"]);
        }
        child
    }

    fn invoke(&self, cmd: &str, args: &[&str]) -> Output {
        self.command(cmd, args).output().unwrap()
    }

    fn ok(&self, cmd: &str, args: &[&str]) -> Output {
        let out = self.invoke(cmd, args);
        assert!(
            out.status.success(),
            "{cmd} {args:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out
    }

    fn data_error(&self, cmd: &str, args: &[&str]) -> String {
        let out = self.invoke(cmd, args);
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(!err.contains("xem các lệnh"), "{err}");
        err
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn utf8_round_trip_without_decoder() {
    let f = Fixture::new("bytes");
    f.model("qwen4", &[]);
    let text = "\u{feff}  Việt Nam!\r\n👩🏽‍💻\t\\n <tag> \n";
    fs::write(f.0.join("p"), text).unwrap();
    let line = f.ok("tokenize", &["--prompt-file", "p"]).stdout;
    let expected = text
        .bytes()
        .map(|b| b.to_string())
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(line, format!("{expected}\n").as_bytes());
    assert_eq!(line, f.ok("tokenize", &["--prompt", text]).stdout);
    fs::write(f.0.join("ids"), line).unwrap();
    assert_eq!(
        f.ok("detokenize", &["--ids-file", "ids", "--strict"])
            .stdout,
        text.as_bytes()
    );
    assert_eq!(f.ok("tokenize", &["--prompt", ""]).stdout, b"\n");
    fs::write(f.0.join("p"), [0xff]).unwrap();
    f.data_error("tokenize", &["--prompt-file", "p"]);
    for cmd in ["run", "bench", "tune"] {
        assert!(f.data_error(cmd, &["--prompt", ""]).contains("rỗng"));
    }
}

#[test]
fn special_tokens_and_invalid_utf8() {
    let f = Fixture::new("special");
    f.model("qwen35", &[]);
    assert_eq!(
        f.ok("tokenize", &["--prompt", "<tag><eos>", "--special", "user"])
            .stdout,
        b"257 60 101 111 115 62\n"
    );
    assert_eq!(
        f.ok(
            "tokenize",
            &["--prompt", "<tag><eos>", "--special", "all", "--json"]
        )
        .stdout,
        b"{\"token_ids\":[257,256]}\n"
    );
    fs::write(f.0.join("ids"), "257 256 65").unwrap();
    assert_eq!(f.ok("detokenize", &["--ids-file", "ids"]).stdout, b"A");
    assert_eq!(
        f.ok("detokenize", &["--ids-file", "ids", "--show-special"])
            .stdout,
        b"<tag><eos>A"
    );
    fs::write(f.0.join("ids"), "65 240").unwrap();
    assert_eq!(
        f.ok("detokenize", &["--ids-file", "ids"]).stdout,
        "A�".as_bytes()
    );
    assert!(
        f.data_error("detokenize", &["--ids-file", "ids", "--strict"])
            .contains("UTF-8")
    );
    f.model("other", &[]);
    assert!(f.data_error("tokenize", &["--prompt", "A"]).contains(PRE));
}

// Cùng hai tensor của model toy, đủ hàng cho 256 byte và hai token đặc biệt.
fn weights() -> [TensorOut; 2] {
    let tensor = |name: &str, dims| TensorOut {
        name: name.into(),
        dims,
        ty: GgmlType::F32,
        data: vec![0; 4 * 258 * 4],
    };
    [
        tensor("token_embd.weight", vec![4, 258]),
        tensor("output.weight", vec![258, 4]),
    ]
}

#[test]
fn run_and_bench_match_id_input() {
    let f = Fixture::new("compare");
    let tensors = weights();
    f.model("qwen4", &tensors);
    fs::write(f.0.join("p"), "Hà\r\n").unwrap();
    let input = ["--prompt-file", "p"];
    let ids = ["--ids-file", "ids"];
    fs::write(f.0.join("ids"), f.ok("tokenize", &input).stdout).unwrap();
    let run = f.ok("run", &["--prompt-file", "p", "--output", "ids"]);
    let bench = f.ok("bench", &input);
    assert!(bench.stderr.starts_with(b"prompt: 5 token\nprefill: "));
    assert_eq!(run.stdout, f.ok("run", &ids).stdout);
    assert_eq!(bench.stdout, f.ok("bench", &ids).stdout);

    // Xoá toàn bộ metadata. Đường ID vẫn chạy được.
    fs::write(f.0.join("m.gguf"), write_gguf(&[], &tensors).unwrap()).unwrap();
    assert!(f.data_error("run", &input).contains(MODEL));
    let plain = f.ok("run", &["--ids-file", "ids", "--json"]);
    assert_eq!(plain.stdout, run.stdout);
    assert!(plain.stderr.is_empty());
    let plain = f.ok("bench", &ids);
    assert_eq!(plain.stdout, bench.stdout);
    assert!(plain.stderr.starts_with(b"prefill: "));
}

#[test]
fn tune_matches_tokenized_prompt_file() {
    let f = Fixture::new("tune");
    f.model("qwen4", &weights());
    fs::write(f.0.join("p"), "Hà\r\n<tag>").unwrap();
    let input = ["--prompt-file", "p", "--special", "user"];
    let ids = f.ok("tokenize", &input).stdout;
    assert_eq!(ids, b"72 195 160 13 10 257\n");
    fs::write(f.0.join("ids"), ids).unwrap();

    // Ép chọn cấu hình qua kiểm ID. Chỉ hai tốc độ phụ thuộc thời điểm đo.
    let tune = |source: &[&str]| {
        let mut args = source.to_vec();
        args.extend([
            "--repeats",
            "2",
            "--min-gain",
            "-100",
            "--try",
            "LLMK_THREADS=1",
        ]);
        let out = f.ok("tune", &args);
        assert!(String::from_utf8_lossy(&out.stdout).contains("chọn: LLMK_THREADS=1"));
        let path = f.0.join("m.gguf.llmk-tune");
        let file = fs::read_to_string(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert!(file.contains("set=LLMK_THREADS=1\n"));
        assert!(file.contains("runs=2\nprompt_ids=6\nend\n"));
        let config = file
            .lines()
            .filter(|line| !line.starts_with("base_tok_s=") && !line.starts_with("tuned_tok_s="))
            .collect::<Vec<_>>()
            .join("\n");
        (config, String::from_utf8(out.stderr).unwrap())
    };
    let (expected, log) = tune(&["--ids-file", "ids"]);
    assert!(!log.contains("llmk tune: prompt"));
    let (actual, log) = tune(&input);
    assert_eq!(actual, expected);
    assert!(log.starts_with("llmk tune: prompt 6 token\n"));
    assert_eq!(log.matches("llmk tune: prompt").count(), 1);
}

#[test]
fn only_generated_text_stops_at_eos() {
    let f = Fixture::new("eos");
    f.model("qwen4", &weights());
    fs::write(f.0.join("force"), "34 257 240 256 65").unwrap();
    let mut args = vec![
        "--prompt",
        "<eos>",
        "--special",
        "all",
        "--force-ids",
        "force",
    ];
    assert_eq!(f.ok("run", &args).stdout, "\"�".as_bytes());
    args.push("--show-special");
    assert_eq!(f.ok("run", &args).stdout, "\"<tag>�".as_bytes());
    args.push("--json");
    assert_eq!(
        f.ok("run", &args).stdout,
        "{\"token_ids\":[256,34,257,240,256,65],\"text\":\"\\\"<tag>�\"}\n".as_bytes()
    );
}
