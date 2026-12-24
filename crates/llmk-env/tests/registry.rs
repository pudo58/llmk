//! Giữ registry, mã nguồn và bảng biến trong docs/GUIDE khớp nhau.
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Mọi từ dạng `LLMK_ABC` trong `text`. Bỏ qua tiền tố trần `LLMK_`.
fn names(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut rest = text;
    while let Some(at) = rest.find("LLMK_") {
        let tail = &rest[at..];
        let len = tail
            .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
            .unwrap_or(tail.len());
        let name = tail[..len].trim_end_matches('_');
        if name.len() > "LLMK".len() {
            out.insert(name.to_owned());
        }
        rest = &tail[len..];
    }
    out
}

fn sources() -> Vec<(PathBuf, String)> {
    let mut files = Vec::new();
    let crates = root().join("crates");
    rust_files(&crates, &mut files);
    assert!(
        files.len() > 50,
        "không thấy mã nguồn dưới {}",
        crates.display()
    );
    files
        .into_iter()
        // So theo đường dẫn tương đối: `root()` tự nó đã đi qua thư mục llmk-env.
        .filter(|p| !p.strip_prefix(&crates).unwrap().starts_with("llmk-env"))
        .map(|p| {
            let text = std::fs::read_to_string(&p).unwrap();
            (p, text)
        })
        .collect()
}

#[test]
fn every_name_in_source_is_registered() {
    for (path, text) in sources() {
        for name in names(&text) {
            assert!(
                llmk_env::find(&name).is_some(),
                "{name} trong {} chưa khai báo ở llmk-env",
                path.display()
            );
        }
    }
}

#[test]
fn only_llmk_env_reads_the_environment() {
    // Kể cả test và ví dụ: chúng dùng `llmk_env::GGUF`, `llmk_env::scrub`...
    for (path, text) in sources() {
        assert!(
            !text.contains("env::var"),
            "{} tự đọc biến môi trường, hãy dùng llmk_env",
            path.display()
        );
    }
}

#[test]
fn guides_list_every_variable_and_nothing_else() {
    for file in ["GUIDE.md", "GUIDE.vi.md", "GUIDE.zh-CN.md"] {
        let guide = std::fs::read_to_string(root().join("docs").join(file)).unwrap();
        for var in llmk_env::VARS {
            let rows = guide
                .lines()
                .filter(|line| line.starts_with("| `LLMK_"))
                .filter(|line| line.contains(&format!("`{}`", var.name)))
                .count();
            assert_eq!(rows, 1, "{}: {rows} dòng trong bảng của {file}", var.name);
        }
        for name in names(&guide) {
            assert!(
                llmk_env::find(&name).is_some(),
                "{file} nhắc {name} nhưng llmk-env không có"
            );
        }
    }
}
