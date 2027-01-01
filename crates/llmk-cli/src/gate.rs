use std::path::{Path, PathBuf};

use llmk_decoder::DecodeSession;

use crate::{args::Job, error::Stop, ids::read_ids, print, tune};

fn dump_key(dump: &str) -> Result<PathBuf, Stop> {
    // Tệp đích chưa tồn tại. Phân giải thư mục cha, kể cả symlink và "..".
    let path = Path::new(dump);
    let name = path.file_name().ok_or_else(|| {
        Stop::Data(llmk_env::text!(
            "đường dump không hợp lệ: {dump}",
            "invalid dump path: {dump}"
        ))
    })?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let key = parent
        .canonicalize()
        .map_err(|e| Stop::Data(format!("{dump}: {e}")))?
        .join(name);
    #[cfg(windows)]
    let key = PathBuf::from(key.to_string_lossy().to_lowercase());
    Ok(key)
}

fn entries(text: &str) -> Result<Vec<[&str; 3]>, Stop> {
    let mut rows = Vec::new();
    let mut outputs = std::collections::HashSet::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let fields: Vec<_> = line.split('\t').collect();
        let [prompt, force, dump] = fields.as_slice() else {
            return Err(Stop::Data(llmk_env::text!(
                "dòng {} cần 3 cột TSV",
                "line {} needs 3 TSV columns",
                i + 1
            )));
        };
        if fields.iter().any(|s| s.trim().is_empty()) || !outputs.insert(dump_key(dump)?) {
            return Err(Stop::Data(llmk_env::text!(
                "dòng {} có cột trống hoặc dump lặp",
                "line {} has an empty column or a duplicate dump",
                i + 1
            )));
        }
        rows.push([*prompt, *force, *dump]);
    }
    if rows.is_empty() {
        return Err(Stop::Data(
            llmk_env::tr!("--gate-list rỗng", "--gate-list is empty").into(),
        ));
    }
    Ok(rows)
}

pub(crate) fn run(job: Job, list: &Path, warm: bool) -> Result<(), Stop> {
    if job.ctx == 0 || job.max_new == 0 {
        return Err(Stop::Usage(
            llmk_env::tr!(
                "ctx và max-new phải lớn hơn 0",
                "ctx and max-new must be greater than 0"
            )
            .into(),
        ));
    }
    if llmk_env::LOGITS_DUMP.is_set() {
        return Err(Stop::Usage(
            llmk_env::tr!(
                "--gate-list đã có đường dump, bỏ LLMK_LOGITS_DUMP",
                "--gate-list already has dump paths, unset LLMK_LOGITS_DUMP"
            )
            .into(),
        ));
    }
    let text = crate::ids::read_text(list)?;
    let rows = entries(&text)?;
    if job.tuned {
        tune::apply(&job, false);
    }
    crate::warn_ram(job.ram);
    let index = llmk_core::open(&job.model).map_err(|e| Stop::Data(e.to_string()))?;
    let state = job.state.max(llmk_decoder::runtime_state_bytes(
        &index,
        u64::from(job.ctx),
        job.gpu,
    ));
    drop(index);
    let mut session = DecodeSession::open(&job.model, job.ram, state, job.gpu)
        .map_err(|e| Stop::Data(e.to_string()))?;
    session
        .finish_load()
        .map_err(|e| Stop::Data(e.to_string()))?;
    for [prompt, force, dump] in rows {
        eprintln!("gate prompt={prompt} dump={dump} warm={warm}");
        let ids = read_ids(Path::new(prompt))?;
        let forced = read_ids(Path::new(force))?;
        let (tokens, timing) = session
            .run_gate(&ids, job.ctx, job.max_new, &forced, Path::new(dump), warm)
            .map_err(|e| Stop::Data(format!("{prompt}: {e}")))?;
        print::print_token_ids(&tokens, true);
        print::eprint_timing(&timing);
    }
    Ok(())
}

#[test]
fn gate_rows_preserve_spaces_and_reject_invalid_outputs() {
    assert_eq!(
        entries("a b\tc\td\r\n\ne\tf\tg").unwrap(),
        [["a b", "c", "d"], ["e", "f", "g"]]
    );
    for bad in ["", "a b c", "a\t\tc", "a\tb\tc\td", "a\tb\tc\nx\ty\tc"] {
        assert!(entries(bad).is_err());
    }
    assert!(entries("a\tb\tc\nx\ty\t./c").is_err());
    #[cfg(windows)]
    assert!(entries("a\tb\tc.bin\nx\ty\t.\\C.BIN").is_err());
}
