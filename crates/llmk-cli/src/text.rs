use std::fmt::Write;
use std::io::{self, IsTerminal};
use std::path::Path;

use llmk_tok::{DecodeOptions, DisplayPolicy, EncodeOptions, SpecialPolicy, Tokenizer, Utf8Policy};

use crate::args::{Output, PromptSource};
use crate::error::Stop;
use crate::ids::{format_ids, read_ids};

/// Nguồn ID không cần metadata tokenizer.
pub(crate) fn load(
    model: &Path,
    source: PromptSource,
    special: SpecialPolicy,
) -> Result<(Vec<u32>, Option<Tokenizer>), Stop> {
    let text = match source {
        PromptSource::Ids(path) => return Ok((read_ids(&path)?, None)),
        PromptSource::Text(text) => text,
        PromptSource::TextFile(path) => std::fs::read_to_string(&path)
            .map_err(|err| Stop::Data(format!("{}: {err}", path.display())))?,
    };
    let tok = llmk_tok::open(model)?;
    let ids = tok.encode(
        &text,
        EncodeOptions {
            special,
            max_ids: None,
        },
    )?;
    Ok((ids, Some(tok)))
}

/// Chỉ EOS trong phần mới sinh mới kết thúc văn bản. JSON vẫn giữ toàn bộ ID.
pub(crate) fn print_generated(
    tok: &Tokenizer,
    all: &[u32],
    prompt_len: usize,
    display: DisplayPolicy,
    output: Output,
) -> Result<(), Stop> {
    let generated = all
        .get(prompt_len..)
        .ok_or_else(|| Stop::Data("dãy ID trả về ngắn hơn prompt".into()))?;
    let end = generated
        .iter()
        .position(|&id| id == tok.eos_id())
        .unwrap_or(generated.len());
    let text = tok.decode(
        &generated[..end],
        DecodeOptions {
            display,
            utf8: Utf8Policy::Replace,
        },
    )?;
    if output == Output::Json {
        println!(
            r#"{{"token_ids":[{}],"text":"{}"}}"#,
            format_ids(all, ","),
            escape_json(&text)
        );
    } else if io::stdout().is_terminal() {
        println!("{text}");
    } else {
        print!("{text}");
    }
    Ok(())
}

fn escape_json(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\x1f' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out
}

#[test]
fn escapes_json_controls_and_keeps_unicode() {
    assert_eq!(
        escape_json("ệ🙂\"\\\r\n\t\0\x08\x0c\x1f"),
        r#"ệ🙂\"\\\r\n\t\u0000\u0008\u000c\u001f"#
    );
}
