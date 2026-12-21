use std::fmt::Write;
use std::io::{self, IsTerminal};
use std::path::Path;

use llmk_tok::{
    ChatOptions, DecodeOptions, DisplayPolicy, EncodeOptions, SpecialPolicy, Thinking,
    ThinkingBoundary, Tokenizer, Utf8Policy,
};

use crate::args::{ChatArgs, Output, PromptSource};
use crate::error::Stop;
use crate::ids::{format_ids, read_ids};

#[cfg(test)]
mod tests;

/// Nguồn ID không cần metadata tokenizer.
pub(crate) fn load(
    model: &Path,
    source: PromptSource,
    special: SpecialPolicy,
    chat: Option<&ChatArgs>,
) -> Result<(Vec<u32>, Option<Tokenizer>), Stop> {
    let text = match source {
        PromptSource::Ids(path) => return Ok((read_ids(&path)?, None)),
        PromptSource::Text(text) => text,
        PromptSource::TextFile(path) => std::fs::read_to_string(&path)
            .map_err(|err| Stop::Data(format!("{}: {err}", path.display())))?,
    };
    let tok = llmk_tok::open(model)?;
    let ids = encode(&tok, &text, special, chat)?;
    Ok((ids, Some(tok)))
}

pub(crate) fn encode(
    tok: &Tokenizer,
    text: &str,
    special: SpecialPolicy,
    chat: Option<&ChatArgs>,
) -> Result<Vec<u32>, llmk_tok::TokError> {
    match chat {
        Some(chat) => tok.chat(
            text,
            ChatOptions {
                thinking: chat.thinking,
                system: chat.system.as_deref(),
            },
        ),
        None => tok.encode(
            text,
            EncodeOptions {
                special,
                max_ids: None,
            },
        ),
    }
}

enum View {
    Raw,
    Chat,
    Split(ThinkingBoundary),
}

fn view(tok: &Tokenizer, chat: Option<&ChatArgs>, json: bool) -> Result<View, Stop> {
    Ok(match chat {
        None => View::Raw,
        Some(c) if c.thinking == Thinking::Off || (c.show_thinking && !json) => View::Chat,
        Some(_) => View::Split(tok.thinking_boundary()?),
    })
}

/// Chỉ EOS trong phần mới sinh mới kết thúc văn bản. JSON vẫn giữ toàn bộ ID.
pub(crate) fn print_generated(
    tok: &Tokenizer,
    all: &[u32],
    prompt_len: usize,
    display: DisplayPolicy,
    output: Output,
    chat: Option<&ChatArgs>,
) -> Result<(), Stop> {
    let json = output == Output::Json;
    let (text, unfinished) = render_generated(tok, all, prompt_len, display, json, chat)?;
    if let Some(n) = unfinished {
        eprintln!(
            "llmk: chưa hết phần thinking sau {n} token, tăng --max-new hoặc dùng --show-thinking"
        );
        if !json {
            return Ok(());
        }
    }
    if json || io::stdout().is_terminal() {
        println!("{text}");
    } else {
        print!("{text}");
    }
    Ok(())
}

/// Dùng chung cho run và serve. Trả số token trước EOS nếu chưa có thẻ đóng.
pub(crate) fn render_generated(
    tok: &Tokenizer,
    all: &[u32],
    prompt_len: usize,
    display: DisplayPolicy,
    json: bool,
    chat: Option<&ChatArgs>,
) -> Result<(String, Option<usize>), Stop> {
    render(tok, all, prompt_len, display, json, view(tok, chat, json)?)
}

fn render(
    tok: &Tokenizer,
    all: &[u32],
    prompt_len: usize,
    display: DisplayPolicy,
    json: bool,
    view: View,
) -> Result<(String, Option<usize>), Stop> {
    let generated = all
        .get(prompt_len..)
        .ok_or_else(|| Stop::Data("dãy ID trả về ngắn hơn prompt".into()))?;
    let end = generated
        .iter()
        .position(|&id| id == tok.eos_id())
        .unwrap_or(generated.len());
    let generated = &generated[..end];
    let options = DecodeOptions {
        display,
        utf8: Utf8Policy::Replace,
    };
    let mut unfinished = None;
    let mut thinking = String::new();
    let text = if let View::Split(boundary) = view {
        let (reason, answer) = match generated.iter().position(|&id| id == boundary.end_id) {
            Some(i) => (&generated[..i], &generated[i + 1..]),
            None => {
                unfinished = Some(end);
                (generated, &[][..])
            }
        };
        if json {
            thinking = tok.decode(reason, options)?;
        }
        let mut text = tok.decode(answer, options)?;
        // Hai LF có thể nằm trong một hoặc nhiều token.
        if text.starts_with(boundary.separator) {
            text.drain(..boundary.separator.len());
        }
        text
    } else {
        tok.decode(generated, options)?
    };
    if !json {
        return Ok((text, unfinished));
    }
    let field = if matches!(view, View::Raw) {
        String::new()
    } else {
        format!(r#","thinking":"{}""#, escape_json(&thinking))
    };
    Ok((
        format!(
            r#"{{"token_ids":[{}],"text":"{}"{field}}}"#,
            format_ids(all, ","),
            escape_json(&text)
        ),
        unfinished,
    ))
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
