use std::fmt::Write;
use std::io::{self, IsTerminal};
use std::path::Path;

use llmk_decoder::Finish;
use llmk_tok::{
    ChatOptions, DecodeOptions, DisplayPolicy, EncodeOptions, SpecialPolicy, StreamDecoder,
    Thinking, ThinkingBoundary, TokError, Tokenizer, Utf8Policy,
};

use crate::args::{ChatArgs, PromptSource};
use crate::error::Stop;
use crate::ids::{format_ids, read_ids};

mod answer;
pub(crate) use answer::{Answer, Live};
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
        None => {
            let options = EncodeOptions {
                special,
                max_ids: None,
            };
            let mut ids = tok.encode(text, options)?;
            if let Some(bos) = llmk_tok::bos_id(tok).filter(|bos| ids.first() != Some(bos)) {
                ids.insert(0, bos);
            }
            Ok(ids)
        }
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
        Some(_) => tok.thinking_boundary()?.map_or(View::Chat, View::Split),
    })
}

/// Dựng dần câu trả lời của một lượt chat, thinking để riêng.
pub(crate) fn chat_answer(tok: &Tokenizer, thinking: Thinking) -> Result<Answer<'_>, TokError> {
    let view = match thinking {
        Thinking::Off => View::Chat,
        Thinking::On(_) => tok.thinking_boundary()?.map_or(View::Chat, View::Split),
    };
    Ok(Answer::new(tok, DisplayPolicy::HideSpecial, view))
}

/// Vì sao chưa có câu trả lời và cách chữa. `max_new` và `ctx` là tên giới hạn ở nơi gọi.
pub(crate) fn no_answer(n: usize, finish: Finish, max_new: &str, ctx: &str) -> String {
    let fix = match finish {
        Finish::Ctx => format!("hết ctx, tăng {ctx}"),
        Finish::End => "model dừng trước thẻ đóng, thử tắt thinking".into(),
        Finish::MaxNew | Finish::Stopped => format!("tăng {max_new}"),
    };
    format!("chưa hết phần thinking sau {n} token, {fix}")
}

/// `run --json`. `token_ids` giữ toàn bộ ID, `text` chỉ gồm phần mới sinh trước EOS.
pub(crate) fn print_json(
    tok: &Tokenizer,
    all: &[u32],
    prompt_len: usize,
    display: DisplayPolicy,
    chat: Option<&ChatArgs>,
    finish: Finish,
) -> Result<(), Stop> {
    let (json, unfinished) = render_generated(tok, all, prompt_len, display, true, chat)?;
    if let Some(n) = unfinished {
        eprintln!("llmk: {}", no_answer(n, finish, "--max-new", "--ctx"));
    }
    println!("{json}");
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
    let raw = matches!(view, View::Raw);
    let mut answer = Answer::new(tok, display, view);
    let mut text = String::new();
    for &id in generated {
        if !answer.push(id, &mut text)? {
            break;
        }
    }
    let unfinished = answer.finish(&mut text)?;
    if !json {
        return Ok((text, unfinished));
    }
    let field = if raw {
        String::new()
    } else {
        format!(r#","thinking":"{}""#, escape_json(&answer.thinking))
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

pub(crate) fn escape_json(text: &str) -> String {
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
