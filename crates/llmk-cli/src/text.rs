use std::io::{self, IsTerminal};
use std::path::Path;

use llmk_decoder::Finish;
use llmk_tok::{
    ChatOptions, DecodeOptions, DisplayPolicy, EncodeOptions, SpecialPolicy, StreamDecoder,
    Thinking, ThinkingBoundary, TokError, Tokenizer, TurnFormat, TurnMarks, Utf8Policy,
};

use crate::args::{ChatArgs, PromptSource};
use crate::error::Stop;
use crate::ids::{format_ids, read_ids};

mod answer;
mod turns;
pub(crate) use answer::{Answer, Live};
pub(crate) use llmk_tok::escape_json;
#[cfg(test)]
pub(crate) mod tests;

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
    /// Câu trả lời chia lượt.
    Turns(TurnMarks, TurnStart),
}

/// Prompt dừng ở đâu của một câu trả lời chia lượt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TurnStart {
    /// Trong phần suy nghĩ.
    Think,
    /// Trong câu trả lời.
    Answer,
    /// Ở đầu lượt: model tự chọn kênh.
    Head,
}

/// Cách đọc câu trả lời có phần suy nghĩ riêng.
fn split(tok: &Tokenizer) -> Result<View, TokError> {
    if let Some(marks) = tok.turn_marks()? {
        return Ok(View::Turns(marks, TurnStart::Think));
    }
    Ok(tok.thinking_boundary()?.map_or(View::Chat, View::Split))
}

fn view(tok: &Tokenizer, chat: Option<&ChatArgs>, json: bool) -> Result<View, Stop> {
    Ok(match chat {
        None => View::Raw,
        Some(c) if c.thinking == Thinking::Off || (c.show_thinking && !json) => View::Chat,
        Some(_) => split(tok)?,
    })
}

/// Dựng dần câu trả lời của một lượt chat, thinking để riêng. `tools`: yêu cầu có khai báo tool.
pub(crate) fn chat_answer(
    tok: &Tokenizer,
    thinking: Thinking,
    tools: bool,
) -> Result<Answer<'_>, TokError> {
    let view = match (thinking, tok.turn_marks()?) {
        (Thinking::On(_), _) => split(tok)?,
        (_, Some(marks)) if tools => View::Turns(marks, TurnStart::Head),
        (_, Some(marks)) => View::Turns(marks, TurnStart::Answer),
        _ => View::Chat,
    };
    Ok(Answer::new(tok, DisplayPolicy::HideSpecial, view))
}

/// Vì sao chưa có câu trả lời và cách chữa. `max_new` và `ctx` là tên giới hạn ở nơi gọi.
pub(crate) fn no_answer(n: usize, finish: Finish, max_new: &str, ctx: &str) -> String {
    let fix = match finish {
        Finish::Ctx => llmk_env::text!("hết ctx, tăng {ctx}", "ctx ran out, raise {ctx}"),
        Finish::End => llmk_env::tr!(
            "model dừng trước thẻ đóng, thử tắt thinking",
            "the model stopped before the closing tag, try turning thinking off"
        )
        .into(),
        Finish::MaxNew | Finish::Stopped => llmk_env::text!("tăng {max_new}", "raise {max_new}"),
    };
    llmk_env::text!(
        "chưa hết phần thinking sau {n} token, {fix}",
        "thinking not finished after {n} tokens, {fix}"
    )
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
    let generated = all.get(prompt_len..).ok_or_else(|| {
        Stop::Data(
            llmk_env::tr!(
                "dãy ID trả về ngắn hơn prompt",
                "the returned ID sequence is shorter than the prompt"
            )
            .into(),
        )
    })?;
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
