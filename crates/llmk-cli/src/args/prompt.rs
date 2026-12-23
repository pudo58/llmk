use super::*;
use llmk_tok::{DecodeOptions, DisplayPolicy, Effort, SpecialPolicy, Thinking, Utf8Policy};

pub(crate) enum PromptSource {
    Ids(PathBuf),
    Text(String),
    TextFile(PathBuf),
}

#[derive(PartialEq, Eq)]
pub(crate) enum Output {
    Text,
    Ids,
    Json,
}

pub(crate) struct Prompt {
    pub source: PromptSource,
    pub chat: Option<ChatArgs>,
    pub special: SpecialPolicy,
    pub display: DisplayPolicy,
    pub output: Output,
}

pub(crate) struct ChatArgs {
    pub thinking: Thinking,
    pub system: Option<String>,
    pub show_thinking: bool,
}

fn parse_chat(args: &[String]) -> Result<Option<ChatArgs>, Stop> {
    if !switch(args, "--chat")? {
        for flag in ["--thinking", "--effort", "--system", "--show-thinking"] {
            if flag_on(args, flag) {
                return Err(Stop::Usage(format!("{flag} cần --chat")));
            }
        }
        return Ok(None);
    }
    if flag_on(args, "--special") {
        return Err(Stop::Usage(
            "--chat luôn dùng literal, không nhận --special".into(),
        ));
    }
    let show_thinking = switch(args, "--show-thinking")?;
    if show_thinking && args[0] != "run" {
        return Err(Stop::Usage(
            "--show-thinking chỉ dùng với run --chat".into(),
        ));
    }
    Ok(Some(ChatArgs {
        thinking: parse_thinking(args)?,
        system: optional_raw(args, "--system")?,
        show_thinking,
    }))
}

/// `--thinking` và `--effort`.
pub(super) fn parse_thinking(args: &[String]) -> Result<Thinking, Stop> {
    let effort = match optional_raw(args, "--effort")?.as_deref() {
        None => None,
        Some("high") => Some(Effort::High),
        Some("low") => Some(Effort::Low),
        Some("xhigh") => Some(Effort::XHigh),
        _ => return Err(Stop::Usage("--effort cần xhigh, high hoặc low".into())),
    };
    match optional_raw(args, "--thinking")?.as_deref() {
        None | Some("on") => Ok(effort.map(Thinking::On).unwrap_or_default()),
        Some("off") if effort.is_none() => Ok(Thinking::Off),
        Some("off") => Err(Stop::Usage(
            "--thinking off không dùng cùng --effort".into(),
        )),
        _ => Err(Stop::Usage("--thinking cần on hoặc off".into())),
    }
}

pub(super) fn reject_text(args: &[String], mode: &str) -> Result<(), Stop> {
    if let Some(flag) = args.iter().find(|arg| TEXT_FLAGS.contains(&arg.as_str())) {
        return Err(Stop::Usage(format!("{mode} không dùng cùng {flag}")));
    }
    Ok(())
}

fn switch(args: &[String], flag: &str) -> Result<bool, Stop> {
    match args.iter().filter(|arg| *arg == flag).count() {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(Stop::Usage(format!("{flag} lặp lại"))),
    }
}

fn display(args: &[String]) -> Result<DisplayPolicy, Stop> {
    Ok(if switch(args, "--show-special")? {
        DisplayPolicy::Keep
    } else {
        DisplayPolicy::HideSpecial
    })
}

pub(super) fn decode_options(args: &[String]) -> Result<DecodeOptions, Stop> {
    Ok(DecodeOptions {
        display: display(args)?,
        utf8: if switch(args, "--strict")? {
            Utf8Policy::Strict
        } else {
            Utf8Policy::Replace
        },
    })
}

pub(super) fn parse_prompt(args: &[String]) -> Result<Prompt, Stop> {
    let tokenize = args[0] == "tokenize";
    let source = match (
        optional_raw(args, "--ids-file")?,
        optional_raw(args, "--prompt")?,
        optional_raw(args, "--prompt-file")?,
    ) {
        (Some(path), None, None) => {
            reject_text(args, "--ids-file")?;
            // run với ID luôn in từng dòng, kể cả khi có --json.
            return Ok(Prompt {
                source: PromptSource::Ids(path.into()),
                chat: None,
                special: SpecialPolicy::Literal,
                display: DisplayPolicy::HideSpecial,
                output: Output::Ids,
            });
        }
        (None, Some(text), None) => PromptSource::Text(text),
        (None, None, Some(path)) => PromptSource::TextFile(path.into()),
        _ => {
            let flags = if tokenize {
                "--prompt hoặc --prompt-file"
            } else {
                "--ids-file, --prompt hoặc --prompt-file"
            };
            return Err(Stop::Usage(format!("cần đúng một nguồn prompt: {flags}")));
        }
    };
    let special = match optional_raw(args, "--special")?.as_deref() {
        None | Some("literal") => SpecialPolicy::Literal,
        Some("user") => SpecialPolicy::User,
        Some("all") => SpecialPolicy::All,
        _ => return Err(Stop::Usage("--special cần literal, user hoặc all".into())),
    };
    let output = match optional_raw(args, "--output")?.as_deref() {
        None | Some("text") => Output::Text,
        Some("ids") => Output::Ids,
        _ => return Err(Stop::Usage("--output cần text hoặc ids".into())),
    };
    Ok(Prompt {
        source,
        chat: parse_chat(args)?,
        special,
        display: display(args)?,
        output: if switch(args, "--json")? {
            Output::Json
        } else {
            output
        },
    })
}
