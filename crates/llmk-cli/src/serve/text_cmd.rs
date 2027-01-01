use super::*;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct TextCmd {
    pub max_new: u32,
    pub thinking: Option<Thinking>,
    pub payload: String,
}

/// Chỉ tách các trường cố định. Khoảng trắng sau dấu cách cuối thuộc payload.
pub(super) fn parse_text(line: &str) -> Result<Option<TextCmd>, String> {
    let (name, rest) = line.split_at(line.find(char::is_whitespace).unwrap_or(line.len()));
    if !matches!(name, TEXT | CHAT) {
        return Ok(None);
    }
    let rest = rest.strip_prefix(' ').ok_or_else(|| {
        llmk_env::text!(
            "{name} cần một dấu cách trước MAX_NEW",
            "{name} needs one space before MAX_NEW"
        )
    })?;
    let (count, rest) = rest.split_once(' ').unwrap_or((rest, ""));
    let max_new = count
        .parse::<u32>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| {
            llmk_env::text!(
                "{name} cần MAX_NEW là số nguyên dương",
                "{name} needs MAX_NEW to be a positive integer"
            )
        })?;
    let (thinking, payload) = if name == CHAT {
        let (mode, payload) = rest.split_once(' ').unwrap_or((rest, ""));
        let thinking = match mode {
            "on" => Thinking::default(),
            "off" => Thinking::Off,
            _ => return Err(llmk_env::tr!("chat cần on hoặc off", "chat needs on or off").into()),
        };
        (Some(thinking), payload)
    } else {
        (None, rest)
    };
    Ok(Some(TextCmd {
        max_new,
        thinking,
        payload: unescape(payload)?,
    }))
}

pub(super) fn unescape(payload: &str) -> Result<String, String> {
    let mut out = String::with_capacity(payload.len());
    let mut chars = payload.chars();
    while let Some(c) = chars.next() {
        out.push(if c == '\\' {
            match chars.next() {
                Some('n') => '\n',
                Some('r') => '\r',
                Some('t') => '\t',
                Some('\\') => '\\',
                Some(c) => {
                    return Err(llmk_env::text!(
                        "escape không hợp lệ: \\{}",
                        "invalid escape: \\{}",
                        c.escape_debug()
                    ));
                }
                None => {
                    return Err(llmk_env::tr!(
                        "thiếu ký tự sau dấu \\ cuối dòng",
                        "missing character after the \\ at the end of the line"
                    )
                    .into());
                }
            }
        } else {
            c
        });
    }
    Ok(out)
}

pub(super) fn text_reply(
    text: &str,
    unfinished: Option<usize>,
    finish: Finish,
) -> Result<String, String> {
    if let Some(n) = unfinished {
        return if finish == Finish::Stopped {
            Ok(STOPPED_TEXT.into())
        } else {
            Err(text::no_answer(
                n,
                finish,
                "MAX_NEW",
                llmk_env::tr!("--ctx của serve", "serve's --ctx"),
            ))
        };
    }
    let mut out = String::from(match finish {
        Finish::Stopped => STOPPED_TEXT,
        Finish::Ctx => FULL_TEXT,
        Finish::MaxNew | Finish::End => OK_TEXT,
    });
    if !text.is_empty() {
        out.push(' ');
    }
    for c in text.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            _ => out.push(c),
        }
    }
    Ok(out)
}
