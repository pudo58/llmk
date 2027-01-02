//! Hội thoại Llama 3: mỗi lượt là `<|start_header_id|>vai<|end_header_id|>`, hai LF, nội dung đã cắt khoảng
//! trắng, `<|eot_id|>`. Lượt system luôn có, mang ngày hôm nay như template gốc. Khai báo tool đứng đầu câu hỏi
//! đầu tiên, kết quả tool là lượt `ipython`.

use super::calls::indent;
use super::*;

/// `date` dạng `26 Jul 2024`.
pub(super) fn build(
    tok: &Tokenizer,
    messages: &[ChatMessage<'_>],
    tools: &[String],
    date: &str,
) -> Result<Vec<u32>, TokError> {
    let bos = tok.bos.ok_or(TokError::Missing(BOS))?;
    let [open, close, end] = [HEADER, HEADER_END, EOT].map(|name| special_id(tok, name));
    let (open, close, end) = (open?, close?, end?);
    let mut ids = vec![bos];
    let mut turn = |role: &'static str, text: Option<&str>| -> Result<(), TokError> {
        ids.push(open);
        ids.extend(tok.encode(role, EncodeOptions::default())?);
        ids.push(close);
        // LF của template dính với đầu nội dung khi tách đoạn, nên mã hoá chung một chuỗi.
        let body = format!("{DOUBLE_LF}{}", text.unwrap_or_default());
        ids.extend(tok.encode(&body, EncodeOptions::default())?);
        ids.extend(text.map(|_| end));
        Ok(())
    };
    let (system, rest) = match messages.split_first() {
        Some((first, rest)) if first.role == Role::System => (trim(first.content), rest),
        _ => ("", messages),
    };
    let env = if tools.is_empty() { "" } else { LLAMA_ENV };
    turn(
        SYSTEM,
        Some(&format!("{env}{LLAMA3_CUTOFF}{date}\n\n{system}")),
    )?;
    if !tools.is_empty() && rest.first().is_none_or(|m| m.role != Role::User) {
        return Err(TokError::Chat(llmk_env::tr!(
            "Llama cần câu hỏi user đứng đầu khi có tool",
            "Llama needs a user question first when there are tools"
        )));
    }
    for (at, message) in rest.iter().enumerate() {
        let content = trim(message.content);
        match (message.role, message.calls) {
            (Role::System, _) => turn(SYSTEM, Some(content))?,
            (Role::User, _) if at == 0 && !tools.is_empty() => {
                let mut text = String::from(LLAMA_TOOLS);
                for tool in tools {
                    text.push_str(&indent(tool));
                    text.push_str(DOUBLE_LF);
                }
                turn(USER, Some(&(text + content)))?;
            }
            (Role::User, _) => turn(USER, Some(content))?,
            (Role::Assistant, []) => turn(ASSISTANT, Some(content))?,
            // Template bỏ phần chữ đi kèm lời gọi.
            (Role::Assistant, [call]) => {
                let text = format!(
                    r#"{{"name": {}, "parameters": {}}}"#,
                    quote(&call.name),
                    call.json
                );
                turn(ASSISTANT, Some(&text))?;
            }
            (Role::Assistant, _) => {
                return Err(TokError::Chat(llmk_env::tr!(
                    "Llama chỉ nhận một lời gọi tool mỗi lượt",
                    "Llama accepts only one tool call per turn"
                )));
            }
            (Role::Tool, _) => turn(IPYTHON, Some(&quote(message.content)))?,
        }
    }
    turn(ASSISTANT, None)?;
    Ok(ids)
}

/// Ngày hôm nay theo UTC, như `strftime_now("%d %b %Y")`.
pub(super) fn today() -> String {
    written(date())
}

fn written((year, month, day): (u64, u64, u64)) -> String {
    format!("{day:02} {} {year}", MONTHS[month as usize - 1])
}

/// (năm, tháng, ngày) hôm nay theo UTC.
pub(super) fn date() -> (u64, u64, u64) {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    date_of(now.map_or(0, |d| d.as_secs() / 86_400))
}

/// Ngày thứ `days` từ 1/1/1970 theo lịch Gregory (thuật toán `civil_from_days` của Hinnant).
fn date_of(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let (era, doe) = (z / 146_097, z % 146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = (mp + 2) % 12;
    let year = yoe + era * 400 + u64::from(month < 2);
    (year, month + 1, day)
}

#[cfg(test)]
mod tests {
    use super::{date_of, written};

    #[test]
    fn dates_cross_months_and_leap_days() {
        for (days, date) in [
            (0, "01 Jan 1970"),
            (19_782, "29 Feb 2024"),
            (19_783, "01 Mar 2024"),
            (19_930, "26 Jul 2024"),
            (20_453, "31 Dec 2025"),
            (20_454, "01 Jan 2026"),
        ] {
            assert_eq!(written(date_of(days)), date);
        }
    }
}
