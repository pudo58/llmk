//! Hội thoại Llama 3: mỗi lượt là `<|start_header_id|>vai<|end_header_id|>`, hai LF, nội dung đã cắt khoảng
//! trắng, `<|eot_id|>`. Lượt system luôn có, mang ngày hôm nay như template gốc.

use super::*;

/// `date` dạng `26 Jul 2024`.
pub(super) fn build(
    tok: &Tokenizer,
    messages: &[ChatMessage<'_>],
    tools: &[String],
    date: &str,
) -> Result<Vec<u32>, TokError> {
    let odd = |m: &ChatMessage<'_>| m.role == Role::Tool || !m.calls.is_empty();
    if !tools.is_empty() || messages.iter().any(odd) {
        return Err(TokError::Chat(NO_TOOLS));
    }
    let bos = tok.bos.ok_or(TokError::Missing(BOS))?;
    let [open, close, end] = [HEADER, HEADER_END, EOT].map(|name| special_id(tok, name));
    let (open, close, end) = (open?, close?, end?);
    let mut ids = vec![bos];
    let mut turn = |role: &'static str, text: Option<&str>| -> Result<(), TokError> {
        ids.extend([open, normal_id(tok, role)?, close]);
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
    turn(SYSTEM, Some(&format!("{LLAMA3_CUTOFF}{date}\n\n{system}")))?;
    for message in rest {
        let role = match message.role {
            Role::System => SYSTEM,
            Role::User => USER,
            _ => ASSISTANT,
        };
        turn(role, Some(trim(message.content)))?;
    }
    turn(ASSISTANT, None)?;
    Ok(ids)
}

/// Ngày hôm nay theo UTC, như `strftime_now("%d %b %Y")`.
pub(super) fn today() -> String {
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
    date_of(now.map_or(0, |d| d.as_secs() / 86_400))
}

/// Ngày thứ `days` từ 1/1/1970 theo lịch Gregory (thuật toán `civil_from_days` của Hinnant).
fn date_of(days: u64) -> String {
    let z = days + 719_468;
    let (era, doe) = (z / 146_097, z % 146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = (mp + 2) % 12;
    let year = yoe + era * 400 + u64::from(month < 2);
    format!("{day:02} {} {year}", MONTHS[month as usize])
}

#[cfg(test)]
mod tests {
    use super::date_of;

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
            assert_eq!(date_of(days), date);
        }
    }
}
