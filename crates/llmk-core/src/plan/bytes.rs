use super::error::PlanError;
use llmk_consts::engine::plan::bytes::KIB;
pub(crate) use llmk_consts::engine::plan::bytes::{GIB, MIB};

pub fn parse_bytes(text: &str) -> Result<u64, PlanError> {
    let (value, mul) = split_unit(text).ok_or_else(|| PlanError::Bytes(text.trim().into()))?;
    value.checked_mul(mul).ok_or(PlanError::Overflow)
}

fn split_unit(text: &str) -> Option<(u64, u64)> {
    let text = text.trim();
    const UNITS: &[(&str, u64)] = &[
        ("gib", GIB),
        ("mib", MIB),
        ("kib", KIB),
        ("gb", GIB),
        ("mb", MIB),
        ("kb", KIB),
        ("g", GIB),
        ("m", MIB),
        ("k", KIB),
    ];
    let lower = text.to_ascii_lowercase();
    for (suffix, mul) in UNITS {
        if let Some(number) = lower.strip_suffix(suffix) {
            let number = number.trim();
            if !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()) {
                return Some((number.parse().ok()?, *mul));
            }
        }
    }
    if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) {
        return Some((text.parse().ok()?, 1));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_binary_units() {
        assert_eq!(parse_bytes("24GiB").unwrap(), 24 * GIB);
        assert_eq!(parse_bytes("16MiB").unwrap(), 16 * MIB);
        assert_eq!(parse_bytes("4096").unwrap(), 4096);
        assert!(parse_bytes("24.5GiB").is_err());
        assert!(parse_bytes("999999999999GiB").is_err());
    }
}
