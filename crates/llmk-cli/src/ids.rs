use std::path::Path;

use crate::error::Stop;

pub(crate) fn read_ids(path: &Path) -> Result<Vec<u32>, Stop> {
    let text = std::fs::read_to_string(path)
        .map_err(|err| Stop::Data(format!("{}: {err}", path.display())))?;
    text.split_whitespace()
        .map(|word| {
            word.parse::<u32>()
                .map_err(|_| Stop::Data(format!("token id không hợp lệ: {word}")))
        })
        .collect()
}
