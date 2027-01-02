use super::*;

/// Mỗi khoá trượt chỉ được giữ một slot trong lô.
pub(super) fn check(batch: &BatchReserve, key: ExpertKey) -> Result<(), CacheError> {
    if batch.bufs.iter().any(|(other, _)| *other == key) {
        return Err(CacheError::Io(llmk_env::text!(
            "trùng expert {key:?} trong lô",
            "duplicate expert {key:?} in batch"
        )));
    }
    Ok(())
}

/// Chỉ dò lại danh sách đã chọn khi đầu vào có khoá trùng.
pub(super) fn skip(plan: &GivePlan<'_>, out: &Given, unique: usize, key: ExpertKey) -> bool {
    out.twins.len() >= plan.most || (unique < plan.first.len() && out.twins.contains(&key))
}
