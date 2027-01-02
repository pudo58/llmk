//! Trả RAM của expert mà card đang giữ: bản trên card thành bản duy nhất (`rt/sole.rs`).

#[cfg(any(windows, target_os = "linux"))]
pub(crate) use super::rt::{
    cached_by_heat, forget_sole, hold_cached, keep_sole, loosen_ram, pinned_spans,
};

#[cfg(not(any(windows, target_os = "linux")))]
mod none {
    use super::super::*;

    pub(crate) fn cached_by_heat() -> Result<Vec<ExpertKey>, GemvError> {
        Ok(Vec::new())
    }

    pub(crate) fn pinned_spans() -> Vec<(usize, usize)> {
        Vec::new()
    }

    pub(crate) fn loosen_ram() -> Result<bool, GemvError> {
        Ok(false)
    }

    pub(crate) fn keep_sole(_: &[ExpertKey]) {}

    pub(crate) fn forget_sole() {}

    pub(crate) fn hold_cached(_: ExpertKey) -> Option<ExpertHold> {
        None
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) use none::*;
