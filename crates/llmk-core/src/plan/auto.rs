//! Tự chọn trần RAM khi người dùng không đặt `--ram`.
//!
//! Nạp hết expert nhanh hơn LRU nhiều lần, còn RAM dư thêm không làm nhanh hơn. Vì vậy chọn mức
//! nhỏ nhất đủ nạp hết; không đủ thì lấy mức LRU lớn nhất mà máy còn chịu được.

use super::decide::ExpertMode;
use super::error::PlanError;
use super::file::FilePlan;
use crate::probe::MemoryStatus;
use llmk_consts::engine::plan::auto::{
    HEADROOM, KEEP_MAX, KEEP_MIN, KEEP_PART, RECLAIM_PART, ROW_CACHE, STEP,
};

/// RAM của máy, theo góc nhìn của phép chọn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Machine {
    pub total: u64,
    pub available: u64,
    /// Phần có thể lấy thêm ngoài `available` vì hệ điều hành đẩy được ứng dụng khác ra đĩa.
    pub reclaim: u64,
}

impl Machine {
    /// Windows luôn có pagefile nên mượn thêm được một phần. Linux có thể không có swap, và
    /// container vượt giới hạn thì bị kill, nên chỉ dùng phần còn trống.
    pub fn from_status(status: &MemoryStatus) -> Self {
        Self {
            total: status.total_bytes,
            available: status.available_bytes,
            reclaim: if cfg!(windows) {
                status.total_bytes / RECLAIM_PART
            } else {
                0
            },
        }
    }

    /// Phần để lại cho hệ điều hành.
    fn ceiling(&self) -> u64 {
        let keep = (self.total / KEEP_PART).clamp(KEEP_MIN, KEEP_MAX);
        self.total.saturating_sub(keep)
    }
}

/// Byte model cần, đã gồm trạng thái phiên.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamNeed {
    pub pinned: u64,
    pub experts: u64,
    /// Expert lớn nhất; 0 khi model không có expert.
    pub one_expert: u64,
    /// Phần `pinned` nằm trên card: bản trong RAM được trả lại sau khi nạp.
    pub on_card: u64,
}

impl RamNeed {
    pub fn of(plan: &FilePlan, on_card: u64) -> Self {
        Self {
            pinned: plan.pinned_bytes,
            experts: plan.expert_pool_bytes,
            one_expert: plan.max_expert_bytes,
            on_card: on_card.min(plan.pinned_bytes),
        }
    }

    /// Trần RAM nhỏ nhất nạp hết expert, làm tròn lên `STEP` để không đổi theo ngữ cảnh.
    pub fn preload(&self) -> Option<u64> {
        self.pinned
            .checked_add(self.experts)?
            .checked_add(ROW_CACHE)?
            .checked_next_multiple_of(STEP)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoRam {
    pub budget: u64,
    pub mode: ExpertMode,
    /// Byte vượt quá phần đang trống: máy sẽ phải đẩy ứng dụng khác ra đĩa.
    pub over: u64,
    /// LRU: byte RAM trống cần thêm để nạp hết model. 0 khi đã nạp hết.
    pub missing: u64,
    /// RAM vật lý của máy đủ để nạp hết model, nếu đóng bớt ứng dụng.
    pub machine_fits: bool,
}

/// `Err(NotEnough)` khi máy không chứa nổi phần luôn phải nằm trong RAM.
pub fn pick_ram(need: &RamNeed, machine: &Machine) -> Result<AutoRam, PlanError> {
    let full = need.preload().ok_or(PlanError::Overflow)?;
    let ceiling = machine.ceiling();
    let real = full - need.on_card;
    let reach = ceiling.min(machine.available.saturating_add(machine.reclaim));
    if real <= reach {
        return Ok(AutoRam {
            budget: full,
            mode: ExpertMode::Preload,
            over: real.saturating_sub(machine.available),
            missing: 0,
            machine_fits: true,
        });
    }
    let least = need
        .pinned
        .checked_add(need.one_expert)
        .ok_or(PlanError::Overflow)?;
    if least > ceiling {
        return Err(PlanError::NotEnough {
            need: least,
            have: ceiling,
        });
    }
    let budget = machine
        .available
        .saturating_sub(HEADROOM)
        .min(ceiling)
        .max(least);
    Ok(AutoRam {
        budget,
        mode: ExpertMode::Lru,
        over: budget.saturating_sub(machine.available),
        missing: real - reach,
        machine_fits: real <= ceiling,
    })
}

#[cfg(test)]
mod tests;
