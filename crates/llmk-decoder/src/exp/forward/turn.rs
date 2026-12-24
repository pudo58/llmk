//! Mốc trong hội thoại: yêu cầu sau quay về đây thay vì đọc lại từ đầu.

use super::super::state::StateMark;
use super::*;
use crate::gpu::TurnHome;

/// Dùng được khi chuỗi chỉ dài thêm từ lúc đặt mốc. Đặt lại chuỗi thì phải bỏ mốc.
pub(crate) struct TurnMark {
    state: StateMark,
    home: TurnHome,
    /// Số vị trí K/V của từng lớp trên card.
    kv: Vec<usize>,
    /// Trạng thái DeltaNet khi nó nằm ở host.
    ssm: Option<[Vec<Vec<f32>>; 2]>,
    /// Dấu vết router lúc đặt mốc (`exp/habit.rs`).
    trace: Vec<f32>,
}

impl TurnMark {
    /// Số token đã nạp lúc đặt mốc.
    pub(crate) fn tokens(&self) -> usize {
        self.state.tokens()
    }
}

pub(crate) trait TurnSteps {
    /// Đặt mốc ở vị trí hiện tại. `None` khi chuỗi không lùi được.
    fn turn_mark(&self, seq: &ExpSequence) -> Result<Option<TurnMark>, ExpError>;

    /// Lùi chuỗi về mốc. `false`: mốc không còn dùng được, chưa đổi gì.
    fn turn_back(&self, seq: &mut ExpSequence, mark: &TurnMark) -> Result<bool, ExpError>;
}

impl TurnSteps for ExpModel {
    fn turn_mark(&self, seq: &ExpSequence) -> Result<Option<TurnMark>, ExpError> {
        // Lớp đo thử MTP có trạng thái riêng, không lùi được.
        if seq.mtp.is_some() {
            return Ok(None);
        }
        let mut kv = Vec::new();
        let home = crate::gpu::turn_save(&mut kv)?;
        let state = &seq.state;
        Ok(Some(TurnMark {
            state: state.mark(),
            ssm: matches!(home, TurnHome::Host)
                .then(|| [state.ssm_s.clone(), state.ssm_conv.clone()]),
            home,
            kv,
            trace: super::super::habit::save(),
        }))
    }

    fn turn_back(&self, seq: &mut ExpSequence, mark: &TurnMark) -> Result<bool, ExpError> {
        if mark.tokens() > seq.state.tokens.len()
            || !crate::gpu::turn_restore(&mark.home, &mark.kv)?
        {
            return Ok(false);
        }
        if let Some([s, conv]) = &mark.ssm {
            seq.state.ssm_s.clone_from(s);
            seq.state.ssm_conv.clone_from(conv);
        }
        super::super::habit::restore(&mark.trace);
        seq.state
            .rewind(&mark.state, self.cfg.n_kv * self.cfg.head_dim);
        Ok(true)
    }
}
