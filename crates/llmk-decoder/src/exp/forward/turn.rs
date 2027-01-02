//! Mốc trong hội thoại: yêu cầu sau quay về đây thay vì đọc lại từ đầu.

use super::super::state::StateMark;
use super::*;
use crate::gpu::TurnHome;
use llmk_consts::decoder::decode::TURN_MARKS;
use llmk_consts::decoder::decode::books::PIECE;
use std::sync::Arc;

mod volume;
pub(crate) use volume::Volume;

/// Dùng được khi chuỗi chỉ dài thêm từ lúc đặt mốc. Đặt lại chuỗi thì phải bỏ mốc. Phần nặng dùng chung
/// giữa các bản sao.
#[derive(Clone)]
pub(crate) struct TurnMark {
    state: StateMark,
    home: TurnHome,
    /// Số vị trí K/V của từng lớp trên card.
    kv: Vec<usize>,
    /// Trạng thái DeltaNet khi nó nằm ở host.
    ssm: Option<Arc<[Vec<Vec<f32>>; 2]>>,
    /// Dấu vết router lúc đặt mốc (`exp/habit.rs`).
    trace: Vec<f32>,
    /// DeltaNet đã lùi về CPU, không cấp lại trạng thái rỗng khi trở về mốc.
    gdn_cpu: bool,
    /// Cuối một câu hỏi đã được trả lời.
    pub(crate) asked: bool,
}

impl TurnMark {
    /// Số token đã nạp lúc đặt mốc.
    pub(crate) fn tokens(&self) -> usize {
        self.state.tokens()
    }

    /// Bỏ mốc sau khi lùi về nó.
    pub(crate) fn spend(self) {
        crate::gpu::turn_free(self.home);
    }

    /// RAM của bản lưu DeltaNet.
    pub(crate) fn bytes(&self) -> usize {
        match (&self.home, &self.ssm) {
            (TurnHome::Card(saved), _) => saved.iter().map(Vec::len).sum(),
            (TurnHome::Host, Some(ssm)) => ssm.iter().flatten().map(|v| v.len() * 4).sum(),
            (TurnHome::Host, None) => 0,
        }
    }
}

pub(crate) trait TurnSteps {
    /// Đặt mốc ở vị trí hiện tại. `None` khi chuỗi không lùi được.
    fn turn_mark(&self, seq: &ExpSequence) -> Result<Option<TurnMark>, ExpError>;

    /// Lùi chuỗi về mốc. `false`: mốc không còn dùng được, chưa đổi gì.
    fn turn_back(&self, seq: &mut ExpSequence, mark: &TurnMark) -> Result<bool, ExpError>;

    /// Chuỗi mới giống `seq` tới `mark`. Phải `turn_back` về `mark` trước khi chạy.
    fn turn_copy(&self, seq: &ExpSequence, mark: &TurnMark) -> ExpSequence;
}

impl TurnSteps for ExpModel {
    fn turn_mark(&self, seq: &ExpSequence) -> Result<Option<TurnMark>, ExpError> {
        let mut kv = Vec::new();
        let (home, gdn_cpu) = crate::gpu::turn_save(&mut kv)?;
        let state = &seq.state;
        Ok(Some(TurnMark {
            state: state.mark(),
            ssm: matches!(home, TurnHome::Host)
                .then(|| Arc::new([state.ssm_s.clone(), state.ssm_conv.clone()])),
            home,
            kv,
            trace: super::super::habit::save(),
            gdn_cpu,
            asked: false,
        }))
    }

    fn turn_back(&self, seq: &mut ExpSequence, mark: &TurnMark) -> Result<bool, ExpError> {
        if mark.tokens() > seq.state.tokens.len()
            || !crate::gpu::turn_restore(&mark.home, &mark.kv, mark.gdn_cpu)?
        {
            return Ok(false);
        }
        if let Some([s, conv]) = mark.ssm.as_deref() {
            seq.state.ssm_s.clone_from(s);
            seq.state.ssm_conv.clone_from(conv);
        }
        super::super::habit::restore(&mark.trace);
        seq.state
            .rewind(&mark.state, self.cfg.n_kv * self.cfg.head_dim);
        Ok(true)
    }

    fn turn_copy(&self, seq: &ExpSequence, mark: &TurnMark) -> ExpSequence {
        ExpSequence {
            state: seq.state.prefix(&mark.state, &self.cfg),
            // Card vẫn đang giữ expert của lượt trước, nên giữ luật nhận expert của decode.
            decode_cache: seq.decode_cache.as_ref().and_then(|_| {
                super::super::copy_plan::DecodeCache::configured(self.cfg.n_layers, true)
            }),
            ..self.sequence()
        }
    }
}
