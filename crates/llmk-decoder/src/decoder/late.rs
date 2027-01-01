//! Dựng lại chuỗi khi CPU không kịp trả expert cho card trong một token tiếp sức.

use super::*;
use crate::exp::TurnSteps;
use llmk_consts::decoder::decode::STEP_MAX;

/// Chạy một token của `GreedyDecoder`, tự phục hồi một lần.
pub(super) trait LateRetry {
    /// `step` chạy một lượt từ trạng thái hiện tại. Khi nó lỗi vì CPU trả lời chậm, dựng lại chuỗi trước
    /// lượt đó (tiếp sức nghỉ một thời gian) rồi chạy lại `step`. Lỗi khác trả nguyên.
    fn run_token<T>(
        &mut self,
        step: impl FnMut(&mut DecoderModel, &mut Sequence) -> Result<T, DecoderError>,
    ) -> Result<T, DecoderError>;

    /// Lùi chuỗi vừa hỏng về mốc hội thoại cuối (`Resume::mark_turn`), hoặc đặt lại từ đầu khi không
    /// lùi được. Trả số token giữ được.
    fn salvage(&mut self) -> Result<usize, DecoderError>;

    /// Nạp `tokens` nối tiếp chuỗi hiện tại.
    fn refill(&mut self, tokens: &[u32]) -> Result<(), DecoderError>;
}

impl LateRetry for GreedyDecoder {
    fn run_token<T>(
        &mut self,
        mut step: impl FnMut(&mut DecoderModel, &mut Sequence) -> Result<T, DecoderError>,
    ) -> Result<T, DecoderError> {
        let first = self.run(&mut step);
        let late = first.is_err() && self.model.exp.as_ref().is_some_and(crate::exp::relay_late);
        if !late {
            return first;
        }
        let tokens = match &self.sequence.exp {
            Some(seq) => seq.tokens().to_vec(),
            None => return first,
        };
        let kept = self.salvage()?;
        let lost = &tokens[kept..];
        llmk_env::say!(
            "llmk: CPU bị nghẽn hơn 1 giây (thiếu RAM hoặc quá tải), nạp lại {} token và tạm tắt tiếp sức",
            "llmk: CPU stalled for more than 1 second (not enough RAM or overloaded), reloading {} tokens and turning relay off for now",
            lost.len()
        );
        if let Some(exp) = &self.model.exp {
            crate::exp::relay_cost(exp, lost.len());
        }
        self.refill(lost)?;
        self.run(&mut step)
    }

    fn salvage(&mut self) -> Result<usize, DecoderError> {
        let err = |err: crate::exp::ExpError| DecoderError::Layout(err.to_string());
        if !self.sequence.turns.is_empty() {
            // Card phải xong mọi lệnh của token hỏng trước khi ghi lại trạng thái.
            if let Some(gpu) = &mut self.runtime.gpu {
                gpu.next_turn(false).map_err(DecoderError::Layout)?;
            }
            let kept = self.run(|model, seq| {
                let (Some(exp), Some(state), Some(mark)) =
                    (&model.exp, &mut seq.exp, seq.turns.last())
                else {
                    return Ok(None);
                };
                if !exp.turn_back(state, mark).map_err(err)? {
                    return Ok(None);
                }
                seq.tokens_seen = mark.tokens() as u32;
                Ok(Some(mark.tokens()))
            })?;
            if let Some(kept) = kept {
                return Ok(kept);
            }
        }
        self.reset_with_cache(true)?;
        Ok(0)
    }

    fn refill(&mut self, tokens: &[u32]) -> Result<(), DecoderError> {
        const BATCH: usize = 4096;
        // Vài token nối tiếp thì đi từng token, như khi nối tiếp một hội thoại.
        let few = self.sequence.tokens_seen > 0 && tokens.len() <= STEP_MAX;
        if !few && self.sequence.tokens_seen > 0 {
            self.open_batch()?;
        }
        let mut batched = false;
        let mut at = 0;
        while at < tokens.len() {
            let take = (tokens.len() - at).min(BATCH);
            let part = &tokens[at..at + take];
            batched = !few && self.prefill_batch_inner(part, at + take == tokens.len())?;
            if !batched {
                for &token in part {
                    self.run(|model, seq| model.forward_token(seq, token).map(|_| ()))?;
                }
            }
            at += take;
        }
        if batched {
            self.prefill_warm()?;
        }
        Ok(())
    }
}
