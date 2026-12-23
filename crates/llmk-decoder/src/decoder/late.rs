//! Dựng lại chuỗi khi CPU không kịp trả expert cho card trong một token tiếp sức.

use super::*;

/// Chạy một token của `GreedyDecoder`, tự phục hồi một lần.
pub(super) trait LateRetry {
    /// `step` chạy một lượt từ trạng thái hiện tại. Khi nó lỗi vì CPU trả lời chậm, nạp lại cả chuỗi trước lượt đó
    /// (không tiếp sức nữa) rồi chạy lại `step`. Lỗi khác trả nguyên.
    fn run_token<T>(
        &mut self,
        step: impl FnMut(&mut DecoderModel, &mut Sequence) -> Result<T, DecoderError>,
    ) -> Result<T, DecoderError>;

    /// Đặt lại chuỗi rồi nạp `tokens`.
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
        eprintln!(
            "llmk: CPU bị nghẽn hơn 1 giây (thiếu RAM hoặc quá tải), nạp lại {} token và tắt tiếp sức",
            tokens.len()
        );
        self.refill(&tokens)?;
        self.run(&mut step)
    }

    fn refill(&mut self, tokens: &[u32]) -> Result<(), DecoderError> {
        const BATCH: usize = 4096;
        self.reset_with_cache(true)?;
        let mut batched = false;
        let mut at = 0;
        while at < tokens.len() {
            let take = (tokens.len() - at).min(BATCH);
            let part = &tokens[at..at + take];
            batched = self.prefill_batch_inner(part, at + take == tokens.len())?;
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
