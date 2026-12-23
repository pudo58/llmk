//! Giữ hội thoại giữa hai yêu cầu: chỉ nạp phần mới của prompt.

use super::*;
use crate::exp::TurnSteps;

pub(crate) trait Resume {
    /// Đưa chuỗi về phần đầu dài nhất của `prompt` còn giữ được, trả số token của phần đó. 0 là đã đặt
    /// lại chuỗi. Chuỗi hiện tại phải là của một lượt chạy xong không lỗi.
    ///
    /// Hai trường hợp giữ được: `prompt` nối tiếp mọi token đã nạp, hoặc nối tiếp mốc của
    /// `mark_turn`. DeltaNet cộng dồn qua từng token nên không lùi về chỗ bất kỳ được.
    fn resume(&mut self, prompt: &[u32]) -> Result<usize, DecoderError>;

    /// Đặt mốc ở vị trí hiện tại, thay mốc cũ. Model hay card không lưu được thì chỉ bỏ mốc cũ.
    fn mark_turn(&mut self) -> Result<(), DecoderError>;
}

impl Resume for GreedyDecoder {
    fn resume(&mut self, prompt: &[u32]) -> Result<usize, DecoderError> {
        let layout = |err: crate::exp::ExpError| DecoderError::Layout(err.to_string());
        // Chế độ tất định đòi kết quả không phụ thuộc các lượt trước.
        let kept = if llmk_env::DETERMINISTIC.on() {
            0
        } else {
            self.run(|model, seq| {
                let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) else {
                    return Ok(0);
                };
                let fed = state.tokens();
                if prompt.starts_with(fed) {
                    return Ok(fed.len());
                }
                let Some(mark) = &seq.turn else {
                    return Ok(0);
                };
                let at = mark.tokens();
                if !fed.get(..at).is_some_and(|head| prompt.starts_with(head))
                    || !exp.turn_back(state, mark).map_err(layout)?
                {
                    return Ok(0);
                }
                seq.tokens_seen = at as u32;
                Ok(at)
            })?
        };
        if kept == 0 {
            self.reset_with_cache(true)?;
        } else if prompt.len() - kept > 1
            && let Some(gpu) = &mut self.runtime.gpu
        {
            gpu.next_turn().map_err(DecoderError::Layout)?;
        }
        Ok(kept)
    }

    fn mark_turn(&mut self) -> Result<(), DecoderError> {
        self.run(|model, seq| {
            seq.turn = match (&model.exp, &seq.exp) {
                (Some(exp), Some(state)) => exp
                    .turn_mark(state)
                    .map_err(|err| DecoderError::Layout(err.to_string()))?,
                _ => None,
            };
            Ok(())
        })
    }
}
