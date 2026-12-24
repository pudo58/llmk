//! Giữ hội thoại giữa hai yêu cầu: chỉ nạp phần mới của prompt.

use super::*;
use crate::exp::TurnSteps;
use llmk_consts::decoder::decode::TURN_MARKS;

pub(crate) trait Resume {
    /// Đưa chuỗi về phần đầu dài nhất của `prompt` còn giữ được, trả số token của phần đó. 0 là đã đặt
    /// lại chuỗi. Chuỗi hiện tại phải là của một lượt chạy xong không lỗi.
    ///
    /// Giữ được khi `prompt` nối tiếp mọi token đã nạp, hoặc nối tiếp một mốc của `mark_turn`. DeltaNet
    /// cộng dồn qua từng token nên không lùi về chỗ bất kỳ được.
    fn resume(&mut self, prompt: &[u32]) -> Result<usize, DecoderError>;

    /// Đặt mốc ở vị trí hiện tại. Quá `TURN_MARKS` mốc thì bỏ mốc ít đáng giữ nhất (`least_mark`).
    /// Model không lùi được thì không làm gì.
    fn mark_turn(&mut self) -> Result<(), DecoderError>;

    /// Vị trí của mốc cuối, 0 khi chưa có.
    fn last_mark(&self) -> usize;

    /// Gọi trước lô prefill nối tiếp chuỗi: trả card về sức chứa của prefill.
    fn open_batch(&mut self) -> Result<(), DecoderError>;

    /// Xem `Sequence::cold`.
    fn cold(&mut self) -> &mut bool;

    /// Lúc rảnh: chép sẵn lên card expert mà thói quen (`exp/habit.rs`) đoán là câu trả lời sẽ dùng. Không
    /// đoán được thì không làm gì.
    fn warm_ahead(&mut self) -> Result<(), DecoderError>;
}

/// Mốc mà mất đi thì phải đọc lại ít token nhất từ mốc đứng trước nó. Không bao giờ là mốc cuối.
fn least_mark(at: &[usize]) -> usize {
    let gap = |i: usize| at[i] - if i == 0 { 0 } else { at[i - 1] };
    (0..at.len().saturating_sub(1))
        .min_by_key(|&i| gap(i))
        .unwrap_or(0)
}

impl Resume for GreedyDecoder {
    fn resume(&mut self, prompt: &[u32]) -> Result<usize, DecoderError> {
        let layout = |err: crate::exp::ExpError| DecoderError::Layout(err.to_string());
        let mut back = false;
        // Chế độ tất định đòi kết quả không phụ thuộc các lượt trước.
        let kept = if llmk_env::DETERMINISTIC.on() {
            0
        } else {
            self.run(|model, seq| {
                let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) else {
                    return Ok(0);
                };
                let fed = state.tokens();
                let same = fed.iter().zip(prompt).take_while(|(a, b)| a == b).count();
                if same == fed.len() {
                    return Ok(same);
                }
                let usable = seq.turns.partition_point(|mark| mark.tokens() <= same);
                seq.turns.truncate(usable);
                let Some(mark) = seq.turns.last() else {
                    return Ok(0);
                };
                if !exp.turn_back(state, mark).map_err(layout)? {
                    return Ok(0);
                }
                back = true;
                seq.tokens_seen = mark.tokens() as u32;
                Ok(mark.tokens())
            })?
        };
        if kept == 0 {
            self.reset_with_cache(true)?;
        } else if back && let Some(gpu) = &mut self.runtime.gpu {
            gpu.next_turn(false).map_err(DecoderError::Layout)?;
        }
        Ok(kept)
    }

    fn mark_turn(&mut self) -> Result<(), DecoderError> {
        self.run(|model, seq| {
            let (Some(exp), Some(state)) = (&model.exp, &seq.exp) else {
                return Ok(());
            };
            let at = state.tokens().len();
            if at == 0 || seq.turns.last().is_some_and(|mark| mark.tokens() == at) {
                return Ok(());
            }
            let mark = exp
                .turn_mark(state)
                .map_err(|err| DecoderError::Layout(err.to_string()))?;
            seq.turns.extend(mark);
            if seq.turns.len() > TURN_MARKS {
                let at: Vec<usize> = seq.turns.iter().map(|mark| mark.tokens()).collect();
                seq.turns.remove(least_mark(&at));
            }
            Ok(())
        })
    }

    fn last_mark(&self) -> usize {
        self.sequence.turns.last().map_or(0, |mark| mark.tokens())
    }

    fn open_batch(&mut self) -> Result<(), DecoderError> {
        match &mut self.runtime.gpu {
            Some(gpu) => gpu.next_turn(true).map_err(DecoderError::Layout),
            None => Ok(()),
        }
    }

    fn cold(&mut self) -> &mut bool {
        &mut self.sequence.cold
    }

    fn warm_ahead(&mut self) -> Result<(), DecoderError> {
        self.run(|model, seq| {
            if let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) {
                exp.prefill_warm(state, &mut model.session, true)
                    .map_err(|err| DecoderError::Layout(err.to_string()))?;
            }
            Ok(())
        })
    }
}

#[test]
fn the_cheapest_mark_goes_first() {
    assert_eq!(least_mark(&[170, 3000, 3040, 3050]), 2);
    assert_eq!(least_mark(&[40, 3000, 3300]), 0);
    // Mốc cuối vừa đặt nên không bỏ.
    assert_eq!(least_mark(&[500, 501]), 0);
}
