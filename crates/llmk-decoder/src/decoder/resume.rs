//! Giữ hội thoại giữa hai yêu cầu: chỉ nạp phần mới của prompt.

use super::shelf::{Fit, Swap};
use super::*;
use crate::exp::{LongSteps, TurnSteps};
use llmk_consts::decoder::decode::TURN_MARKS;

pub(crate) trait Resume {
    /// Đưa vào decoder chuỗi giữ được phần đầu dài nhất của `prompt`, trả số token của phần đó. 0 là đã
    /// đặt lại chuỗi. Tìm trong chuỗi hiện tại (khi `whole`: nó là của một lượt chạy xong không lỗi) và trên
    /// kệ. Chuỗi hiện tại không dùng tới, hoặc dùng tiếp sẽ mất câu trả lời cũ, thì được cất lên kệ.
    ///
    /// Giữ được khi `prompt` nối tiếp mọi token đã nạp, hoặc nối tiếp một mốc của `mark_turn`. DeltaNet
    /// cộng dồn qua từng token nên không lùi về chỗ bất kỳ được.
    fn resume(&mut self, prompt: &[u32], whole: bool) -> Result<usize, DecoderError>;

    /// Đặt mốc ở vị trí hiện tại, `asked` khi đây là cuối một câu hỏi. Quá `TURN_MARKS` mốc thì bỏ mốc ít
    /// đáng giữ nhất (`least_mark`). Model không lùi được thì không làm gì.
    fn mark_turn(&mut self, asked: bool) -> Result<(), DecoderError>;

    /// Vị trí của mốc cuối, 0 khi chưa có.
    fn last_mark(&self) -> usize;

    /// Gọi trước lô prefill nối tiếp chuỗi: trả card về sức chứa của prefill.
    fn open_batch(&mut self) -> Result<(), DecoderError>;

    /// Xem `LongSteps::plan_read`.
    fn plan_read(&mut self, total: usize) -> Option<usize>;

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
    fn resume(&mut self, prompt: &[u32], whole: bool) -> Result<usize, DecoderError> {
        // Chế độ tất định đòi kết quả không phụ thuộc các lượt trước.
        if llmk_env::DETERMINISTIC.on() {
            self.reset_with_cache(true)?;
            return Ok(0);
        }
        let here = if whole {
            self.sequence.fit(prompt)
        } else {
            Fit::default()
        };
        let next = match self.lift(prompt, here.kept) {
            None if here.loses => here.mark.and_then(|at| self.copy_here(at)),
            next => next,
        };
        if whole
            && self.sequence.answered()
            && (next.is_some() || here.kept == 0)
            && let Some(old) = self.park()?
        {
            self.shelf.keep(old);
        }
        if let Some(next) = next {
            self.take(next)?;
            return Ok(self.sequence.tokens_seen as usize);
        }
        if here.kept == 0 {
            self.reset_with_cache(true)?;
            return Ok(0);
        }
        let Some(at) = here.mark else {
            return Ok(here.kept);
        };
        let back = self.run(|model, seq| {
            seq.turns.truncate(at + 1);
            let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) else {
                return Ok(false);
            };
            seq.tokens_seen = here.kept as u32;
            exp.turn_back(state, &seq.turns[at])
                .map_err(|err| DecoderError::Layout(err.to_string()))
        })?;
        if !back {
            self.reset_with_cache(true)?;
            return Ok(0);
        }
        if let Some(gpu) = &mut self.runtime.gpu {
            gpu.next_turn(false).map_err(DecoderError::Layout)?;
        }
        Ok(here.kept)
    }

    fn mark_turn(&mut self, asked: bool) -> Result<(), DecoderError> {
        self.run(|model, seq| {
            let (Some(exp), Some(state)) = (&model.exp, &seq.exp) else {
                return Ok(());
            };
            let at = state.tokens().len();
            if at == 0 {
                return Ok(());
            }
            if let Some(mark) = seq.turns.last_mut().filter(|mark| mark.tokens() == at) {
                mark.asked |= asked;
                return Ok(());
            }
            let mark = exp
                .turn_mark(state)
                .map_err(|err| DecoderError::Layout(err.to_string()))?;
            if let Some(mut mark) = mark {
                mark.asked = asked;
                seq.turns.push(mark);
            }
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

    fn plan_read(&mut self, total: usize) -> Option<usize> {
        self.run(|model, seq| {
            let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) else {
                return Ok(None);
            };
            Ok(exp.plan_read(state, total))
        })
        .ok()?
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
