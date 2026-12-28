//! Kệ các cuộc chat không chạy: chuỗi nằm trong RAM, lấy lại thì chạy tiếp mà không phải đọc lại.
//!
//! Decoder chỉ có một chuỗi trên card. Cất một chuỗi là chép 66 MB trạng thái DeltaNet về RAM rồi đổi con trỏ;
//! K/V vốn có bản đầy đủ trong RAM nên lúc lấy lại chỉ việc chép lên.

use super::*;
use crate::exp::habit::OpenAnswer;
use crate::exp::{TurnMark, TurnSteps};
use llmk_consts::decoder::decode::{LONG_GAP, SHELF_BYTES, SHELF_COUNT, SHELF_DEAR, SHELF_SPARE};

pub(crate) struct Parked {
    seq: Sequence,
    /// Chỗ chạy tiếp. Lấy lại xong thì chuỗi ở đúng đây.
    here: TurnMark,
    open: OpenAnswer,
    used: u64,
}

#[derive(Default)]
pub(crate) struct Shelf {
    /// Cuộc chat đã trả lời xong.
    idle: Vec<Parked>,
    /// Câu trả lời đang viết dở, theo mã của `Talk`.
    live: Vec<(u64, Parked)>,
    clock: u64,
    /// Test đặt mức RAM trống, để kết quả không tuỳ máy đang trống bao nhiêu.
    #[cfg(test)]
    pub(crate) free_ram: Option<u64>,
}

/// Nối `prompt` vào một chuỗi thì giữ được bao nhiêu.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Fit {
    pub(super) kept: usize,
    /// Mốc phải lùi về. `None`: nối tiếp ngay ở cuối.
    pub(super) mark: Option<usize>,
    /// Lùi về mốc đó sẽ mất một câu hỏi đã trả lời đứng sau nó.
    pub(super) loses: bool,
}

/// `marks`: vị trí từng mốc, và mốc có phải cuối một câu hỏi không.
fn fit(fed: &[u32], marks: &[(usize, bool)], prompt: &[u32]) -> Fit {
    let same = fed.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    if same == fed.len() {
        return Fit {
            kept: same,
            ..Fit::default()
        };
    }
    let usable = marks.partition_point(|&(at, _)| at <= same);
    match usable.checked_sub(1) {
        Some(last) => Fit {
            kept: marks[last].0,
            mark: Some(last),
            loses: marks[usable..].iter().any(|&(_, asked)| asked),
        },
        None => Fit::default(),
    }
}

impl Sequence {
    fn fed(&self) -> &[u32] {
        self.exp.as_ref().map_or(&[], |seq| seq.tokens())
    }

    pub(super) fn fit(&self, prompt: &[u32]) -> Fit {
        let marks: Vec<_> = self.turns.iter().map(|m| (m.tokens(), m.asked)).collect();
        fit(self.fed(), &marks, prompt)
    }

    /// Có câu trả lời nên đáng cất.
    pub(super) fn answered(&self) -> bool {
        self.turns.iter().any(|mark| mark.asked)
    }
}

/// Mốc giữa đáng giữ khi cất: mất nó thì phải đọc lại nhiều. Mốc đầu là phần chung với cuộc chat khác, mốc
/// cuối để đọc lại câu trả lời, nên luôn giữ.
fn worth(at: &[usize]) -> Vec<bool> {
    (0..at.len())
        .map(|i| i == 0 || i + 1 == at.len() || at[i] - at[i - 1] >= LONG_GAP)
        .collect()
}

/// Cất tiếp `tokens` token, `age` lượt chưa dùng, thì lợi chừng nào.
fn value(tokens: usize, age: u64) -> u64 {
    tokens as u64 * 1000 / (age + 1)
}

impl Parked {
    /// Chuỗi vừa đọc từ đĩa, chạy tiếp từ mốc thứ `mark`.
    pub(super) fn from_disk(
        exp: ExpSequence,
        mut turns: Vec<TurnMark>,
        mark: usize,
    ) -> Option<Self> {
        turns.truncate(mark + 1);
        let here = turns.last()?.clone();
        Some(Self {
            seq: Sequence {
                tokens_seen: here.tokens() as u32,
                exp: Some(exp),
                turns,
                // Card chưa có expert nào cho nó.
                cold: true,
            },
            here,
            open: OpenAnswer::default(),
            used: 0,
        })
    }

    fn dear(&self) -> bool {
        self.seq.fed().len() >= SHELF_DEAR
    }

    fn bytes(&self) -> usize {
        let marks: usize = self.seq.turns.iter().map(TurnMark::bytes).sum();
        self.seq.exp.as_ref().map_or(0, |seq| seq.bytes()) + marks + self.here.bytes()
    }
}

impl Shelf {
    pub(crate) fn is_empty(&self) -> bool {
        self.idle.is_empty() && self.live.is_empty()
    }

    /// Bỏ các cuộc chat đã xong, kể cả cuộc tốn nhiều công đọc khi `all`. Trả số byte lấy lại được.
    pub(crate) fn clear(&mut self, all: bool) -> usize {
        self.idle
            .extract_if(.., |parked| all || !parked.dear())
            .map(|parked| parked.bytes())
            .sum()
    }

    pub(crate) fn hold(&mut self, talk: u64, parked: Parked) {
        self.live.push((talk, parked));
    }

    pub(crate) fn pick_up(&mut self, talk: u64) -> Option<Parked> {
        let at = self.live.iter().position(|&(id, _)| id == talk)?;
        Some(self.live.swap_remove(at).1)
    }

    /// RAM trống của máy.
    fn spare(&self) -> u64 {
        #[cfg(test)]
        if let Some(free) = self.free_ram {
            return free;
        }
        llmk_core::memory_status().map_or(u64::MAX, |ram| ram.available_bytes)
    }

    /// Cất một cuộc chat đã xong. Chật thì bỏ dần cuộc rẻ nhất: ngắn, hoặc lâu không dùng.
    pub(crate) fn keep(&mut self, mut parked: Parked) {
        if !parked.seq.answered() {
            return;
        }
        let turns = &mut parked.seq.turns;
        let at: Vec<usize> = turns.iter().map(TurnMark::tokens).collect();
        let mut keep = worth(&at).into_iter();
        turns.retain(|_| keep.next() == Some(true));
        self.clock += 1;
        parked.used = self.clock;
        self.idle.push(parked);
        let mut over = SHELF_SPARE.saturating_sub(self.spare()) as usize;
        loop {
            let held: usize = self.idle.iter().map(Parked::bytes).sum();
            let full = self.idle.len() > SHELF_COUNT || held > SHELF_BYTES;
            if !full && over == 0 {
                return;
            }
            let cost = |p: &Parked| value(p.seq.fed().len(), self.clock - p.used);
            let old = (0..self.idle.len())
                .filter(|&i| full || !self.idle[i].dear())
                .min_by_key(|&i| cost(&self.idle[i]));
            let Some(old) = old else {
                return;
            };
            over = over.saturating_sub(self.idle.swap_remove(old).bytes());
        }
    }

    /// Chuỗi giữ được nhiều `prompt` nhất, khi hơn `least` token. Chuỗi còn cần cho việc khác thì trả bản
    /// sao tới đúng chỗ nối.
    fn lift(&mut self, exp: &ExpModel, prompt: &[u32], least: usize) -> Option<Parked> {
        let idle = self.idle.iter().enumerate().map(|(i, p)| (i, false, p));
        let live = self.live.iter().enumerate().map(|(i, (_, p))| (i, true, p));
        let (i, live, fit) = idle
            .chain(live)
            .map(|(i, live, parked)| (i, live, parked.seq.fit(prompt)))
            .max_by_key(|(_, live, fit)| (fit.kept, !live))
            .filter(|(_, _, fit)| fit.kept > least)?;
        if live || fit.loses {
            let from = if live { &self.live[i].1 } else { &self.idle[i] };
            let here = fit.mark.map_or(&from.here, |at| &from.seq.turns[at]);
            return from
                .seq
                .copy(exp, here, fit.mark.map_or(usize::MAX, |at| at + 1));
        }
        let mut parked = self.idle.swap_remove(i);
        if let Some(at) = fit.mark {
            parked.seq.turns.truncate(at + 1);
            parked.here = parked.seq.turns[at].clone();
        }
        Some(parked)
    }
}

impl Sequence {
    /// Bản sao tới `here`, giữ `marks` mốc đầu.
    fn copy(&self, exp: &ExpModel, here: &TurnMark, marks: usize) -> Option<Parked> {
        let seq = exp.turn_copy(self.exp.as_ref()?, here);
        Some(Parked {
            seq: Sequence {
                tokens_seen: here.tokens() as u32,
                exp: Some(seq),
                turns: self.turns[..marks.min(self.turns.len())].to_vec(),
                cold: false,
            },
            here: here.clone(),
            open: OpenAnswer::default(),
            used: 0,
        })
    }
}

/// Đổi chuỗi đang nằm trong decoder.
pub(crate) trait Swap {
    /// Lấy chuỗi hiện tại ra. Sau đó phải `take` chuỗi khác hoặc đặt lại. `None`: chuỗi này không cất được,
    /// chưa đổi gì.
    fn park(&mut self) -> Result<Option<Parked>, DecoderError>;

    /// Đưa `parked` vào thay chuỗi hiện tại. `false`: không dùng được nữa, chuỗi đã đặt lại.
    fn take(&mut self, parked: Parked) -> Result<bool, DecoderError>;

    /// Tìm trên kệ chuỗi giữ được hơn `least` token của `prompt`.
    fn lift(&mut self, prompt: &[u32], least: usize) -> Option<Parked>;

    /// Bản sao của chuỗi hiện tại tới mốc thứ `mark`.
    fn copy_here(&self, mark: usize) -> Option<Parked>;

    /// Đưa tài liệu đã lưu trên đĩa vào thay chuỗi hiện tại, khi nó giúp `prompt` đỡ phải đọc nhiều.
    fn fetch(&mut self, books: &mut Books, prompt: &[u32]) -> Result<(), DecoderError>;

    /// Lưu chuỗi hiện tại xuống đĩa nếu đáng.
    fn store(&self, books: &mut Books);
}

impl Swap for GreedyDecoder {
    fn park(&mut self) -> Result<Option<Parked>, DecoderError> {
        let here = self.run(|model, seq| match (&model.exp, &seq.exp) {
            (Some(exp), Some(state)) => exp
                .turn_mark(state)
                .map_err(|err| DecoderError::Layout(err.to_string())),
            _ => Ok(None),
        })?;
        let Some(here) = here else {
            return Ok(None);
        };
        Ok(Some(Parked {
            seq: std::mem::replace(&mut self.sequence, self.model.sequence()),
            here,
            open: crate::exp::habit::pause_answer(),
            used: 0,
        }))
    }

    fn take(&mut self, parked: Parked) -> Result<bool, DecoderError> {
        let Parked {
            seq, here, open, ..
        } = parked;
        self.sequence = seq;
        let fine = self.run(|model, seq| {
            crate::gpu::forget_kv();
            let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) else {
                return Ok(false);
            };
            seq.tokens_seen = here.tokens() as u32;
            let back = exp
                .turn_back(state, &here)
                .map_err(|err| DecoderError::Layout(err.to_string()))?;
            here.spend();
            Ok(back)
        })?;
        if !fine {
            self.reset_with_cache(true)?;
            return Ok(false);
        }
        crate::exp::habit::resume_answer(open);
        if let Some(gpu) = &mut self.runtime.gpu {
            gpu.next_turn(false).map_err(DecoderError::Layout)?;
        }
        Ok(true)
    }

    fn lift(&mut self, prompt: &[u32], least: usize) -> Option<Parked> {
        self.shelf.lift(self.model.exp.as_ref()?, prompt, least)
    }

    fn copy_here(&self, mark: usize) -> Option<Parked> {
        let here = self.sequence.turns.get(mark)?;
        self.sequence.copy(self.model.exp.as_ref()?, here, mark + 1)
    }

    fn fetch(&mut self, books: &mut Books, prompt: &[u32]) -> Result<(), DecoderError> {
        let Some(exp) = &self.model.exp else {
            return Ok(());
        };
        let kept = self.sequence.tokens_seen as usize;
        if let Some(parked) = books.fetch(exp, prompt, kept) {
            self.take(parked)?;
        }
        Ok(())
    }

    fn store(&self, books: &mut Books) {
        if let Some(seq) = &self.sequence.exp {
            books.keep(seq, &self.sequence.turns);
        }
    }
}

#[cfg(test)]
mod tests;
