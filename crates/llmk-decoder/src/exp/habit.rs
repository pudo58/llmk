//! Nhớ mỗi loại câu hỏi hay dùng expert nào, để câu hỏi tương tự về sau có sẵn chúng trên card.
//!
//! Mỗi câu trả lời để lại một `Note`: dấu vết router ở cuối câu hỏi, và số lần từng expert được chọn khi trả
//! lời. Câu hỏi mới được so dấu vết với các note cũ; expert của những note giống nhất được xếp cùng expert
//! của chính câu hỏi thành thứ tự làm nóng card (`Habit::rank`). Chỉ đổi expert nằm ở đâu, không đổi phép
//! chọn của router.

use std::cell::RefCell;

use llmk_consts::decoder::exp::habit::{
    ANSWER_MIN, FADE, FADE_SLOW, LATELY, MAGIC, NEAR, NOTES, OWN_MIN, SAME_ANSWER, SAME_ASK, SHARP,
    SURE, TRUST,
};
use llmk_core::ExpertKey;

struct Note {
    /// Lần cuối note được dùng hoặc sửa, theo `Habit::clock`.
    used: u64,
    ask: Vec<u8>,
    answer: Vec<u8>,
}

pub(crate) struct Habit {
    layers: usize,
    experts: usize,
    notes: Vec<Note>,
    clock: u64,
    /// Số lần chọn gần đây, mỗi token mờ đi một phần `FADE`. Giá trị thật là `recent / gain`.
    recent: Vec<f32>,
    gain: f32,
    /// Như `recent` nhưng mờ chậm hơn và không lùi theo hội thoại: gần đúng với những gì card đang giữ.
    lately: Vec<f32>,
    lately_gain: f32,
    /// Dấu vết của câu hỏi đang trả lời, và số lần chọn từ lúc bắt đầu trả lời.
    open: Option<(Vec<u8>, Vec<u32>)>,
}

/// `ln(1 + n)` của số đếm nhân độ hiếm của expert: expert câu nào cũng dùng gần như không tính.
fn spread(counts: &[u8], rare: &[f32]) -> Vec<f32> {
    let logs: Vec<f32> = (0..=u8::MAX).map(|n| f32::from(n).ln_1p()).collect();
    counts
        .iter()
        .zip(rare)
        .map(|(&n, rare)| logs[n as usize] * rare)
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt().max(1e-9)
}

/// Làm mờ mọi số đếm đi `keep` mũ `n`, bằng cách cho số đếm mới nặng hơn.
fn fade(counts: &mut [f32], gain: &mut f32, keep: f32, n: usize) {
    *gain /= keep.powi(n.min(1 << 10) as i32);
    if *gain > 1e18 {
        for value in counts {
            *value /= *gain;
        }
        *gain = 1.0;
    }
}

fn total(counts: &[u8]) -> f32 {
    counts.iter().map(|&n| f32::from(n)).sum::<f32>().max(1.0)
}

/// Về `u8`, thu nhỏ khi số lớn nhất không vừa.
fn pack(counts: &[u32]) -> Vec<u8> {
    let top = counts.iter().copied().max().unwrap_or(0).max(255);
    counts
        .iter()
        .map(|&n| (u64::from(n) * 255 / u64::from(top)) as u8)
        .collect()
}

impl Habit {
    pub(crate) fn new(layers: usize, experts: usize) -> Self {
        Self {
            layers,
            experts,
            notes: Vec::new(),
            clock: 0,
            recent: vec![0.0; layers * experts],
            gain: 1.0,
            lately: vec![0.0; layers * experts],
            lately_gain: 1.0,
            open: None,
        }
    }

    /// `n` token vừa trôi qua.
    fn pass(&mut self, n: usize) {
        fade(&mut self.recent, &mut self.gain, FADE, n);
        fade(&mut self.lately, &mut self.lately_gain, FADE_SLOW, n);
    }

    /// Router của một token ở `layer`.
    fn step(&mut self, layer: usize, ids: &[u32]) {
        if layer == 0 {
            self.pass(1);
        }
        for &id in ids {
            let at = layer * self.experts + id as usize;
            if let Some(slot) = self.recent.get_mut(at) {
                *slot += self.gain;
                self.lately[at] += self.lately_gain;
                if let Some((_, answer)) = &mut self.open {
                    answer[at] += 1;
                }
            }
        }
    }

    /// Số lần chọn của `n` token cuối một lô prefill.
    fn batch(&mut self, n: usize, counts: impl Iterator<Item = (ExpertKey, u32)>) {
        self.pass(n);
        for (key, count) in counts {
            let at = key.layer as usize * self.experts + key.expert as usize;
            if let Some(slot) = self.recent.get_mut(at) {
                *slot += self.gain * count as f32;
                self.lately[at] += self.lately_gain * count as f32;
            }
        }
    }

    fn trace(&self) -> Vec<u8> {
        self.recent
            .iter()
            .map(|value| (value / self.gain).round().min(255.0) as u8)
            .collect()
    }

    /// Độ giống của `ask` với từng note, 0 tới 1.
    fn scores(&self, ask: &[u8]) -> Vec<f32> {
        // Đếm cả câu đang hỏi: expert mà mọi câu đều dùng vì chung mẫu chat phải gần như không tính, kể cả khi
        // mới có một note.
        let mut seen = vec![0u32; ask.len()];
        for counts in self.notes.iter().map(|note| &note.ask[..]).chain([ask]) {
            for (slot, &n) in seen.iter_mut().zip(counts) {
                *slot += u32::from(n > 0);
            }
        }
        let all = self.notes.len() as f32 + 1.0;
        let rare: Vec<f32> = seen
            .iter()
            .map(|&n| (all / (n as f32).max(1.0)).ln() + 0.05)
            .collect();
        let ask = spread(ask, &rare);
        self.notes
            .iter()
            .map(|note| cosine(&ask, &spread(&note.ask, &rare)))
            .collect()
    }

    /// Expert nên có trên card cho câu trả lời kế, nguội trước nóng sau. `None` khi không note nào giống từ
    /// `least` trở lên.
    fn rank(&mut self, least: f32) -> Option<Vec<ExpertKey>> {
        let ask = self.trace();
        let scores = self.scores(&ask);
        let mut near: Vec<usize> = (0..scores.len()).collect();
        near.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        near.truncate(NEAR);
        let best = scores[*near.first()?];
        if best < least {
            return None;
        }
        // Càng giống câu cũ thì càng tin expert của câu trả lời cũ.
        let own = (1.0 - TRUST * best).clamp(OWN_MIN, 1.0);
        let weights: Vec<f32> = near
            .iter()
            .map(|&i| ((scores[i] - best) * SHARP).exp())
            .collect();
        let sum: f32 = weights.iter().sum();
        // Phần vừa dùng ở câu trước: câu kế hay cùng chủ đề, và chúng đang nằm sẵn trên card.
        let lately = self.lately.iter().sum::<f32>().max(1e-9);
        let share = own / total(&ask);
        let mut heat: Vec<f32> = ask.iter().map(|&n| f32::from(n) * share).collect();
        for (&i, weight) in near.iter().zip(&weights) {
            let note = &self.notes[i];
            let share = (1.0 - own) * (1.0 - LATELY) * weight / sum / total(&note.answer);
            for (slot, &n) in heat.iter_mut().zip(&note.answer) {
                *slot += share * f32::from(n);
            }
        }
        for (slot, value) in heat.iter_mut().zip(&self.lately) {
            *slot += (1.0 - own) * LATELY * value / lately;
        }
        let mut order: Vec<usize> = (0..heat.len()).filter(|&i| heat[i] > 0.0).collect();
        order.sort_by(|&a, &b| heat[a].total_cmp(&heat[b]));
        self.clock += 1;
        self.notes[near[0]].used = self.clock;
        let key = |at: usize| ExpertKey {
            layer: (at / self.experts) as u32,
            expert: (at % self.experts) as u32,
        };
        Some(order.into_iter().map(key).collect())
    }

    /// Kết câu trả lời `tokens` token. `true` khi có điều mới để lưu.
    fn learn(&mut self, tokens: u32) -> bool {
        let Some((ask, answer)) = self.open.take() else {
            return false;
        };
        if tokens < ANSWER_MIN {
            return false;
        }
        let answer = pack(&answer);
        let scores = self.scores(&ask);
        self.clock += 1;
        // Mới có vài note thì chưa biết expert nào hiếm nên câu hỏi nào cũng giống nhau: phải xét cả câu
        // trả lời.
        let flat = vec![1.0; answer.len()];
        let mine = spread(&answer, &flat);
        let same = (0..scores.len())
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .filter(|&i| scores[i] > SAME_ASK)
            .filter(|&i| cosine(&mine, &spread(&self.notes[i].answer, &flat)) > SAME_ANSWER);
        if let Some(i) = same {
            let blend = |old: &mut [u8], new: &[u8]| {
                for (old, new) in old.iter_mut().zip(new) {
                    *old = (u16::from(*old) + u16::from(*new)).div_ceil(2) as u8;
                }
            };
            let note = &mut self.notes[i];
            blend(&mut note.ask, &ask);
            blend(&mut note.answer, &answer);
            note.used = self.clock;
            return true;
        }
        if self.notes.len() >= NOTES
            && let Some(old) = (0..self.notes.len()).min_by_key(|&i| self.notes[i].used)
        {
            self.notes.swap_remove(old);
        }
        self.notes.push(Note {
            used: self.clock,
            ask,
            answer,
        });
        true
    }

    /// Nội dung file: chỉ có số đếm, không có chữ nào của hội thoại.
    fn encode(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        for n in [self.layers, self.experts, self.notes.len()] {
            out.extend((n as u32).to_le_bytes());
        }
        for note in &self.notes {
            out.extend(note.used.to_le_bytes());
            out.extend(&note.ask);
            out.extend(&note.answer);
        }
        out
    }

    /// Nhận file của `encode`. `false`: file hỏng hoặc của model khác cỡ, chưa đổi gì.
    fn decode(&mut self, file: &[u8]) -> bool {
        let Some((head, notes)) = file
            .strip_prefix(MAGIC)
            .and_then(|rest| rest.split_first_chunk::<12>())
        else {
            return false;
        };
        let number = |at: usize| {
            u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]) as usize
        };
        let size = self.recent.len();
        let row = 8 + 2 * size;
        if [number(0), number(4)] != [self.layers, self.experts]
            || number(8) > NOTES
            || notes.len() != number(8) * row
        {
            return false;
        }
        self.notes = notes
            .chunks_exact(row)
            .filter_map(|row| {
                let (used, counts) = row.split_first_chunk::<8>()?;
                let (ask, answer) = counts.split_at(size);
                Some(Note {
                    used: u64::from_le_bytes(*used),
                    ask: ask.to_vec(),
                    answer: answer.to_vec(),
                })
            })
            .collect();
        self.clock = self.notes.iter().map(|note| note.used).max().unwrap_or(0);
        true
    }
}

/// Xem `pause_answer`.
#[derive(Default)]
pub(crate) struct OpenAnswer(Option<(Vec<u8>, Vec<u32>)>);

thread_local! {
    /// Router, prefill và vòng sinh token đều chạy trên luồng giữ model.
    static HABIT: RefCell<Option<Habit>> = const { RefCell::new(None) };
}

fn with<T>(run: impl FnOnce(&mut Habit) -> T) -> Option<T> {
    HABIT.with_borrow_mut(|slot| slot.as_mut().map(run))
}

/// Bắt đầu nhớ, với những gì đã lưu trong `file`. `false` khi `file` không dùng được.
pub(crate) fn begin(layers: usize, experts: usize, file: Option<&[u8]>) -> bool {
    let mut habit = Habit::new(layers, experts);
    let fine = file.is_none_or(|file| habit.decode(file));
    HABIT.replace(Some(habit));
    fine
}

pub(crate) fn end() {
    HABIT.replace(None);
}

pub(crate) fn step(layer: usize, ids: &[u32]) {
    with(|habit| habit.step(layer, ids));
}

pub(crate) fn batch(n: usize, counts: impl Iterator<Item = (ExpertKey, u32)>) {
    with(|habit| habit.batch(n, counts));
}

/// `sure`: chỉ đoán khi chắc là cùng loại câu hỏi. Đoán sai lúc đó sẽ đẩy mất expert của câu trước, mà câu
/// trước thường gần chủ đề hơn.
pub(crate) fn rank(sure: bool) -> Option<Vec<ExpertKey>> {
    with(|habit| habit.rank(if sure { SURE } else { 0.0 })).flatten()
}

/// Dấu vết hiện tại, để `restore` khi chuỗi lùi về đây. Rỗng khi không nhớ gì.
pub(crate) fn save() -> Vec<f32> {
    let value = |habit: &mut Habit| habit.recent.iter().map(|v| v / habit.gain).collect();
    with(value).unwrap_or_default()
}

/// Chuỗi vừa lùi về lúc `save` trả `trace`, hoặc vừa đặt lại (`trace` rỗng): quên những gì ở sau.
pub(crate) fn restore(trace: &[f32]) {
    with(|habit| {
        habit.gain = 1.0;
        habit.open = None;
        habit.recent.fill(0.0);
        for (slot, value) in habit.recent.iter_mut().zip(trace) {
            *slot = *value;
        }
    });
}

/// Đọc xong câu hỏi, bắt đầu trả lời.
pub(crate) fn ask() {
    with(|habit| habit.open = Some((habit.trace(), vec![0; habit.recent.len()])));
}

/// Lấy ra phần đang đếm của câu trả lời dở, để `resume_answer` khi chuỗi của nó chạy tiếp.
pub(crate) fn pause_answer() -> OpenAnswer {
    OpenAnswer(with(|habit| habit.open.take()).flatten())
}

pub(crate) fn resume_answer(open: OpenAnswer) {
    with(|habit| habit.open = open.0);
}

/// Trả lời xong `tokens` token. Trả nội dung file cần lưu khi học được điều mới.
pub(crate) fn answered(tokens: u32) -> Option<Vec<u8>> {
    with(|habit| habit.learn(tokens).then(|| habit.encode())).flatten()
}

#[cfg(test)]
mod tests;
