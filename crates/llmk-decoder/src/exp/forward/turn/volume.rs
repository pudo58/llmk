//! Một chuỗi dài đã đọc cùng các mốc của nó, ở dạng ghi ra đĩa và dựng lại được (`decoder/books.rs`).

use super::super::super::long::LongState;
use super::*;

pub(crate) struct Volume {
    tokens: Vec<u32>,
    long: LongState,
    marks: Vec<TurnMark>,
}

/// Ghi các mảng nhỏ nối nhau, mỗi mảng kèm độ dài.
#[derive(Default)]
struct Pen(Vec<u8>);

impl Pen {
    fn number(&mut self, n: usize) {
        self.0.extend_from_slice(&(n as u64).to_le_bytes());
    }

    fn floats(&mut self, row: &[f32]) {
        self.number(row.len());
        self.0.extend(row.iter().flat_map(|v| v.to_le_bytes()));
    }

    fn rows(&mut self, rows: &[Vec<f32>]) {
        self.number(rows.len());
        rows.iter().for_each(|row| self.floats(row));
    }
}

/// Đọc lại những gì `Pen` ghi. File hỏng thì trả `None`, không cấp bộ nhớ theo số đọc được.
struct Eye<'a>(&'a [u8]);

impl Eye<'_> {
    fn number(&mut self) -> Option<usize> {
        let (head, rest) = self.0.split_first_chunk::<8>()?;
        self.0 = rest;
        usize::try_from(u64::from_le_bytes(*head)).ok()
    }

    fn words(&mut self) -> Option<&[[u8; 4]]> {
        let count = self.number()?;
        let (row, rest) = self.0.split_at_checked(count.checked_mul(4)?)?;
        self.0 = rest;
        Some(row.as_chunks::<4>().0)
    }

    fn floats(&mut self) -> Option<Vec<f32>> {
        Some(
            self.words()?
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        )
    }

    fn rows(&mut self) -> Option<Vec<Vec<f32>>> {
        let count = self.number()?;
        (count <= self.0.len()).then(|| (0..count).map(|_| self.floats()).collect())?
    }
}

impl Volume {
    /// Phần đầu của `seq` tới mốc cuối trong `marks`. `None` khi không phải chuỗi dài, hoặc trạng thái không có
    /// bản lưu lấy từ card.
    pub(crate) fn of(seq: &ExpSequence, marks: &[TurnMark]) -> Option<Self> {
        let last = marks.last()?;
        let saved = |mark: &TurnMark| matches!(mark.home, TurnHome::Card(_));
        if !marks.iter().all(saved) || last.state.loose.is_empty() {
            return None;
        }
        let mut long = seq.state.long.clone()?;
        long.truncate(last.tokens(), &last.state.loose, seq.state.compress);
        Some(Self {
            tokens: seq.state.tokens[..last.tokens()].to_vec(),
            long,
            marks: marks.to_vec(),
        })
    }

    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Số token đứng trước từng mốc, tăng dần.
    pub(crate) fn marks(&self) -> impl Iterator<Item = usize> {
        self.marks.iter().map(TurnMark::tokens)
    }

    /// Mọi thứ trừ các khối lớn của `pieces`.
    pub(crate) fn meta(&self) -> Vec<u8> {
        let mut pen = Pen::default();
        pen.number(self.tokens.len());
        pen.0
            .extend(self.tokens.iter().flat_map(|t| t.to_le_bytes()));
        pen.number(self.marks.len());
        for mark in &self.marks {
            pen.number(mark.tokens());
            pen.number(usize::from(mark.asked));
            pen.floats(&mark.trace);
            pen.rows(&mark.state.ple_hist);
            pen.rows(&mark.state.loose);
        }
        pen.0
    }

    /// Chuỗi trống có đúng cỡ của `meta`, để đọc các khối lớn vào `pieces_mut`. `payload` là số byte khối lớn
    /// file thật sự có: cỡ tính từ `meta` phải đúng bằng nó, nên bộ nhớ cấp ra không vượt cỡ file.
    pub(crate) fn blank(exp: &ExpModel, meta: &[u8], payload: u64) -> Option<Self> {
        let cfg = &exp.cfg;
        let state = ExpState::new(cfg);
        if state.compress == 0 {
            return None;
        }
        let recurrent = [&state.ssm_s, &state.ssm_conv]
            .map(|rows| rows.iter().map(|row| row.len() * 4).sum::<usize>());
        let slots = state.k_cache.len();
        let mut eye = Eye(meta);
        let tokens: Vec<u32> = eye
            .words()?
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        let count = eye.number()?;
        let mut marks = Vec::new();
        for _ in 0..count.min(TURN_MARKS) {
            let (at, asked) = (eye.number()?, eye.number()? != 0);
            let trace = eye.floats()?;
            let (ple_hist, loose) = (eye.rows()?, eye.rows()?);
            let fits = |rows: &[Vec<f32>], len: usize| rows.iter().all(|row| row.len() == len);
            let same = ple_hist.len() == state.ple_hist.len()
                && ple_hist
                    .iter()
                    .zip(&state.ple_hist)
                    .all(|(a, b)| a.len() == b.len());
            if !same || loose.len() != slots || !fits(&loose, at % state.compress * 128) {
                return None;
            }
            let home = recurrent.map(|bytes| vec![0u8; bytes]).to_vec();
            marks.push(TurnMark {
                state: StateMark::long(at, ple_hist, loose),
                home: TurnHome::Card(Arc::new(home)),
                kv: vec![0; slots],
                ssm: None,
                gdn_cpu: false,
                trace,
                asked,
            });
        }
        let last = marks.last()?;
        let sorted = marks.is_sorted_by(|a, b| a.tokens() < b.tokens());
        if !eye.0.is_empty() || !sorted || last.tokens() != tokens.len() {
            return None;
        }
        let long = LongState::disk_bytes(tokens.len(), state.compress, slots)?;
        let homes = marks.len().checked_mul(recurrent.iter().sum::<usize>())?;
        if long.checked_add(homes)? as u64 != payload {
            return None;
        }
        Some(Self {
            long: LongState::blank(tokens.len(), state.compress, &last.state.loose),
            tokens,
            marks,
        })
    }

    /// Các khối lớn theo thứ tự cố định, mỗi khối tối đa `PIECE` byte.
    pub(crate) fn pieces(&self) -> Vec<&[u8]> {
        let homes = self.marks.iter().flat_map(|mark| match &mark.home {
            TurnHome::Card(saved) => saved.iter().map(Vec::as_slice).collect(),
            TurnHome::Host => Vec::new(),
        });
        let all = homes.chain(self.long.raw());
        all.flat_map(|block| block.chunks(PIECE)).collect()
    }

    pub(crate) fn pieces_mut(&mut self) -> Vec<&mut [u8]> {
        let homes = self.marks.iter_mut().flat_map(|mark| match &mut mark.home {
            TurnHome::Card(saved) => Arc::make_mut(saved)
                .iter_mut()
                .map(Vec::as_mut_slice)
                .collect(),
            TurnHome::Host => Vec::new(),
        });
        let all = homes.chain(self.long.raw_mut());
        all.flat_map(|block| block.chunks_mut(PIECE)).collect()
    }

    /// Chuỗi và các mốc của nó. Phải `turn_back` về một mốc trước khi chạy.
    pub(crate) fn into_sequence(self, exp: &ExpModel) -> (ExpSequence, Vec<TurnMark>) {
        let mut seq = exp.sequence();
        seq.state.tokens = self.tokens;
        seq.state.long = Some(self.long);
        (seq, self.marks)
    }
}
