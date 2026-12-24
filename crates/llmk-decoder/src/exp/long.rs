//! Chuỗi rất dài: K/V ở 8 bit trong RAM, card chỉ giữ phần đang dùng.
//!
//! Mỗi token chỉ nhìn 2.048 vị trí do indexer chọn. Khi đọc theo lô, cả lô cộng lại nhìn gần hết chuỗi, nên
//! K/V của lớp đang chạy được bung lên một vùng tạm rồi nhường chỗ cho lớp kế. Khi viết, token kế nhìn gần như
//! cùng chỗ với các token trước, nên mỗi lớp chỉ cần một vùng nhỏ (`Pool`) và chép thêm phần thiếu.
//!
//! Hội thoại từ `LONG_MIN` token trở xuống không đi qua đây.

use std::sync::Arc;

use llmk_consts::decoder::exp::long::{BLOCK, KV_HEADS, KV_ROW, NONE, POOL, RING};

mod card;
mod disk;
mod index;
pub(crate) use index::Index8;

/// Các hàng `W` phần tử, cấp từng khối nên dài thêm không phải chép lại phần cũ. Bản sao dùng chung khối.
#[derive(Clone)]
pub(crate) struct Rows<T, const W: usize> {
    blocks: Vec<Arc<Vec<T>>>,
    len: usize,
}

impl<T, const W: usize> Default for Rows<T, W> {
    fn default() -> Self {
        Self {
            blocks: Vec::new(),
            len: 0,
        }
    }
}

impl<T: Copy + Default, const W: usize> Rows<T, W> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn row(&self, at: usize) -> &[T] {
        assert!(at < self.len, "hàng {at} ngoài {}", self.len);
        &self.blocks[at / BLOCK][at % BLOCK * W..][..W]
    }

    pub(crate) fn row_mut(&mut self, at: usize) -> &mut [T] {
        assert!(at < self.len, "hàng {at} ngoài {}", self.len);
        &mut Arc::make_mut(&mut self.blocks[at / BLOCK])[at % BLOCK * W..][..W]
    }

    /// Dài thêm tới `len` hàng. Hàng mới có nội dung bất kỳ.
    pub(crate) fn grow(&mut self, len: usize) {
        self.blocks
            .resize_with(len.div_ceil(BLOCK).max(self.blocks.len()), || {
                Arc::new(vec![T::default(); BLOCK * W])
            });
        self.len = self.len.max(len);
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
        self.blocks.truncate(self.len.div_ceil(BLOCK));
    }

    pub(crate) fn bytes(&self) -> usize {
        self.blocks.len() * BLOCK * W * size_of::<T>()
    }
}

/// K/V và khoá indexer của một lớp attention.
#[derive(Clone, Default)]
pub(crate) struct LongSlot {
    kv: Rows<i8, KV_ROW>,
    scale: Rows<f32, KV_HEADS>,
    pub(crate) index: Index8,
    /// Khoá thô của các vị trí sau khối cuối đã đủ, 128 số mỗi vị trí.
    pub(crate) raw: Vec<f32>,
}

/// Một hàng K/V về 8 bit, mỗi head một hệ số. Trả hệ số của từng head.
fn pack(row: &[f32], out: &mut [i8]) -> [f32; KV_HEADS] {
    let mut scale = [0f32; KV_HEADS];
    let heads = row.as_chunks::<256>().0.iter();
    for ((scale, head), out) in scale
        .iter_mut()
        .zip(heads)
        .zip(out.as_chunks_mut::<256>().0)
    {
        let top = head.iter().fold(0f32, |m, v| m.max(v.abs()));
        let inv = if top > 0.0 { 127.0 / top } else { 0.0 };
        for (o, v) in out.iter_mut().zip(head) {
            *o = (v * inv).round_ties_even() as i8;
        }
        *scale = top / 127.0;
    }
    scale
}

impl LongSlot {
    pub(crate) fn len(&self) -> usize {
        self.kv.len()
    }

    /// Nối K và V (512 số mỗi hàng) của các vị trí mới.
    pub(crate) fn push(&mut self, k: &[f32], v: &[f32]) {
        let base = self.kv.len();
        let rows = k.len() / 512;
        self.kv.grow(base + rows);
        self.scale.grow(base + rows);
        for (i, (k, v)) in k
            .as_chunks::<512>()
            .0
            .iter()
            .zip(v.as_chunks::<512>().0)
            .enumerate()
        {
            let (left, right) = self.kv.row_mut(base + i).split_at_mut(512);
            let mut scale = pack(k, left);
            let of_v = pack(v, right);
            scale[2..].copy_from_slice(&of_v[..2]);
            self.scale.row_mut(base + i).copy_from_slice(&scale);
        }
    }

    pub(crate) fn row(&self, at: usize) -> (&[i8], &[f32]) {
        (self.kv.row(at), self.scale.row(at))
    }

    /// K rồi V của một vị trí, về lại số thực.
    #[cfg(test)]
    pub(crate) fn unpack(&self, at: usize, out: &mut [f32]) {
        let (row, scale) = self.row(at);
        for ((out, row), scale) in out
            .as_chunks_mut::<256>()
            .0
            .iter_mut()
            .zip(row.as_chunks::<256>().0)
            .zip(scale)
        {
            for (o, v) in out.iter_mut().zip(row) {
                *o = f32::from(*v) * scale;
            }
        }
    }

    fn truncate(&mut self, len: usize, raw: &[f32], compress: usize) {
        self.kv.truncate(len);
        self.scale.truncate(len);
        self.index.truncate(len / compress);
        self.raw.clear();
        self.raw.extend_from_slice(raw);
    }

    fn bytes(&self) -> usize {
        self.kv.bytes() + self.scale.bytes() + self.index.bytes()
    }
}

/// Hàng nào của lớp đang ở đâu trong vùng trên card. Phần đầu là vòng cho token vừa viết: mọi lớp dùng cùng
/// một ô nên lệnh của các lớp giống nhau. Phần sau chép lên khi cần, đầy thì bỏ hàng lâu không ai nhìn.
#[derive(Clone, Default)]
pub(crate) struct Pool {
    /// Ô của từng vị trí, `NONE` khi không có trên card.
    slot: Vec<u16>,
    held: Vec<u32>,
    /// Lần cuối ô được nhìn, và còn được tha một vòng quét không.
    seen: Vec<u32>,
    warm: Vec<bool>,
    hand: usize,
    clock: u32,
}

impl Pool {
    fn set(&mut self, slot: usize, pos: u32) {
        if self.held.is_empty() {
            self.held = vec![u32::MAX; POOL];
            self.seen = vec![0; POOL];
            self.warm = vec![false; POOL];
        }
        let old = std::mem::replace(&mut self.held[slot], pos);
        if let Some(at) = self.slot.get_mut(old as usize) {
            *at = NONE;
        }
        if self.slot.len() <= pos as usize {
            self.slot.resize(pos as usize + 1, NONE);
        }
        self.slot[pos as usize] = slot as u16;
        self.seen[slot] = self.clock;
    }

    /// Ô mà card sẽ ghi K/V của token ở vị trí `pos`.
    pub(crate) fn put(&mut self, pos: usize) -> usize {
        let slot = pos % RING;
        self.set(slot, pos as u32);
        slot
    }

    /// Hàng `pos` do card tự ghi ở token trước: chép đè bản 8 bit, để kết quả không tuỳ hàng nào còn trên card.
    pub(crate) fn settle(&self, pos: usize, missing: &mut Vec<(u32, u32)>) {
        let slot = self.slot.get(pos).copied().unwrap_or(NONE);
        if usize::from(slot) < RING {
            missing.push((pos as u32, u32::from(slot)));
        }
    }

    /// Ô của từng vị trí trong `picks`, cùng thứ tự. Vị trí chưa có trên card được cấp ô và ghi vào
    /// `missing` là (vị trí, ô).
    pub(crate) fn place(&mut self, picks: &[u32], missing: &mut Vec<(u32, u32)>) -> Vec<u32> {
        self.clock += 1;
        let mut out = vec![0; picks.len()];
        for (out, &pos) in out.iter_mut().zip(picks) {
            let slot = self.slot.get(pos as usize).copied().unwrap_or(NONE);
            if slot != NONE {
                self.seen[slot as usize] = self.clock;
                self.warm[slot as usize] = true;
                *out = u32::from(slot);
            } else {
                *out = u32::MAX;
            }
        }
        for (out, &pos) in out
            .iter_mut()
            .zip(picks)
            .filter(|(out, _)| **out == u32::MAX)
        {
            let slot = self.free();
            self.set(slot, pos);
            missing.push((pos, slot as u32));
            *out = slot as u32;
        }
        out
    }

    /// Ô lâu không ai nhìn. Vùng chứa gấp bốn lần số vị trí một token cần nên luôn có.
    fn free(&mut self) -> usize {
        loop {
            let at = RING + self.hand % (POOL - RING);
            self.hand += 1;
            let fresh = self.held.get(at).is_none_or(|&pos| pos == u32::MAX);
            if fresh || (self.seen[at] != self.clock && !std::mem::take(&mut self.warm[at])) {
                return at;
            }
        }
    }

    /// Quên mọi thứ: vùng trên card đang chứa dữ liệu của chuỗi khác.
    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Chuỗi lùi về `len` vị trí: các vị trí sau đó không còn đúng.
    pub(crate) fn truncate(&mut self, len: usize) {
        for slot in self
            .slot
            .drain(len.min(self.slot.len())..)
            .filter(|&s| s != NONE)
        {
            self.held[slot as usize] = u32::MAX;
        }
    }
}

/// Phần của `ExpState` khi chuỗi dài. `slots` theo thứ tự lớp attention.
#[derive(Clone, Default)]
pub(crate) struct LongState {
    pub(crate) slots: Vec<LongSlot>,
    pub(crate) pools: Vec<Pool>,
    /// Lứa của vùng trên card mà `pools` mô tả (`gpu::long_ready`).
    pub(crate) era: u64,
}

impl LongState {
    /// Mọi lớp giữ đúng `len` vị trí, và khoá khối khớp với chúng.
    pub(crate) fn holds(&self, len: usize, compress: usize) -> bool {
        self.slots.iter().all(|slot| {
            let blocks = (slot.index.len(), slot.raw.len() / 128);
            slot.len() == len && blocks == (len / compress, len % compress)
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.slots.iter().map(LongSlot::bytes).sum()
    }

    /// Lùi về `len` vị trí; `raw[s]` là khoá thô sau khối cuối ở đó.
    pub(crate) fn truncate(&mut self, len: usize, raw: &[Vec<f32>], compress: usize) {
        for ((slot, pool), raw) in self.slots.iter_mut().zip(&mut self.pools).zip(raw) {
            slot.truncate(len, raw, compress);
            pool.truncate(len);
        }
    }
}

#[cfg(test)]
mod tests;
