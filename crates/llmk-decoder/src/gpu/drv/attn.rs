//! Attention decode trên card (L11/L12): KV cache theo slot, split-K.

use super::*;
pub(super) use llmk_consts::decoder::gpu::drv::attn::{ATTN_SPLIT_MAX, ATTN_SPLIT_POS};
use llmk_consts::decoder::gpu::drv::attn::{KV_STEP_AREA, KV_STEP_MAX, KV_STEP_MIN};

#[cfg(test)]
mod kv_tests;
mod step;

/// L11: một bước attention decode trên card (xem `Device::attn_step`).
pub(crate) struct AttnLaunch<'a> {
    /// q (q|gate theo head), k, v, khoá indexer.
    pub mats: [DevMat; 4],
    pub out: DevMat,
    pub x_dev: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub full: Option<super::super::FullShape>,
    /// `(sin, cos)` IMRoPE phẳng: `[s0, c0, s1, c1, ..]`.
    pub table: &'a [f32],
    pub slot: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head: usize,
    pub eps: f32,
    /// Nhận về: k (đã norm + RoPE), v, khoá indexer của vị trí mới.
    pub kv_new: &'a mut [f32],
    pub inject: &'a mut [f32],
    /// Bước 3B: vị trí được chọn (gồm vị trí mới); rỗng = mọi vị trí `0..=have`.
    pub sel: &'a [u32],
    pub direct: bool,
    pub index: Option<(DevMat, super::super::PickBlocks<'a>)>,
    /// K/V mới vào buffer của token chạy liền; `kv_new` và `inject` không được ghi, không đợi.
    pub flow: bool,
}

/// Attention decode trên card (chuẩn bị, split-K, merge).
pub(crate) trait AttnOps {
    /// Tăng theo nấc `kv_step` của card. G2 giữ prefix ngay trên GPU để tránh nạp lại qua PCIe.
    fn attn_kv_reserve(
        &mut self,
        slot: usize,
        need: usize,
        kv_dim: usize,
        preserve: bool,
    ) -> Result<(), GpuError>;

    /// `slot` đã có K/V trên card, và vị trí thứ `need` không còn vừa chỗ đã cấp.
    fn attn_kv_full(&self, slot: usize, need: usize) -> bool;

    /// Kiểm bit K/V còn hiệu lực ở mọi slot.
    #[cfg(test)]
    fn kv_bits(&mut self, dim: usize) -> Vec<Vec<u32>>;

    /// D5: số vị trí mỗi slot KV đang có trên card.
    fn attn_kv_lens(&self, lens: &mut Vec<usize>);

    /// D5: bỏ các vị trí ghi sau `attn_kv_lens`. Tiền tố trên card giữ nguyên nên không chép lại.
    fn attn_kv_truncate(&mut self, lens: &[usize]);

    /// Chép các vị trí host có mà card chưa có (`k`, `v`: mọi vị trí, hàng `kv_dim`).
    fn attn_kv_sync(
        &mut self,
        slot: usize,
        k: &[f32],
        v: &[f32],
        kv_dim: usize,
    ) -> Result<(), GpuError>;

    /// Như `attn_kv_sync` khi K/V trên card là FP16 (`attn_full.ptx`): `k`, `v` là f32, `kv_dim` số giá trị
    /// mỗi hàng. Vùng được cấp với hàng `kv_dim / 2` f32.
    fn half_kv_sync(
        &mut self,
        slot: usize,
        k: &[f32],
        v: &[f32],
        kv_dim: usize,
    ) -> Result<(), GpuError>;

    /// L11: q/k/v/indexer GEMV, norm + RoPE, ghi KV, attention decode, GEMV output — tất cả
    /// trên card. Đọc sớm (buffer ghim + event) k/v/khoá indexer mới và `inject` của HC;
    /// chỉ đợi tới đó, decode + output vẫn chạy khi host làm tiếp. Trả con trỏ output.
    fn attn_step(&mut self, j: &mut AttnLaunch<'_>) -> Result<u64, GpuError>;
}

/// Nấc nới K/V cho model có cache expert; `row` là số byte K/V của một vị trí, tính cả mọi lớp.
///
/// Mỗi lần nới đổi địa chỉ K/V nên tốn `R` ms dựng lại băng ghi. Nấc `s` vị trí giữ thừa trung bình `s/2`
/// vị trí, và mỗi byte thừa lấy của cache expert `c` ms mỗi token. Chi phí mỗi token `R/s + c·row·s/2`
/// nhỏ nhất ở `s = √(2R / (c·row))`. Đáy rất phẳng nên làm tròn xuống luỹ thừa của 2.
pub(crate) fn kv_step(row: usize) -> usize {
    let best = (KV_STEP_AREA / row.max(1) as u64).isqrt() as usize;
    1 << best.clamp(KV_STEP_MIN, KV_STEP_MAX).ilog2()
}

/// Số byte phải cấp thêm để K/V của mọi lớp chứa `positions` vị trí, kể cả lúc bản cũ của một lớp còn
/// sống để chép sang. Lớp chưa cấp lần nào thì không tính được.
pub(crate) fn kv_growth(dev: &Device, positions: usize) -> u64 {
    let want = positions.next_multiple_of(dev.kv_step);
    let (mut grow, mut copy) = (0u64, 0u64);
    for &(ptr, cap, _) in dev.attn_kv.iter().filter(|kv| kv.1 > 0 && kv.1 < want) {
        let old = dev.mem.size_of(ptr) as u64;
        grow += old / cap as u64 * (want - cap) as u64;
        copy = copy.max(old);
    }
    grow + copy
}

/// Như `kv_growth` cho `slots` lớp hàng `kv_dim`, tính cả lớp chưa cấp lần nào.
pub(crate) fn kv_missing(dev: &Device, slots: usize, positions: usize, kv_dim: usize) -> u64 {
    let want = positions.next_multiple_of(dev.kv_step);
    let bytes = |rows: usize| (rows * kv_dim * 8) as u64;
    let caps = (0..slots).map(|slot| dev.attn_kv.get(slot).map_or(0, |kv| kv.1));
    let short: Vec<usize> = caps.filter(|&cap| cap < want).collect();
    let grow: u64 = short.iter().map(|&cap| bytes(want - cap)).sum();
    grow + bytes(short.into_iter().max().unwrap_or(0))
}

impl AttnOps for Device {
    fn attn_kv_reserve(
        &mut self,
        slot: usize,
        need: usize,
        kv_dim: usize,
        preserve: bool,
    ) -> Result<(), GpuError> {
        if self.attn_kv.len() <= slot {
            self.attn_kv.resize(slot + 1, (0, 0, 0));
        }
        let (ptr, cap, have) = self.attn_kv[slot];
        if need <= cap {
            return Ok(());
        }
        let new_cap = need.next_multiple_of(self.kv_step);
        let fresh = self.alloc(new_cap.saturating_mul(kv_dim).saturating_mul(8))?;
        let keep = if preserve { have } else { 0 };
        if keep > 0 {
            let row = kv_dim * 4;
            let copy = self.dtod(fresh, ptr, keep * row).and_then(|()| {
                self.dtod(
                    fresh + (new_cap * row) as u64,
                    ptr + (cap * row) as u64,
                    keep * row,
                )
            });
            if let Err(err) = copy.and(self.stream_sync()) {
                self.free_ptr(fresh);
                // R8i: lỗi sau khi đã xếp chép không được coi là thiếu VRAM để thử lại.
                return Err(super::no_retry(err));
            }
        }
        self.free_ptr(ptr);
        self.attn_kv[slot] = (fresh, new_cap, keep);
        Ok(())
    }

    fn attn_kv_full(&self, slot: usize, need: usize) -> bool {
        self.attn_kv
            .get(slot)
            .is_some_and(|&(ptr, cap, have)| ptr != 0 && have < need && need > cap)
    }

    #[cfg(test)]
    fn kv_bits(&mut self, dim: usize) -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        for (p, cap, have) in self.attn_kv.clone() {
            for ptr in [p, p + (cap * dim * 4) as u64] {
                let mut values = vec![0.; have * dim];
                self.read_f32(ptr, &mut values).unwrap();
                out.push(values.into_iter().map(f32::to_bits).collect());
            }
        }
        out
    }

    fn attn_kv_lens(&self, lens: &mut Vec<usize>) {
        lens.clear();
        lens.extend(self.attn_kv.iter().map(|&(_, _, have)| have));
    }

    fn attn_kv_truncate(&mut self, lens: &[usize]) {
        for (slot, entry) in self.attn_kv.iter_mut().enumerate() {
            entry.2 = entry.2.min(lens.get(slot).copied().unwrap_or(0));
        }
    }

    fn attn_kv_sync(
        &mut self,
        slot: usize,
        k: &[f32],
        v: &[f32],
        kv_dim: usize,
    ) -> Result<(), GpuError> {
        let Some(&(ptr, cap, have)) = self.attn_kv.get(slot) else {
            return Err(GpuError::msg(llmk_env::tr!(
                "KV attention chưa cấp",
                "attention KV not allocated"
            )));
        };
        let host_n = k.len() / kv_dim.max(1);
        if ptr == 0 || host_n > cap || v.len() != k.len() {
            return Err(GpuError::msg(llmk_env::tr!(
                "KV attention lệch kích thước",
                "attention KV size mismatch"
            )));
        }
        let from = if have > host_n { 0 } else { have };
        if from < host_n {
            self.bind()?;
            let row = kv_dim.saturating_mul(4) as u64;
            let span = from * kv_dim..host_n * kv_dim;
            self.htod_bytes(ptr + from as u64 * row, f32_bytes(&k[span.clone()]))?;
            self.htod_bytes(ptr + (cap + from) as u64 * row, f32_bytes(&v[span]))?;
        }
        self.attn_kv[slot].2 = host_n;
        Ok(())
    }

    fn half_kv_sync(
        &mut self,
        slot: usize,
        k: &[f32],
        v: &[f32],
        kv_dim: usize,
    ) -> Result<(), GpuError> {
        let Some(&(ptr, cap, have)) = self.attn_kv.get(slot) else {
            return Err(GpuError::msg(llmk_env::tr!(
                "KV attention chưa cấp",
                "attention KV not allocated"
            )));
        };
        let host_n = k.len() / kv_dim.max(1);
        if ptr == 0 || host_n > cap || v.len() != k.len() {
            return Err(GpuError::msg(llmk_env::tr!(
                "KV attention lệch kích thước",
                "attention KV size mismatch"
            )));
        }
        let from = if have > host_n { 0 } else { have };
        if from < host_n {
            self.bind()?;
            for (rows, at) in [(k, from), (v, cap + from)] {
                let half = llmk_cpu::narrow_half(&rows[from * kv_dim..host_n * kv_dim]);
                // SAFETY: u16 không có padding, đọc đúng số byte của vec; `htod_bytes` giữ bản sao.
                let bytes =
                    unsafe { std::slice::from_raw_parts(half.as_ptr().cast(), half.len() * 2) };
                self.htod_bytes(ptr + (at * kv_dim * 2) as u64, bytes)?;
            }
        }
        self.attn_kv[slot].2 = host_n;
        Ok(())
    }

    fn attn_step(&mut self, j: &mut AttnLaunch<'_>) -> Result<u64, GpuError> {
        // Dữ liệu HtoD phải sống tới event cuối, kể cả khi CPU chọn block lỗi.
        let mut meta = Vec::new();
        // Vị trí, số hàng K/V và bảng RoPE đổi theo token nên attention chạy ngoài băng ghi.
        let taped = self.tape_on();
        self.tape_run(false)?;
        let run = step::run(self, j, &mut meta).inspect_err(|_| {
            let _ = self.stream_sync();
        });
        self.tape_run(taped)?;
        run
    }
}
