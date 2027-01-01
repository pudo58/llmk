//! Expert MXFP4 trên card (`drv/moe/fp4.rs`): tra ô expert và bias rồi xếp lệnh.

use super::super::drv::Fp4Expert;
use super::super::{Fp4Use, LayerBias};
use super::*;

fn device(err: GpuError) -> GemvError {
    GemvError::Device(err.msg)
}

/// Tra ô expert, bảng bias và chỗ cho vùng tạm.
trait Fp4Slots {
    /// Con trỏ của expert `key`. `None` khi nó không ở trên card. `bias` là bảng của cả lớp trên card.
    fn fp4_expert(&self, key: ExpertKey, bias: [u64; 3], widths: [usize; 3]) -> Option<Fp4Expert>;

    /// Bảng bias của một lớp trên card, chép lên ở lần đầu.
    fn fp4_bias(&mut self, bias: LayerBias<'_>) -> Result<[u64; 3], GpuError>;

    /// Chạy `f`, thiếu VRAM cho vùng tạm thì đẩy bớt expert rồi thử lại.
    fn fp4_room(
        &mut self,
        f: impl FnMut(&mut Device) -> Result<(), GpuError>,
    ) -> Result<(), GpuError>;
}

impl Fp4Slots for Runtime {
    fn fp4_expert(&self, key: ExpertKey, bias: [u64; 3], widths: [usize; 3]) -> Option<Fp4Expert> {
        let slot = self.experts.get(&key)?;
        let id = key.expert as usize;
        Some(Fp4Expert {
            mats: slot.parts.map(|part| slot.ptr + part.offset as u64),
            bias: std::array::from_fn(|i| bias[i] + (id * widths[i] * 4) as u64),
        })
    }

    fn fp4_bias(&mut self, bias: LayerBias<'_>) -> Result<[u64; 3], GpuError> {
        let mut out = [0; 3];
        for (ptr, table) in out.iter_mut().zip(bias) {
            *ptr = self.pinned_vec(f32_slice_bytes(table))?;
        }
        Ok(out)
    }

    fn fp4_room(
        &mut self,
        mut f: impl FnMut(&mut Device) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        loop {
            match f(&mut self.dev) {
                Err(err) if err.code == CUDA_OOM && self.evict_vram()? => {
                    self.full = true;
                    self.shrunk = true;
                }
                done => return done,
            }
        }
    }
}

/// Xếp các expert `keys` đang ở trên card cho một token (`x` trên card, căn 16 byte). Trả con trỏ đầu ra
/// và các khoá card không có. Không đợi.
pub(crate) fn fp4_token(
    keys: &[(ExpertKey, f32)],
    x: u64,
    bias: LayerBias<'_>,
    (hidden, inter): (usize, usize),
) -> Result<(u64, Vec<usize>), GemvError> {
    let all = || (0, (0..keys.len()).collect());
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(all());
    };
    if !keys.iter().any(|(key, _)| rt.experts.contains_key(key)) {
        return Ok(all());
    }
    // Ghim bias và cấp vùng tạm trước: cả hai có thể đẩy expert ra.
    let bias = rt.fp4_bias(bias).map_err(device)?;
    rt.fp4_room(|dev| dev.fp4_token(&[], x, (hidden, inter)).map(drop))
        .map_err(device)?;
    let (mut jobs, mut missed) = (Vec::with_capacity(keys.len()), Vec::new());
    for (i, &(key, weight)) in keys.iter().enumerate() {
        match rt.fp4_expert(key, bias, [inter, inter, hidden]) {
            Some(expert) => {
                rt.stamp_cached(key);
                jobs.push((expert, weight));
            }
            None => missed.push(i),
        }
    }
    let y = rt
        .dev
        .fp4_token(&jobs, x, (hidden, inter))
        .map_err(device)?;
    Ok((y, missed))
}

/// Xem `gpu::fp4_trade`.
pub(crate) fn fp4_trade(score: impl Fn(ExpertKey) -> f32, beats: impl FnOnce(f32) -> bool) -> bool {
    let mut slot = access();
    let Some(rt) = slot.as_mut().filter(|rt| rt.cap > 0) else {
        return false;
    };
    if !rt.full && rt.experts.len() < rt.cap {
        return true;
    }
    let idle = rt
        .experts
        .iter()
        .filter(|(_, slot)| slot.users == 0 && !slot.sole);
    let coldest = idle
        .map(|(key, _)| (score(*key), *key))
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let Some((_, key)) = coldest.filter(|(low, _)| beats(*low)) else {
        return false;
    };
    if let Some(slot) = rt.experts.get_mut(&key) {
        slot.last = 0;
    }
    // Hàng nạn nhân xếp theo dấu cũ.
    rt.victims.clear();
    true
}

/// Chuẩn bị cho các `fp4_lot` của một lớp. `false`: card không giữ được expert nào.
pub(crate) fn fp4_ready(bias: LayerBias<'_>, shape: (usize, usize)) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    if rt.cap == 0 {
        return Ok(false);
    }
    rt.fp4_bias(bias).map_err(device)?;
    rt.fp4_room(|dev| dev.fp4_reserve(shape)).map_err(device)?;
    Ok(true)
}

/// Xếp expert `key` cho các token của `job`, cộng vào `y`. `false`: expert không ở trên card.
pub(crate) fn fp4_lot(
    key: ExpertKey,
    job: Fp4Use,
    (x, y): (u64, u64),
    bias: LayerBias<'_>,
    (hidden, inter): (usize, usize),
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let bias = rt.fp4_bias(bias).map_err(device)?;
    let Some(expert) = rt.fp4_expert(key, bias, [inter, inter, hidden]) else {
        return Ok(false);
    };
    rt.dev
        .fp4_lot(expert, job, x, y, (hidden, inter))
        .map_err(device)?;
    Ok(true)
}

/// Xem `gpu::rows_add`.
pub(crate) fn rows_add(
    d: (u64, u64),
    (rows, ones): (u64, u64),
    y: u64,
    shape: (usize, usize),
) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU was shut down mid-batch").into(),
        ));
    };
    rt.dev.rows_add(d, (rows, ones), y, shape).map_err(device)
}
