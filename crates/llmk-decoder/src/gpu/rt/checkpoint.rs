use super::*;
use crate::gpu::TurnHome;

/// Trả true nếu có đủ ô cho mọi tiền tố. Thiếu ô thì lưu trước lượt vào ô 0.
/// Không đẩy expert ra để lấy chỗ. Nếu cả ô 0 cũng thiếu, bỏ kiểm trước khi ghi.
pub(crate) fn seq_save(rows: usize, kv: &mut Vec<usize>) -> Result<Option<bool>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    if rt.ssm == 0 && !rt.gdn_cpu {
        return Ok(None);
    }
    let mut run = || -> Result<Option<bool>, GpuError> {
        let buffers = rt.recurrent();
        let mut count = 0;
        'row: for t in 0..rows.max(1) {
            if t == rt.ckpt.len() {
                rt.ckpt.push([0; 2]);
            }
            for (dst, (_, bytes)) in rt.ckpt[t].iter_mut().zip(buffers) {
                if *dst == 0 && bytes != 0 {
                    *dst = match rt.dev.alloc(bytes) {
                        Ok(ptr) => ptr,
                        Err(err) if err.code == CUDA_OOM => break 'row,
                        Err(err) => return Err(err),
                    };
                }
            }
            count += 1;
        }
        if count == 0 {
            return Ok(None);
        }
        let prefix = rows > 0 && count == rows && rt.conv != 0 && !rt.gdn_cpu;
        if !prefix {
            for (dst, (src, bytes)) in rt.ckpt[0].into_iter().zip(buffers) {
                if bytes != 0 {
                    rt.dev.dtod(dst, src, bytes)?;
                }
            }
            rt.dev.attn_kv_lens(kv);
        }
        Ok(Some(prefix))
    };
    run().map_err(|err| GemvError::Device(err.msg))
}

/// Đường hai lượt khi không hoãn proj, mỗi lần chỉ xử lý một token.
pub(crate) fn seq_slot(t: usize, layer: usize, slots: usize) -> Result<(), GemvError> {
    let mut slot = access();
    let rt = slot
        .as_mut()
        .ok_or_else(|| GemvError::Device(llmk_env::tr!("GPU đã tắt", "GPU is shut down").into()))?;
    let buffers = rt.recurrent();
    for (dst, (src, bytes)) in rt.ckpt[t].into_iter().zip(buffers) {
        let len = bytes / slots;
        let off = (len * layer) as u64;
        rt.dev
            .dtod(dst + off, src + off, len)
            .map_err(|err| GemvError::Device(err.msg))?;
    }
    Ok(())
}

/// Các slot của mỗi lớp nằm liền nhau nên trả cả S và conv bằng hai lệnh.
pub(crate) fn seq_restore(row: usize, kv: &[usize]) -> Result<(), GemvError> {
    let mut slot = access();
    let rt = slot.as_mut().ok_or_else(|| {
        GemvError::Device(
            llmk_env::tr!(
                "GPU đã tắt giữa lượt kiểm",
                "GPU was shut down during a verify pass"
            )
            .into(),
        )
    })?;
    for (src, (dst, bytes)) in rt.ckpt[row].into_iter().zip(rt.recurrent()) {
        if bytes != 0 {
            if src == 0 {
                return Err(GemvError::Device(
                    llmk_env::tr!("thiếu bản lưu DeltaNet", "missing DeltaNet snapshot").into(),
                ));
            }
            rt.dev
                .dtod(dst, src, bytes)
                .map_err(|err| GemvError::Device(err.msg))?;
        }
    }
    rt.dev.attn_kv_truncate(kv);
    Ok(())
}

/// Chép trạng thái cộng dồn về RAM, sống qua nhiều lượt (vùng của lượt kiểm bị ghi đè liên tục).
pub(crate) fn turn_save(kv: &mut Vec<usize>) -> Result<(TurnHome, bool), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok((TurnHome::Host, false));
    };
    rt.dev.attn_kv_lens(kv);
    if !on_card(rt) {
        return Ok((TurnHome::Host, rt.gdn_cpu));
    }
    let mut saved = std::mem::take(&mut rt.spare);
    saved.resize_with(2, Vec::new);
    for ((src, bytes), copy) in rt.recurrent().into_iter().zip(&mut saved) {
        copy.resize(bytes, 0);
        rt.dev
            .download_staged(src, copy)
            .map_err(|err| GemvError::Device(err.msg))?;
    }
    Ok((TurnHome::Card(std::sync::Arc::new(saved)), false))
}

/// Đưa chuỗi về bản của `turn_save`. `false`: trạng thái không còn ở chỗ cũ nên bản lưu không dùng
/// được, chưa đổi gì.
pub(crate) fn turn_restore(
    home: &TurnHome,
    kv: &[usize],
    gdn_cpu: bool,
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(matches!(home, TurnHome::Host));
    };
    match home {
        TurnHome::Host if on_card(rt) => return Ok(false),
        TurnHome::Host => rt.gdn_cpu |= gdn_cpu,
        TurnHome::Card(saved) => {
            if rt.ssm == 0 && !rt.gdn_cpu {
                // Chuỗi lấy từ đĩa khi card chưa chạy lượt nào.
                let sizes: Vec<usize> = saved.iter().map(Vec::len).collect();
                rt.recurrent_room(&sizes)
                    .map_err(|err| GemvError::Device(err.msg))?;
            }
            let buffers = rt.recurrent();
            if !on_card(rt)
                || saved
                    .iter()
                    .zip(buffers)
                    .any(|(copy, (_, bytes))| copy.len() != bytes)
            {
                return Ok(false);
            }
            for (copy, (dst, _)) in saved.iter().zip(buffers) {
                rt.dev
                    .upload(dst, copy)
                    .map_err(|err| GemvError::Device(err.msg))?;
            }
        }
    }
    rt.dev.attn_kv_truncate(kv);
    Ok(true)
}

/// Trả vùng RAM của một bản lưu không còn ai dùng.
pub(crate) fn turn_free(home: TurnHome) {
    if let TurnHome::Card(saved) = home
        && let Some(saved) = std::sync::Arc::into_inner(saved)
        && let Some(rt) = access().as_mut()
    {
        rt.spare = saved;
    }
}

/// Xem `gpu::forget_kv`.
pub(crate) fn forget_kv() {
    if let Some(rt) = access().as_mut() {
        rt.dev.attn_kv_truncate(&[]);
        rt.dev.long_forget();
    }
}

/// Trạng thái DeltaNet của chuỗi đang nằm trên card.
fn on_card(rt: &Runtime) -> bool {
    rt.ssm != 0 && !rt.gdn_cpu
}

/// Lượt prefill mới dùng lại sức chứa của prefill.
pub(super) fn prefill_room(rt: &mut Runtime) {
    if rt.prefill_cap != 0 {
        rt.cap = std::mem::take(&mut rt.prefill_cap);
        if rt.experts.len() < rt.cap {
            rt.full = false;
        }
    }
}

trait RecurrentRoom {
    /// Cấp vùng trạng thái DeltaNet cỡ `[S, conv]`.
    fn recurrent_room(&mut self, sizes: &[usize]) -> Result<(), GpuError>;
}

impl RecurrentRoom for Runtime {
    fn recurrent_room(&mut self, sizes: &[usize]) -> Result<(), GpuError> {
        let &[state, conv] = sizes else {
            return Err(GpuError::msg(llmk_env::tr!(
                "bản lưu DeltaNet lệch",
                "DeltaNet snapshot mismatch"
            )));
        };
        self.ssm = self.dev.alloc_zero(state)?;
        self.ssm_bytes = state;
        if conv > 0 {
            self.conv = self.dev.alloc_zero(conv)?;
            self.conv_bytes = conv;
        }
        Ok(())
    }
}

impl Runtime {
    /// Như `reset` nhưng giữ chuỗi: sau khi lùi về mốc, và trước lô prefill (`batch`) nối tiếp một chuỗi
    /// đã decode.
    pub(crate) fn next_turn(&mut self, batch: bool) -> Result<(), GpuError> {
        self.ensure_healthy()?;
        if let Err(err) = super::super::drv::settle_sequence(&mut self.dev) {
            self.broken = true;
            return Err(err);
        }
        if batch {
            prefill_room(self);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) fn sequence_bits(dim: usize) -> Vec<Vec<u32>> {
    let mut slot = access();
    let rt = slot.as_mut().unwrap();
    let mut bits = Vec::new();
    for (ptr, len) in rt.recurrent() {
        let mut values = vec![0.; len / 4];
        rt.dev.read_f32(ptr, &mut values).unwrap();
        bits.push(values.into_iter().map(f32::to_bits).collect());
    }
    bits.extend(rt.dev.kv_bits(dim));
    bits
}
