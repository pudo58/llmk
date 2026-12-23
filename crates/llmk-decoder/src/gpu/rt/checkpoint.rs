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
        .ok_or_else(|| GemvError::Device("GPU đã tắt".into()))?;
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
    let rt = slot
        .as_mut()
        .ok_or_else(|| GemvError::Device("GPU đã tắt giữa lượt kiểm".into()))?;
    for (src, (dst, bytes)) in rt.ckpt[row].into_iter().zip(rt.recurrent()) {
        if bytes != 0 {
            if src == 0 {
                return Err(GemvError::Device("thiếu bản lưu DeltaNet".into()));
            }
            rt.dev
                .dtod(dst, src, bytes)
                .map_err(|err| GemvError::Device(err.msg))?;
        }
    }
    rt.dev.attn_kv_truncate(kv);
    Ok(())
}

/// Lưu trạng thái cộng dồn vào vùng riêng, sống qua nhiều lượt (vùng của lượt kiểm bị ghi đè liên
/// tục). `None` khi thiếu VRAM.
pub(crate) fn turn_save(kv: &mut Vec<usize>) -> Result<Option<TurnHome>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(Some(TurnHome::Host));
    };
    rt.dev.attn_kv_lens(kv);
    if home(rt) == TurnHome::Host {
        return Ok(Some(TurnHome::Host));
    }
    let mut run = || -> Result<Option<TurnHome>, GpuError> {
        for (at, (src, bytes)) in rt.recurrent().into_iter().enumerate() {
            if bytes == 0 {
                continue;
            }
            if rt.turn[at] == 0 {
                rt.turn[at] = match rt.dev.alloc(bytes) {
                    Ok(ptr) => ptr,
                    Err(err) if err.code == CUDA_OOM => return Ok(None),
                    Err(err) => return Err(err),
                };
            }
            rt.dev.dtod(rt.turn[at], src, bytes)?;
        }
        Ok(Some(TurnHome::Card))
    };
    run().map_err(|err| GemvError::Device(err.msg))
}

/// Đưa card về bản của `turn_save`. `false`: trạng thái không còn ở chỗ cũ nên bản lưu không dùng
/// được, chưa đổi gì.
pub(crate) fn turn_restore(at: TurnHome, kv: &[usize]) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(at == TurnHome::Host);
    };
    let buffers = rt.recurrent();
    if home(rt) != at {
        return Ok(false);
    }
    if at == TurnHome::Card {
        if rt
            .turn
            .iter()
            .zip(buffers)
            .any(|(&src, (_, bytes))| src == 0 && bytes != 0)
        {
            return Ok(false);
        }
        for (src, (dst, bytes)) in rt.turn.into_iter().zip(buffers) {
            if bytes != 0 {
                rt.dev
                    .dtod(dst, src, bytes)
                    .map_err(|err| GemvError::Device(err.msg))?;
            }
        }
    }
    rt.dev.attn_kv_truncate(kv);
    Ok(true)
}

/// Trạng thái DeltaNet của chuỗi đang ở đâu.
fn home(rt: &Runtime) -> TurnHome {
    if rt.ssm == 0 || rt.gdn_cpu {
        TurnHome::Host
    } else {
        TurnHome::Card
    }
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

impl Runtime {
    /// Như `reset` nhưng giữ chuỗi: lượt prefill kế nối tiếp nó.
    pub(crate) fn next_turn(&mut self) -> Result<(), GpuError> {
        self.ensure_healthy()?;
        if let Err(err) = super::super::drv::settle_sequence(&mut self.dev) {
            self.broken = true;
            return Err(err);
        }
        prefill_room(self);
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
