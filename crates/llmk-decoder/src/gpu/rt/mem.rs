//! Bộ nhớ device qua runtime: cấp/thả, chép, lưu và phục hồi chuỗi, attention trên card.

use super::share::ShareVram;
use super::*;

/// Buffer device `bytes` byte cho residual/đầu ra MoE của prefill theo lô.
pub(crate) fn dev_alloc(bytes: usize) -> Result<u64, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt", "GPU is shut down").into(),
        ));
    };
    // Bước 2: lô prefill lớn (2k-4k token) cần thêm vài trăm MB activation. Khi card đã đầy
    // expert, tạm gỡ expert LRU không ai giữ cho tới khi cấp được.
    let device = |e: GpuError| GemvError::Device(e.msg);
    loop {
        match rt.dev.alloc(bytes) {
            Ok(ptr) => return Ok(ptr),
            Err(err) if err.code == CUDA_OOM => {
                // Chưa ai giữ con trỏ trọng số nào ở đây.
                if !(rt.evict_vram().map_err(device)? || rt.drop_part().map_err(device)?) {
                    return Err(GemvError::Device(err.msg));
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(err) => return Err(GemvError::Device(err.msg)),
        }
    }
}

/// Trước một lô prefill: gỡ expert cũ nhất tới khi card còn trống `bytes`, cộng phần K/V phải nới cho
/// `positions` vị trí và sàn `RESERVE`. Không còn gì gỡ được thì thôi.
///
/// Không đợi driver báo thiếu được: trên Windows, `cuMemAlloc` vẫn thành công khi VRAM đã hết rồi đẩy
/// bớt sang RAM, và prefill chậm đi 6–30 lần. Prompt đầu không gặp vì card chưa có expert.
///
/// Đang nhường VRAM mà gặp lô dài (`batch` token) thì mượn lại đủ chỗ làm việc: xem `ShareVram::borrow`.
pub(crate) fn prefill_reserve(bytes: u64, positions: usize, batch: usize) -> Result<(), GemvError> {
    const LONG: usize = 256;
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    let err = |e: GpuError| GemvError::Device(e.msg);
    let need = bytes
        .saturating_add(rt.shrink().map_err(err)?)
        .saturating_add(super::super::drv::kv_growth(&rt.dev, positions))
        .saturating_add(RESERVE);
    if batch >= LONG {
        rt.borrow(usize::try_from(need).unwrap_or(usize::MAX));
    }
    rt.make_free(need).map_err(err)
}

/// D3: đợi mọi lệnh đã xếp (kể cả combine đang treo và copy expert) trước khi trả vùng tạm.
/// Lỗi đồng bộ được bỏ qua ở đây: caller đang trên đường dọn dẹp và đã có lỗi gốc để trả.
pub(crate) fn dev_settle() {
    let mut slot = access();
    if let Some(rt) = slot.as_mut() {
        let _ = rt.dev.drain();
    }
}

pub(crate) fn mem_stats() -> Option<super::super::GpuMemory> {
    let mut slot = access();
    let rt = slot.as_mut()?;
    rt.mem_stats().ok()
}

pub(crate) fn free_dense(ptr: u64) {
    let mut slot = access();
    if let Some(rt) = slot.as_mut() {
        // D3: trên đường lỗi còn kernel đã xếp đọc arena. Đợi xong rồi mới trả.
        let _ = rt.dev.drain();
        rt.dev.free_ptr(ptr);
        // make_room có thể đã đánh dấu full trong lúc arena còn sống.
        // Cho warm nạp lại tới cap nếu còn đủ VRAM.
        rt.full = false;
    }
}

pub(crate) fn dev_free(ptr: u64) {
    let mut slot = access();
    if let Some(rt) = slot.as_mut() {
        let bytes = rt.dev.mem.size_of(ptr);
        rt.dev.free_ptr(ptr);
        // D3: `make_room` cũng đặt `full` khi vùng tạm của prefill chiếm chỗ, không chỉ
        // `dev_alloc`. Trả một vùng đủ lớn thì cho cache thử lớn lại; nếu VRAM vẫn thiếu,
        // lần chèn kế đặt lại `full` sau một lần hỏi driver.
        if rt.shrunk || bytes >= REGROW_BYTES {
            rt.shrunk = false;
            rt.full = false;
        }
    }
}

/// R8: trả vùng tạm HC/combine của lô prefill (đợi card trước). Như `dev_free`, trả đủ lớn thì
/// cho cache expert thử lớn lại. Lỗi thì cách ly con trỏ (nếu đã rời `Device`), đánh dấu runtime
/// hỏng (lượt sau gặp `ensure_healthy`) và trả lỗi; không mở lại `full` khi chưa trả được.
pub(crate) fn batch_tmp_release() -> Result<(), String> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    let bytes = match rt.dev.release_batch_tmp() {
        Ok(bytes) => bytes,
        Err((ptr, err)) => {
            if ptr != 0 {
                rt.lost.push(ptr);
            }
            rt.broken = true;
            return Err(llmk_env::text!(
                "trả vùng tạm của lô: {}",
                "freeing the batch's temporary buffer: {}",
                err.msg
            ));
        }
    };
    if bytes != 0 && (rt.shrunk || bytes >= REGROW_BYTES) {
        rt.shrunk = false;
        rt.full = false;
    }
    Ok(())
}

/// Số slot expert tối đa trên card (0 khi card tắt).
pub(crate) fn expert_slots() -> usize {
    access().as_ref().map_or(0, |rt| rt.cap)
}

pub(crate) fn dev_copy(dst: u64, src: u64, bytes: usize) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
        ));
    };
    rt.dev
        .dtod(dst, src, bytes)
        .map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn dev_read(src: u64, out: &mut [f32]) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
        ));
    };
    rt.dev
        .read_f32(src, out)
        .map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn dev_write(dst: u64, data: &[f32]) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
        ));
    };
    rt.dev
        .write_f32(dst, data)
        .map_err(|err| GemvError::Device(err.msg))
}

/// Bước B: đặt `bytes` byte của `ptr` về 0 trên stream tính.
pub(crate) fn dev_zero(ptr: u64, bytes: usize) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
        ));
    };
    rt.dev
        .zero_dev(ptr, bytes)
        .map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn attention_dense(
    plan: &mut super::super::DenseBatch,
    j: &mut super::super::DenseAttention<'_>,
) -> Result<Option<usize>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let run = rt.attention_dense(plan, j);
    if j.long && (run.is_err() || j.upto >= j.selected.len()) {
        // Lớp xong: vùng tạm dùng chung cho lớp kế.
        rt.dev.long_leave(j.slot);
    }
    run.map_err(|e| GemvError::Device(e.msg))
}

pub(crate) fn attention_kv_take(
    k: &mut Vec<f32>,
    v: &mut Vec<f32>,
    later: usize,
) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
        ));
    };
    rt.dev
        .kv_back_take([k, v], later)
        .map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn residual_start(
    dst: u64,
    tmp: u64,
    embeds: &[Vec<f32>],
    hc: usize,
) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
        ));
    };
    let hidden = embeds.first().map_or(0, Vec::len);
    rt.dev
        .upload_rows(tmp, embeds)
        .and_then(|()| rt.dev.repeat_rows(dst, tmp, embeds.len(), hidden * 4, hc))
        .map_err(|err| GemvError::Device(err.msg))
}

/// L11: attention decode trên card. `None` khi trọng số không resident.
pub(crate) fn try_attn_dev(job: AttnJob<'_>) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    rt.attn_dev(job).map_err(|err| GemvError::Device(err.msg))
}

pub(super) fn note_oom() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        llmk_env::say!(
            "llmk: VRAM hết chỗ cho expert, phần tràn chạy trên CPU",
            "llmk: VRAM has no room left for experts, the overflow runs on the CPU"
        );
    });
}
