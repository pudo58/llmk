//! MoE prefill theo lô: router theo lô, nhóm expert, MMA expert nóng và chỗ trống cache.

use super::*;

/// Bước A2: router + shared expert của cả lô prefill (`Device::moe_route_batch`). `false` khi
/// không áp dụng được (router không ở card hoặc khác F16/F32/Q8_0, shared không phải
/// Q4_K/Q6_K/Q8_0/F16); caller về đường từng token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_route_batch(
    router: &[u8],
    x: u64,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    ys: u64,
    rbs: &mut [[u32; 25]],
    inject: (u64, &mut [f32]),
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    if sgate.len() != hidden {
        return Ok(false);
    }
    let Some(mat) = rt.resident_mat(router, 256, hidden) else {
        return Ok(false);
    };
    // Q8: shared Q8_0 (`qwen35moe`).
    let quant = |m: &DevMat| {
        matches!(
            m.kind,
            DevKind::Q4 | DevKind::Q6 | DevKind::F16 | DevKind::Q8
        )
    };
    if !matches!(mat.kind, DevKind::F16 | DevKind::F32 | DevKind::Q8)
        || !quant(&shared.0)
        || !quant(&shared.1)
        || !quant(&shared.2)
    {
        return Ok(false);
    }
    let err = |e: GpuError| GemvError::Device(e.msg);
    // SAFETY: đọc lại vùng nhớ của `sgate` dưới dạng byte; f32 không có padding.
    let sg_bytes = unsafe {
        std::slice::from_raw_parts(sgate.as_ptr().cast::<u8>(), std::mem::size_of_val(sgate))
    };
    let sg = rt.pinned_vec(sg_bytes).map_err(err)?;
    route_retry(rt, |dev| {
        let inject = (inject.0, &mut *inject.1);
        dev.moe_route_batch(mat, sg, shared, x, hidden, ys, rbs, inject)
    })?;
    Ok(true)
}

/// Router của cả lô cho model 128 expert không có shared (`Device::moe_route_plain`). `false` khi
/// router không ở card hoặc khác F16/F32/Q8_0, chưa đổi gì.
pub(crate) fn moe_route_plain(
    router: &[u8],
    x: u64,
    hidden: usize,
    ys: u64,
    rbs: &mut [[u32; 25]],
    inject: (u64, &mut [f32]),
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let Some(mat) = rt.resident_mat(router, 128, hidden) else {
        return Ok(false);
    };
    if !matches!(mat.kind, DevKind::F16 | DevKind::F32 | DevKind::Q8) {
        return Ok(false);
    }
    route_retry(rt, |dev| {
        dev.moe_route_plain(mat, x, ys, rbs, (inject.0, &mut *inject.1))
    })?;
    Ok(true)
}

/// FFN thường của cả lô (`Device::ffn_lot`). `false` khi kích thước không hợp với GEMM; chưa xếp gì.
pub(crate) fn ffn_lot(mats: SharedMats, x: u64, y: u64, n: usize) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let mats = [mats.0, mats.1, mats.2];
    let (inter, hidden) = (mats[0].rows, mats[0].cols);
    if !hidden.is_multiple_of(256)
        || !inter.is_multiple_of(256)
        || mats.iter().any(|m| matches!(m.kind, DevKind::F32))
    {
        return Ok(false);
    }
    route_retry(rt, |dev| {
        dev.ffn_lot(super::super::drv::gemm_kind(), mats, x, y, n)
    })?;
    Ok(true)
}

/// Chạy một bước theo lô; thiếu VRAM cho vùng tạm thì đẩy bớt expert rồi thử lại.
fn route_retry(
    rt: &mut Runtime,
    mut run: impl FnMut(&mut Device) -> Result<(), GpuError>,
) -> Result<(), GemvError> {
    let err = |e: GpuError| GemvError::Device(e.msg);
    let started = std::time::Instant::now();
    loop {
        match run(&mut rt.dev) {
            Ok(()) => break,
            // OOM chỉ còn từ lần cấp vùng tạm, trước mọi launch: lấy VRAM của cache rồi thử lại,
            // như `dev_alloc`. Trước R8 đường này trả lỗi và hỏng cả lô khi card đã đầy expert.
            Err(e) if e.code == CUDA_OOM => {
                if !rt.evict_lot().map_err(|e| GemvError::Device(e.msg))? {
                    return Err(err(e));
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(e) => return Err(err(e)),
        }
    }
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(())
}

/// L16: cập nhật LRU cho expert trúng mà card đã chọn (như `rebind_hit`, không giữ).
pub(crate) fn touch_experts(keys: &[ExpertKey]) {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return;
    };
    for key in keys {
        if rt.stamp_cached(*key) {
            HITS.fetch_add(1, Relaxed);
        }
    }
}

/// Mục 5: đóng lại dấu LRU cho expert theo đúng thứ tự `keys`, không đổi bộ đếm trúng.
/// Prefill giữ expert theo thứ tự khác `stream.order()`; gọi sau vòng giữ để thứ tự LRU, và vì
/// vậy expert nào còn trên card cho lớp và lượt decode sau, giống hệt đường cũ.
pub(crate) fn restamp_experts(keys: &[ExpertKey]) {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return;
    };
    for key in keys {
        rt.stamp_cached(*key);
    }
}

/// Mục 5: card có chắc chứa cùng lúc `count` expert, mỗi cái `bytes` byte, hay không.
///
/// Đường chồng giữ expert theo thứ tự khác `stream.order()`. Khi cache thiếu chỗ, expert nào
/// bị từ chối (và chạy CPU) phụ thuộc thứ tự giữ, nên kết quả sẽ lệch đường cũ; `restamp_experts`
/// không sửa được chuyện đó. Caller chỉ đi đường chồng khi hàm này trả `true`.
pub(crate) fn expert_room(count: usize, bytes: usize) -> bool {
    let slot = access();
    let Some(rt) = slot.as_ref() else {
        return false;
    };
    if rt.cap < count {
        return false;
    }
    // Mỗi expert của lớp cần một slot; slot không ai giữ thì dùng lại hoặc đẩy đi được.
    let idle = rt
        .experts
        .values()
        .filter(|slot| slot.users == 0 && slot.bytes >= bytes)
        .count();
    // R8: ô arena đã cấp mà chưa gắn expert cũng nhận được expert mới không cần VRAM thêm.
    let spare = rt
        .arena
        .as_ref()
        .filter(|a| bytes <= a.stride)
        .map_or(0, Arena::free);
    if idle + spare >= count {
        return true;
    }
    let missing = count - idle;
    if rt.full || rt.experts.len() + missing > rt.cap {
        return false;
    }
    // Cache chưa đầy: phần thiếu phải cấp mới được, còn dư 256 MiB cho vùng tạm của lớp.
    // Ô arena cấp theo `stride` (blob đã đệm), lớn hơn tổng ba phần mà caller truyền.
    let slot = rt.arena.as_ref().map_or(bytes, |a| a.stride.max(bytes));
    let need = ((missing - spare) as u64)
        .saturating_mul(slot as u64)
        .saturating_add(RESERVE + SSM_BUDGET + (256 << 20));
    rt.dev.mem_info().is_ok_and(|(free, _)| free >= need)
}

/// Bước B: xếp expert nóng `(khóa, token, trọng số)` của lớp lên FP16 Tensor Core, cộng vào
/// `out` (xem `Device::mma_layer`). `false` khi có expert không ở card hoặc kiểu khác Q4_K/Q6_K.
/// R11: chép token/trọng số router của mọi expert nóng trong lớp vào `batch_tmp` một lần.
/// `None` khi đường nhóm không dùng được ở lớp này (caller chạy từng expert như R8g).
pub(crate) fn moe_group_begin(
    ids: &[u32],
    wts: &[f32],
    tokens: usize,
    hidden: usize,
    inter: usize,
) -> Result<Option<super::super::MoeGroup>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    rt.ensure_healthy().map_err(|e| GemvError::Device(e.msg))?;
    rt.dev
        .moe_group_begin(ids, wts, tokens, hidden, inter)
        .map_err(|e| GemvError::Device(e.msg))
}

/// R11 review A4: expert sắp được kernel đọc phải đang được giữ (không thì có thể bị đẩy và ô
/// được dùng lại giữa lúc xếp và lúc chạy).
pub(super) fn held_expert(rt: &Runtime, key: &ExpertKey) -> Result<bool, GemvError> {
    match rt.experts.get(key) {
        None => Ok(false),
        Some(expert) if expert.users == 0 => Err(GemvError::Device(
            llmk_env::tr!(
                "expert chạy trên card mà không được giữ",
                "expert runs on the card without being held"
            )
            .into(),
        )),
        Some(_) => Ok(true),
    }
}

/// R11: xếp một nhóm expert nóng đang được giữ (`(key, phần tử đầu, số token)` theo thứ tự cộng).
/// `false` khi runtime hay expert không còn: caller coi là lỗi bất biến.
pub(crate) fn moe_group_run(
    space: super::super::MoeGroup,
    jobs: &[(ExpertKey, usize, usize)],
    x: u64,
    out: u64,
    hidden: usize,
    inter: usize,
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    rt.ensure_healthy().map_err(|e| GemvError::Device(e.msg))?;
    let mut list = Vec::with_capacity(jobs.len());
    for &(key, at, m) in jobs {
        if !held_expert(rt, &key)? {
            return Ok(false);
        }
        let Some(mats) = expert_mats(rt, &key) else {
            return Ok(false);
        };
        list.push(GroupJob { mats, at, m });
    }
    let started = std::time::Instant::now();
    rt.dev
        .moe_group_run(space, &list, x, out, hidden, inter)
        .map_err(|e| GemvError::Device(e.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(true)
}

/// R11: cấp `self.mma` như `mma_layer` cho một expert `m` token sẽ cấp, ngay sau khi giữ expert,
/// để chuỗi cấp VRAM (và vì vậy số expert vừa card) giữ như R8g dù nhóm không dùng vùng đó.
pub(crate) fn mma_reserve(m: usize, hidden: usize, inter: usize) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    rt.ensure_healthy().map_err(|e| GemvError::Device(e.msg))?;
    rt.dev
        .mma_reserve(m, hidden, inter)
        .map_err(|e| GemvError::Device(e.msg))
}

pub(crate) fn moe_mma(
    jobs: &[(ExpertKey, Vec<u32>, Vec<f32>)],
    x: u64,
    out: u64,
    hidden: usize,
    inter: usize,
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    rt.ensure_healthy().map_err(|e| GemvError::Device(e.msg))?;
    let mut list = Vec::with_capacity(jobs.len());
    for (key, toks, wts) in jobs {
        if !held_expert(rt, key)? {
            return Ok(false);
        }
        let expert = &rt.experts[key];
        let base_ptr = expert.ptr;
        let parts = expert.parts;
        let mut mats = [DevMat {
            ptr: 0,
            rows: 0,
            cols: 0,
            kind: DevKind::Q4,
        }; 3];
        for (index, dest) in mats.iter_mut().enumerate() {
            let part = parts[index];
            let kind = match part.kind {
                0 => DevKind::Q4,
                1 => DevKind::Q6,
                _ => return Ok(false),
            };
            *dest = DevMat {
                ptr: base_ptr.saturating_add(part.offset as u64),
                rows: part.rows,
                cols: part.cols,
                kind,
            };
        }
        list.push(MmaJob {
            mats,
            toks: toks.as_slice(),
            wts: wts.as_slice(),
        });
    }
    let started = std::time::Instant::now();
    rt.dev
        .mma_layer(&list, x, out, hidden, inter)
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(true)
}
