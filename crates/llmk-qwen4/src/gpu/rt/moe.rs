//! MoE decode: giữ/thả expert, chọn expert trên card, nhiều expert một lần, expert lạnh.

use super::*;

pub(crate) fn hold_expert(job: ExpertJob<'_>) -> Result<Option<ExpertHold>, GemvError> {
    if !gpu_on() {
        return Ok(None);
    }
    let Some(upload) = parts_of(&job).map_err(|err| GemvError::Device(err.msg))? else {
        return Ok(None);
    };
    if let Some(hold) = rebind_hit(&job).map_err(|err| GemvError::Device(err.msg))? {
        HITS.fetch_add(1, Relaxed);
        return Ok(Some(hold));
    }
    MISSES.fetch_add(1, Relaxed);
    insert_expert(&job, upload).map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn release_expert(key: ExpertKey) {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return;
    };
    rt.release_cached(key);
}

/// Xếp MoE của các expert đã trên card (`keys`, có thể rỗng) và shared lên stream, không đợi.
/// `None` khi card không nhận. Caller giữ `ExpertHold` của `keys` đến `moe_routed_finish`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_routed_begin(
    keys: &[ExpertKey],
    weights: &[f32],
    x: &[f32],
    x_dev: u64,
    hidden: usize,
    intermediate: usize,
    shared: Option<(SharedMats, f32)>,
) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    if keys.len() != weights.len() || (keys.is_empty() && shared.is_none()) {
        return Ok(None);
    }
    let mut gates = Vec::with_capacity(keys.len());
    let mut ups = Vec::with_capacity(keys.len());
    let mut downs = Vec::with_capacity(keys.len());
    for key in keys {
        let Some([gate, up, down]) = expert_mats(rt, key) else {
            return Ok(None);
        };
        gates.push(gate);
        ups.push(up);
        downs.push(down);
    }
    let (shared, gain) = match shared {
        Some((mats, gain)) => (Some(mats), gain),
        None => (None, 0.0),
    };
    let started = std::time::Instant::now();
    let y = rt
        .dev
        .moe_enqueue(&MoeLaunch {
            gates: &gates,
            ups: &ups,
            downs: &downs,
            weights,
            shared,
            shared_gain: gain,
            x,
            x_dev,
            hidden,
            intermediate,
        })
        .map_err(|err| GemvError::Device(err.msg))?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add((keys.len() * 3 + 3) as u64, Relaxed);
    Ok(Some(y))
}

/// Gate, up, down của expert `key` trên card. `None` khi expert không trên card hoặc có phần
/// không phải Q4_K/Q6_K.
pub(super) fn expert_mats(rt: &Runtime, key: &ExpertKey) -> Option<[DevMat; 3]> {
    let expert = rt.experts.get(key)?;
    let mut mats = [DevMat {
        ptr: 0,
        rows: 0,
        cols: 0,
        kind: DevKind::Q4,
    }; 3];
    for (mat, part) in mats.iter_mut().zip(expert.parts) {
        let kind = match part.kind {
            0 => DevKind::Q4,
            1 => DevKind::Q6,
            _ => return None,
        };
        *mat = DevMat {
            ptr: expert.ptr.saturating_add(part.offset as u64),
            rows: part.rows,
            cols: part.cols,
            kind,
        };
    }
    Some(mats)
}

/// PREFILL_1000 mục 2: xếp expert nguội của nhiều token trong vài lần launch, ghi thẳng tổng
/// của từng token vào `dst` của nó. `false` khi card không nhận (GPU tắt, expert rời card,
/// phần không phải Q4_K/Q6_K, `x` lệch căn): chưa xếp gì, caller chạy từng token như cũ.
/// Caller giữ `ExpertHold` của mọi expert đến khi stream chạy xong.
pub(crate) fn moe_cold(
    toks: &[super::super::ColdTok],
    hidden: usize,
    intermediate: usize,
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let mut pairs = Vec::new();
    let mut segs = Vec::with_capacity(toks.len());
    for tok in toks {
        if tok.keys.is_empty()
            || tok.keys.len() != tok.scales.len()
            || tok.x_dev == 0
            || !tok.x_dev.is_multiple_of(16)
        {
            return Ok(false);
        }
        for (key, &scale) in tok.keys.iter().zip(&tok.scales) {
            // R8i: `evict_vram` khi thử lại chỉ an toàn vì mọi expert ở đây đang được giữ.
            debug_assert!(rt.experts.get(key).is_none_or(|s| s.users > 0));
            let Some([gate, up, down]) = expert_mats(rt, key) else {
                return Ok(false);
            };
            pairs.push(ColdPair {
                gate,
                up,
                down,
                x: tok.x_dev,
                scale,
            });
        }
        segs.push((tok.keys.len(), tok.dst));
    }
    let started = std::time::Instant::now();
    loop {
        match rt.dev.moe_cold(&pairs, &segs, hidden, intermediate) {
            Ok(()) => break,
            // OOM chỉ còn từ lần cấp scratch trước mọi launch. Expert của lô đang được giữ nên
            // `evict_vram` không đụng tới con trỏ trong `pairs`.
            Err(e) if e.code == CUDA_OOM => {
                if !rt.evict_vram().map_err(|e| GemvError::Device(e.msg))? {
                    return Err(GemvError::Device(e.msg));
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(e) => return Err(GemvError::Device(e.msg)),
        }
    }
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add((pairs.len() * 3) as u64, Relaxed);
    Ok(true)
}

/// Prefill theo lô (M2): xem `Device::multi_begin`. `None` khi GPU tắt.
pub(crate) fn multi_begin(
    x: &[f32],
    hidden: usize,
    inter: usize,
) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    rt.dev
        .multi_begin(x, hidden, inter)
        .map(Some)
        .map_err(|err| GemvError::Device(err.msg))
}

/// Xếp expert `key` (đã giữ trên card) cho hàng `at .. at + k`. `false` khi expert không ở card
/// hoặc kiểu không phải Q4_K/Q6_K.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multi_expert(
    base: u64,
    rows: usize,
    key: ExpertKey,
    at: usize,
    k: usize,
    hidden: usize,
    inter: usize,
) -> Result<bool, GemvError> {
    if !hidden.is_multiple_of(256) || !inter.is_multiple_of(256) {
        return Ok(false);
    }
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let Some(expert) = rt.experts.get(&key) else {
        return Ok(false);
    };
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
    rt.dev
        .multi_expert(base, rows, mats, at, k, hidden, inter)
        .map_err(|err| GemvError::Device(err.msg))?;
    Ok(true)
}

/// M3: kết quả router hoãn (xem `Device::route_slots_read`).
pub(crate) fn route_slot_bytes() -> usize {
    access().as_ref().map_or(0, |rt| rt.dev.route_slot_bytes())
}

pub(crate) fn set_route_defer(ptr: u64) {
    if let Some(rt) = access().as_ref() {
        rt.dev.set_route_defer(ptr);
    }
}

pub(crate) fn route_slots_read(
    base: u64,
    rbs: &mut [[u32; 25]],
    inject: &mut [f32],
    mixed: &mut [f32],
) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    let started = std::time::Instant::now();
    let result = rt
        .dev
        .route_slots_read(base, rbs, inject, mixed)
        .map_err(|err| GemvError::Device(err.msg));
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    result
}

/// Xem `Device::copy_fence`.
pub(crate) fn copy_fence(freeze: bool) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(());
    };
    rt.dev
        .copy_fence(freeze)
        .map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn multi_finish(
    base: u64,
    hidden: usize,
    inter: usize,
    out: &mut [f32],
) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa lô".into()));
    };
    let started = std::time::Instant::now();
    let result = rt
        .dev
        .multi_finish(base, hidden, inter, out)
        .map_err(|err| GemvError::Device(err.msg));
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    result
}

/// Đợi MoE đã xếp bằng `moe_routed_begin` và đọc kết quả.
pub(crate) fn moe_routed_finish(src: u64, y: &mut [f32]) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device("GPU đã tắt giữa MoE".into()));
    };
    let started = std::time::Instant::now();
    rt.dev
        .finish_into(src, y)
        .map_err(|err| GemvError::Device(err.msg))?;
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(())
}

pub(super) fn etab_entry(slot: Option<(u64, [Part; 3])>) -> [u64; 4] {
    match slot {
        Some((ptr, parts)) => [
            ptr + parts[0].offset as u64,
            ptr + parts[1].offset as u64,
            ptr + parts[2].offset as u64,
            0,
        ],
        None => [0; 4],
    }
}

/// L16: MoE chọn expert trên card (`Device::moe_gpu`). `None` khi không áp dụng được (caller
/// dùng đường host). `Some((y, rb))`: rb = ID[8], trọng số[8] (bit f32), cờ trúng[8], số trúng.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gpu_dev(
    router: &[u8],
    layer: usize,
    x_dev: u64,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    types: [GemvDType; 3],
    inject: &mut [f32],
    mixed: &mut [f32],
) -> Result<Option<(u64, [u32; 25])>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let kind = |ty| match quant_of(ty) {
        Some((0, _)) => Some(DevKind::Q4),
        Some((1, _)) => Some(DevKind::Q6),
        _ => None,
    };
    let (Some(kg), Some(ku), Some(kd)) = (kind(types[0]), kind(types[1]), kind(types[2])) else {
        return Ok(None);
    };
    if kg as u32 != ku as u32 || layer >= ETAB_LAYERS || sgate.len() != hidden {
        return Ok(None);
    }
    let Some(mat) = rt.resident_mat(router, 256, hidden) else {
        return Ok(None);
    };
    let err = |e: GpuError| GemvError::Device(e.msg);
    rt.ensure_etab().map_err(err)?;
    // SAFETY: đọc lại vùng nhớ của `sgate` dưới dạng byte; f32 không có padding.
    let sg_bytes = unsafe {
        std::slice::from_raw_parts(sgate.as_ptr().cast::<u8>(), std::mem::size_of_val(sgate))
    };
    let sg = rt.pinned_vec(sg_bytes).map_err(err)?;
    let base = rt.etab;
    let pending: Vec<(u64, [u64; 4])> = rt
        .etab_pending
        .drain(..)
        .map(|(cell, entry)| (base + (cell * 32) as u64, entry))
        .collect();
    let tab_row = base + (layer * ETAB_EXPERTS * 32) as u64;
    let mut rb = [0u32; 25];
    let started = std::time::Instant::now();
    let y = rt
        .dev
        .moe_gpu(
            mat,
            x_dev,
            tab_row,
            sg,
            [kg, kd],
            shared,
            shared.0.rows,
            &pending,
            inject,
            mixed,
            &mut rb,
        )
        .map_err(err)?;
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(Some((y, rb)))
}

/// D5: MoE trên card cho `n` token của một lớp trong lượt kiểm (`Device::moe_gpu_many`).
/// `false` khi không áp dụng được và chưa xếp lệnh nào; caller về vòng từng token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gpu_many(
    router: &[u8],
    layer: usize,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    types: [GemvDType; 3],
    (xs, rbs, ys): (u64, u64, u64),
    n: usize,
    inj: (u64, usize),
    early: &mut [f32],
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    let kind = |ty| match quant_of(ty) {
        Some((0, _)) => Some(DevKind::Q4),
        Some((1, _)) => Some(DevKind::Q6),
        _ => None,
    };
    let (Some(kg), Some(ku), Some(kd)) = (kind(types[0]), kind(types[1]), kind(types[2])) else {
        return Ok(false);
    };
    if kg as u32 != ku as u32 || layer >= ETAB_LAYERS || sgate.len() != hidden {
        return Ok(false);
    }
    let Some(mat) = rt.resident_mat(router, 256, hidden) else {
        return Ok(false);
    };
    let err = |e: GpuError| GemvError::Device(e.msg);
    rt.ensure_etab().map_err(err)?;
    // SAFETY: đọc lại vùng nhớ của `sgate` dưới dạng byte; f32 không có padding.
    let sg_bytes = unsafe {
        std::slice::from_raw_parts(sgate.as_ptr().cast::<u8>(), std::mem::size_of_val(sgate))
    };
    let sg = rt.pinned_vec(sg_bytes).map_err(err)?;
    let base = rt.etab;
    let pending: Vec<(u64, [u64; 4])> = rt
        .etab_pending
        .drain(..)
        .map(|(cell, entry)| (base + (cell * 32) as u64, entry))
        .collect();
    let tab_row = base + (layer * ETAB_EXPERTS * 32) as u64;
    let started = std::time::Instant::now();
    rt.dev
        .moe_gpu_many(
            mat,
            xs,
            tab_row,
            sg,
            [kg, kd],
            shared,
            &pending,
            rbs,
            ys,
            n,
            inj,
            early,
        )
        .map_err(err)?;
    WAIT_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    Ok(true)
}
