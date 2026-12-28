//! Bố cục VRAM: tổng byte ma trận resident (theo `weight_plan`), slot expert, báo cáo dung lượng.

use super::*;

pub(super) fn weight_on_device(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_gemv(weight, rows, cols, x, y)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (weight, rows, cols, x, y);
        Ok(false)
    }
}

/// `(tên, byte trống, tổng byte, kiến trúc)`; kiến trúc như `sm_XY`, `None` khi driver không báo.
pub(super) fn probe_device() -> Result<(String, u64, u64, Option<u32>), String> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        let dev = drv::Device::open().map_err(|err| err.to_string())?;
        let name = dev.name().map_err(|err| err.to_string())?;
        let (free, total) = dev.mem_info().map_err(|err| err.to_string())?;
        Ok((name, free, total, drv::arch_of(&dev)))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Err("GPU cần driver NVIDIA trên Windows hoặc Linux".into())
    }
}

pub(crate) struct VramLayout {
    pub pinned: u64,
    pub slot: u64,
    pub count: u64,
}

pub(crate) fn vram_layout(index: &GgufIndex) -> Result<VramLayout, String> {
    let mut pinned = 0u64;
    for mat in resident_mats(index)? {
        pinned = pinned
            .checked_add(mat.bytes)
            .ok_or_else(|| "tràn byte resident trên GPU".to_string())?;
    }
    let (slot, count) = expert_slot(index)?;
    Ok(VramLayout {
        pinned,
        slot,
        count,
    })
}

pub(super) fn expert_slot(index: &GgufIndex) -> Result<(u64, u64), String> {
    let spec = index.spec();
    let (Some(experts), Some(layers)) = (spec.experts, spec.moe_layers()) else {
        return Ok((0, 0));
    };
    if experts == 0 {
        return Ok((0, 0));
    }
    let mut sums: Vec<(u32, u64)> = Vec::new();
    for tensor in &index.tensors {
        if tensor.class != TensorClass::Expert {
            continue;
        }
        let Some(layer) = block_layer(&tensor.name) else {
            continue;
        };
        if u64::from(layer) >= layers {
            continue;
        }
        if matrix_elems(&tensor.dims, experts).is_none() {
            continue;
        }
        let bytes = tensor.nbytes / experts;
        if bytes == 0 || bytes.saturating_mul(experts) != tensor.nbytes {
            return Err(format!("{} không chia hết cho số expert", tensor.name));
        }
        if let Some(slot) = sums.iter_mut().find(|(id, _)| *id == layer) {
            slot.1 = slot
                .1
                .checked_add(bytes)
                .ok_or_else(|| "tràn expert".to_string())?;
        } else {
            sums.push((layer, bytes));
        }
    }
    let Some(slot) = sums.iter().map(|(_, n)| *n).max().filter(|n| *n > 0) else {
        return Ok((0, 0));
    };
    let count = layers
        .checked_mul(experts)
        .ok_or_else(|| "tràn số expert".to_string())?;
    Ok((slot, count))
}

pub(super) fn matrix_elems(dims: &[u64], experts: u64) -> Option<u64> {
    if dims.len() < 2 {
        return None;
    }
    let pos = dims.iter().rposition(|d| *d == experts)?;
    let mut prod = 1u64;
    for (i, dim) in dims.iter().enumerate() {
        if i != pos {
            prod = prod.checked_mul(*dim)?;
        }
    }
    (prod > 0).then_some(prod)
}

pub(super) fn gemv_ty(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::BF16
            | GgmlType::Q8_0
            | GgmlType::Q5_0
            | GgmlType::Q4K
            | GgmlType::Q6K
    )
}

/// Byte bản phác 2 bit của LM head Q6_K: các bit, `[scale, sai số]` và vùng làm việc của mỗi hàng.
pub(super) fn sketch_bytes(index: &GgufIndex) -> u64 {
    let head = index.tensors.iter().find(|t| t.name == "output.weight");
    match head.map(|t| (t.ty, t.dims.as_slice())) {
        Some((GgmlType::Q6K, &[cols, rows])) => rows * (cols / 4 + 16),
        _ => 0,
    }
}

pub(super) fn report_from(name: String, free: u64, total: u64, layout: &VramLayout) -> VramReport {
    let budget = free.saturating_sub(RESERVE);
    let decision = decide(
        &MemoryNeed {
            pinned_bytes: layout.pinned,
            expert_bytes: layout.slot.saturating_mul(layout.count),
            expert_count: layout.count,
            ngram_bytes: 0,
            max_expert_bytes: layout.slot,
        },
        budget,
    );
    match decision {
        Ok(decision) => VramReport {
            name,
            total_bytes: total,
            free_bytes: free,
            pinned_bytes: layout.pinned,
            expert_slot_bytes: layout.slot,
            mode: decision.mode,
            slots: decision.slots,
            shortfall_bytes: decision.shortfall_bytes,
            expert_shortfall_bytes: decision.expert_shortfall_bytes,
            ngram_cache_bytes: 0,
            arch: None,
            kv_row: 0,
            sketch_bytes: 0,
        },
        Err(_) => VramReport {
            name,
            total_bytes: total,
            free_bytes: free,
            pinned_bytes: layout.pinned,
            expert_slot_bytes: layout.slot,
            mode: ExpertMode::Lru,
            slots: 0,
            shortfall_bytes: layout.pinned.saturating_sub(budget),
            expert_shortfall_bytes: 0,
            ngram_cache_bytes: 0,
            arch: None,
            kv_row: 0,
            sketch_bytes: 0,
        },
    }
}
