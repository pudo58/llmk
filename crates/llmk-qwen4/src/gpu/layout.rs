//! Bố cục VRAM: ma trận resident, kích thước trên card, slot expert, báo cáo dung lượng.

use super::*;

pub(super) fn weight_on_device(
    weight: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) -> Result<bool, GemvError> {
    #[cfg(windows)]
    {
        rt::try_gemv(weight, rows, cols, x, y)
    }
    #[cfg(not(windows))]
    {
        let _ = (weight, rows, cols, x, y);
        Ok(false)
    }
}

pub(super) fn probe_device() -> Result<(String, u64, u64), String> {
    #[cfg(windows)]
    {
        let dev = drv::Device::open().map_err(|err| err.to_string())?;
        let name = dev.name().map_err(|err| err.to_string())?;
        let (free, total) = dev.mem_info().map_err(|err| err.to_string())?;
        Ok((name, free, total))
    }
    #[cfg(not(windows))]
    {
        Err("GPU cần nvcuda.dll trên Windows".into())
    }
}

pub(crate) struct MatSpec {
    pub name: String,
    /// Tensor cùng kiểu và số cột có hàng nối sau `name` trên card (`attn_qkv` + `attn_gate`,
    /// `ssm_beta` + `ssm_alpha` của `qwen35moe`): đường card đọc một ma trận như bản gộp sẵn.
    pub then: Option<String>,
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub f32_weights: bool,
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
            .checked_add(mat_device_bytes(mat.rows, mat.cols, mat.ty)?)
            .ok_or_else(|| "tràn byte resident trên GPU".to_string())?;
    }
    let (slot, count) = expert_slot(index)?;
    Ok(VramLayout {
        pinned,
        slot,
        count,
    })
}

pub(crate) fn resident_mats(index: &GgufIndex) -> Result<Vec<MatSpec>, String> {
    let mut out = Vec::new();
    let shape = |tensor: &TensorInfo| -> Result<Option<(usize, usize)>, String> {
        if tensor.class != TensorClass::Resident || tensor.dims.len() != 2 || !gemv_ty(tensor.ty) {
            return Ok(None);
        }
        let cols = usize::try_from(tensor.dims[0]).map_err(|_| format!("{} cột", tensor.name))?;
        let rows = usize::try_from(tensor.dims[1]).map_err(|_| format!("{} hàng", tensor.name))?;
        Ok((rows > 0 && cols > 0).then_some((rows, cols)))
    };
    let find = |name: &str| index.tensors.iter().find(|t| t.name == name);
    // Tensor nối sau tensor khác thì không ghim riêng.
    let mut joined = std::collections::HashSet::new();
    for tensor in &index.tensors {
        let Some((rows, cols)) = shape(tensor)? else {
            continue;
        };
        let next = JOIN_SUFFIXES.iter().find_map(|(head, tail)| {
            let stem = tensor.name.strip_suffix(head)?;
            let next = find(&format!("{stem}{tail}"))?;
            let same = shape(next).ok().flatten().is_some_and(|(_, c)| c == cols);
            (same && next.ty == tensor.ty).then_some(next)
        });
        let (name_then, rows) = match next {
            Some(next) => {
                joined.insert(next.name.clone());
                let extra = shape(next)?.map_or(0, |(r, _)| r);
                (Some(next.name.clone()), rows + extra)
            }
            None => (None, rows),
        };
        out.push(MatSpec {
            name: tensor.name.clone(),
            then: name_then,
            ty: tensor.ty,
            rows,
            cols,
            f32_weights: tensor.ty == GgmlType::F32,
        });
    }
    out.retain(|mat| !joined.contains(&mat.name));
    Ok(out)
}

pub(crate) fn mat_device_bytes(rows: usize, cols: usize, ty: GgmlType) -> Result<u64, String> {
    if ty == GgmlType::F32 {
        return device_bytes(rows, cols, true);
    }
    if matches!(ty, GgmlType::Q4K | GgmlType::Q6K) {
        let block: u64 = if ty == GgmlType::Q4K { 144 } else { 210 };
        let elems = u64::try_from(rows)
            .ok()
            .and_then(|rows| {
                u64::try_from(cols)
                    .ok()
                    .and_then(|cols| rows.checked_mul(cols))
            })
            .ok_or_else(|| "tràn số phần tử".to_string())?;
        if elems.is_multiple_of(256) {
            return (elems / 256)
                .checked_mul(block)
                .ok_or_else(|| "tràn byte GPU".to_string());
        }
    }
    device_bytes(rows, cols, false)
}

pub(super) fn device_bytes(rows: usize, cols: usize, f32_weights: bool) -> Result<u64, String> {
    let elems = u64::try_from(rows)
        .ok()
        .and_then(|rows| {
            u64::try_from(cols)
                .ok()
                .and_then(|cols| rows.checked_mul(cols))
        })
        .ok_or_else(|| "tràn số phần tử".to_string())?;
    let width = if f32_weights { 4 } else { 2 };
    elems
        .checked_mul(width)
        .ok_or_else(|| "tràn byte GPU".to_string())
}

pub(super) fn expert_slot(index: &GgufIndex) -> Result<(u64, u64), String> {
    let Some(experts) = index.meta_u64_any(&[
        "llama.expert_count",
        "qwen4.expert_count",
        "qwen4exp.expert_count",
        "qwen35moe.expert_count",
    ]) else {
        return Ok((0, 0));
    };
    let Some(blocks) = index.meta_u64_any(&[
        "llama.block_count",
        "qwen4.block_count",
        "qwen4exp.block_count",
        "qwen35moe.block_count",
    ]) else {
        return Ok((0, 0));
    };
    if experts == 0 || blocks == 0 {
        return Ok((0, 0));
    }
    let nextn = index
        .meta_u64_any(&[
            "qwen4exp.nextn_predict_layers",
            "qwen35moe.nextn_predict_layers",
        ])
        .unwrap_or(0);
    let layers = blocks.saturating_sub(nextn);
    if layers == 0 {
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
        },
    }
}
