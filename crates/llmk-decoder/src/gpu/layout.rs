//! Bố cục VRAM: tổng byte ma trận resident (theo `weight_plan`), slot expert, báo cáo dung lượng.

use super::*;
use llmk_consts::decoder::gpu::split::{KV_ROWS, WORK};

/// Nấc nới K/V cho `area` = `2R/c` (byte nhân vị trí) và `row` byte K/V mỗi vị trí: `√(area / row)`, chặn
/// trong `KV_STEP_MIN..=KV_STEP_MAX` rồi làm tròn xuống luỹ thừa của 2. `R`, `c` xem `drv::kv_step`.
pub fn kv_step_of(area: u64, row: usize) -> usize {
    use llmk_consts::decoder::gpu::drv::attn::{KV_STEP_MAX, KV_STEP_MIN};
    let best = (area / row.max(1) as u64).isqrt() as usize;
    1 << best.clamp(KV_STEP_MIN, KV_STEP_MAX).ilog2()
}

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
        Err(llmk_env::tr!(
            "GPU cần driver NVIDIA trên Windows hoặc Linux",
            "GPU needs the NVIDIA driver on Windows or Linux"
        )
        .into())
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
        pinned = pinned.checked_add(mat.bytes).ok_or_else(|| {
            llmk_env::tr!(
                "tràn byte resident trên GPU",
                "resident byte count overflow on GPU"
            )
            .to_string()
        })?;
    }
    let (slot, count) = expert_slot(index)?;
    Ok(VramLayout {
        pinned,
        slot,
        count,
    })
}

/// Byte trọng số của model FFN thường theo lớp, để chia giữa card và CPU.
pub(crate) struct LayerPlan {
    /// Ma trận ngoài mọi lớp (LM head).
    pub fixed: u64,
    /// Attention rồi FFN của từng lớp.
    pub layers: Vec<[u64; 2]>,
    /// Byte K/V FP16 của một vị trí ở một lớp.
    pub kv_row: u64,
    /// Byte bản phác LM head.
    pub sketch: u64,
}

impl LayerPlan {
    /// Card còn `free` byte trống chứa được cả model cùng vùng tạm của lô và K/V ngắn.
    pub fn whole(&self, free: u64) -> bool {
        let kv = self.kv_row * KV_ROWS * self.layers.len() as u64;
        let all = self.bytes([self.layers.len(); 2]);
        // Attention không chạy trên card thì không chia được: để như cũ.
        self.kv_row == 0 || free >= RESERVE + WORK + self.sketch + all + kv
    }

    /// Byte trọng số trên card khi nó giữ attention, FFN của `home` lớp đầu.
    pub fn bytes(&self, home: [usize; 2]) -> u64 {
        let part = |i: usize| self.layers[..home[i]].iter().map(|l| l[i]).sum::<u64>();
        self.fixed + part(0) + part(1)
    }

    /// Số lớp đầu có attention, rồi FFN, nên ở sẵn trên card còn `free` byte trống khi nó không chứa hết model.
    /// Đã chừa hai ô khách, vùng tạm của lô và K/V ngắn; K/V dài hơn thì FFN của các lớp cuối nhường dần.
    /// `None`: không đủ cho phần nào, hoặc attention của model không chạy trên card.
    pub fn home(&self, free: u64) -> Option<[usize; 2]> {
        let most = self.layers.iter().map(|[a, f]| a + f).max()?;
        let kv = self.kv_row * KV_ROWS;
        let taken = RESERVE + WORK + self.fixed + self.sketch + 2 * (most + kv);
        let mut room = free.checked_sub(taken).filter(|_| self.kv_row > 0)?;
        let mut home = [0; 2];
        for (part, extra) in [(0, kv), (1, 0)] {
            for bytes in &self.layers {
                let Some(left) = room.checked_sub(bytes[part] + extra) else {
                    break;
                };
                room = left;
                home[part] += 1;
            }
        }
        (home != [0; 2]).then_some(home)
    }
}

/// Phần của lớp mà ma trận `name` thuộc về: 0 là attention, 1 là FFN.
pub(crate) fn layer_part(name: &str) -> usize {
    usize::from(name.contains(".ffn_"))
}

/// `None` khi model có expert.
pub(crate) fn layer_plan(index: &GgufIndex) -> Result<Option<LayerPlan>, String> {
    let spec = index.spec();
    let Some(blocks) = spec.blocks.filter(|_| spec.arch.is_some_and(|a| a.dense())) else {
        return Ok(None);
    };
    let blocks = usize::try_from(blocks)
        .map_err(|_| llmk_env::tr!("quá nhiều lớp", "too many layers").to_string())?;
    let mut plan = LayerPlan {
        fixed: 0,
        layers: vec![[0; 2]; blocks],
        kv_row: crate::exp::dense_kv_row(index) / blocks.max(1) as u64,
        sketch: sketch_bytes(index),
    };
    for mat in resident_mats(index)? {
        match block_layer(&mat.name).and_then(|at| plan.layers.get_mut(at as usize)) {
            Some(layer) => layer[layer_part(&mat.name)] += mat.bytes,
            None => plan.fixed += mat.bytes,
        }
    }
    Ok(Some(plan))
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
            return Err(llmk_env::text!(
                "{} không chia hết cho số expert",
                "{} is not divisible by the number of experts",
                tensor.name
            ));
        }
        if let Some(slot) = sums.iter_mut().find(|(id, _)| *id == layer) {
            slot.1 = slot
                .1
                .checked_add(bytes)
                .ok_or_else(|| llmk_env::tr!("tràn expert", "expert overflow").to_string())?;
        } else {
            sums.push((layer, bytes));
        }
    }
    let Some(slot) = sums.iter().map(|(_, n)| *n).max().filter(|n| *n > 0) else {
        return Ok((0, 0));
    };
    let count = layers
        .checked_mul(experts)
        .ok_or_else(|| llmk_env::tr!("tràn số expert", "expert count overflow").to_string())?;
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
            split: None,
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
            split: None,
        },
    }
}
