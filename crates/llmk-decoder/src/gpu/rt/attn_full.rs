//! Attention nhìn cả prefix của một lô prefill (`Device::full_lot`): trọng số, norm và chỗ cho K/V.

use super::state::norm_vec;
use super::*;
use llmk_consts::decoder::gpu::drv::attn_full::FIXED;

pub(crate) fn attention_full(
    plan: &mut super::super::DenseBatch,
    j: &super::super::FullAttention<'_>,
) -> Result<bool, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(false);
    };
    full_lot(rt, plan, j).map_err(|e| GemvError::Device(e.msg))
}

fn full_lot(
    rt: &mut Runtime,
    plan: &mut super::super::DenseBatch,
    j: &super::super::FullAttention<'_>,
) -> Result<bool, GpuError> {
    let hidden = j.shape.hidden;
    let (width, kv_dim) = (j.shape.n_q * j.shape.head, j.shape.n_kv * j.shape.head);
    let rows = [
        (width, hidden),
        (kv_dim, hidden),
        (kv_dim, hidden),
        (hidden, width),
    ];
    let mut mats = Vec::with_capacity(4);
    for (w, (r, c)) in j.weights.iter().zip(rows) {
        match rt.resident_mat(w, r, c) {
            Some(mat) if !matches!(mat.kind, DevKind::F32) => mats.push(mat),
            _ => return Ok(false),
        }
    }
    let Ok(mats) = <[DevMat; 4]>::try_from(mats) else {
        return Ok(false);
    };
    if (j.shape.n_q, j.shape.n_kv, hidden) != (FIXED.0, FIXED.1, 2048) {
        plan.span = Some(j.shape);
    }
    if !rt.reserve_dense(plan)? {
        return Ok(false);
    }
    let norms = [norm_vec(rt, j.norms[0])?, norm_vec(rt, j.norms[1])?];
    let need = j.room.max(j.keys.len() / kv_dim + j.n);
    // FP16: một hàng chiếm chỗ của nửa số f32.
    if !kv_room(rt, j.slots, need, kv_dim / 2)? {
        return Ok(false);
    }
    rt.dev.half_kv_sync(j.slot, j.keys, j.values, kv_dim)?;
    rt.dev.full_lot(plan, j, &mats, norms)?;
    Ok(true)
}

/// Đặt nấc nới K/V trước khi cấp cho `home` lớp. Card có cache expert đủ lớn (`KV_STEP_CACHE`) dùng
/// `drv::kv_step`. Cache nhỏ hơn, hoặc model FFN thường, giữ nấc nhỏ nhất: VRAM thừa ở đó đắt hơn mức
/// công thức giả định. `LLMK_GPU_KV_STEP` thay cả hai, tới trần `KV_STEP_MAX`.
pub(super) fn kv_step_set(rt: &mut Runtime, home: usize, kv_dim: usize) {
    use llmk_consts::decoder::gpu::drv::attn::{KV_STEP_CACHE, KV_STEP_MAX, KV_STEP_MIN};
    static FIXED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let fixed = *FIXED.get_or_init(|| llmk_env::GPU_KV_STEP.parse().filter(|&step| step > 0));
    rt.dev.kv_step = if let Some(step) = fixed {
        step.min(KV_STEP_MAX)
    } else if rt.cap >= KV_STEP_CACHE {
        super::super::drv::kv_step(home * kv_dim * 8)
    } else {
        KV_STEP_MIN
    };
}

/// `kv_step_set` cho chỗ cấp K/V không hỏi VRAM trống trước (`attention_dense`, attention từng token). Windows
/// không báo thiếu VRAM mà để vùng tràn nằm ở RAM, nên card không còn chỗ cho nấc theo công thức thì lần cấp
/// này dùng nấc nhỏ nhất.
pub(super) fn kv_step_fit(
    rt: &mut Runtime,
    home: usize,
    need: usize,
    kv_dim: usize,
) -> Result<(), GpuError> {
    use llmk_consts::decoder::gpu::drv::attn::KV_STEP_MIN;
    kv_step_set(rt, home, kv_dim);
    let missing = super::super::drv::kv_missing(&rt.dev, home, need, kv_dim);
    if missing > 0 && rt.dev.mem_info()?.0 < missing.saturating_add(RESERVE) {
        rt.dev.kv_step = KV_STEP_MIN;
    }
    Ok(())
}

/// Cấp K/V của mọi lớp cho `need` vị trí ngay từ lớp đầu của lô, thiếu VRAM thì đẩy expert LRU. Cấp dần
/// theo lớp thì expert đã chiếm hết card, mà trên Windows `cuMemAlloc` không báo thiếu: vùng tràn nằm ở
/// RAM và các lớp cuối chậm đi hàng chục lần (xem `prefill_reserve`).
fn kv_room(rt: &mut Runtime, slots: usize, need: usize, kv_dim: usize) -> Result<bool, GpuError> {
    loop {
        // Attention ở RAM dùng K/V khách, đã cấp ở `layer_enter`.
        let home = rt.layers.kv_slots(slots);
        kv_step_set(rt, home, kv_dim);
        let missing = super::super::drv::kv_missing(&rt.dev, home, need, kv_dim);
        if missing == 0 {
            return Ok(true);
        }
        rt.make_free(missing.saturating_add(RESERVE))?;
        // Trả attention thì phần K/V còn thiếu cũng ít đi: tính lại.
        if rt.layers.kv_slots(slots) == home {
            break;
        }
    }
    for slot in 0..rt.layers.kv_slots(slots) {
        while let Err(err) = rt.dev.attn_kv_reserve(slot, need, kv_dim, true) {
            if err.code != CUDA_OOM {
                return Err(err);
            }
            if !rt.evict_lot()? {
                return Ok(false);
            }
            rt.full = true;
            rt.shrunk = true;
        }
    }
    Ok(true)
}
