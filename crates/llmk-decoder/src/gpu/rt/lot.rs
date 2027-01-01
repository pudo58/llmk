//! Lô tiếp sức qua runtime (`drv/lot.rs`).

use super::super::drv::{AttnRelay, FlowDelta, LotHc, LotMoe};
use super::super::{AttnRelayJob, HcResJob};
use super::*;

/// Chạy `f` với runtime đang mở; card tắt giữa lượt là lỗi.
fn with<T>(f: impl FnOnce(&mut Runtime) -> Result<T, GpuError>) -> Result<T, GemvError> {
    let mut slot = access();
    let rt = slot.as_mut().ok_or_else(|| {
        GemvError::Device(llmk_env::tr!("GPU đã tắt giữa lượt", "GPU shut down mid-turn").into())
    })?;
    f(rt).map_err(|err| GemvError::Device(err.msg))
}

fn gone(what: &str) -> GpuError {
    GpuError::msg(llmk_env::text!(
        "{what} không chạy được theo lô trên card",
        "{what} cannot run batched on the card"
    ))
}

/// Vùng cho `n` token, trả địa chỉ residual `[n, hc, hidden]`. `None` khi thiếu VRAM.
pub(crate) fn lot_begin(n: usize, shape: (usize, usize, usize)) -> Result<Option<u64>, GemvError> {
    with(|rt| {
        loop {
            match rt.dev.lot_open(n, shape) {
                Ok(at) => return Ok(Some(at.res)),
                Err(err) if err.code == CUDA_OOM => {
                    if !rt.evict_vram()? {
                        return Ok(None);
                    }
                }
                Err(err) => return Err(err),
            }
        }
    })
}

/// HC của cả lô từ residual vào `x`.
pub(crate) fn lot_hc(job: &HcResJob<'_>) -> Result<(), GemvError> {
    let width = job.hc * job.hidden;
    let rows = job.rank + if job.with_inject { job.hc } else { 0 };
    with(|rt| {
        let down = rt.resident_mat(job.down, rows, width);
        let up = rt.resident_mat(job.up, width, job.rank);
        let (Some(down), Some(up)) = (down, up) else {
            return Err(gone("HC"));
        };
        let norm = rt.pinned_vec(job.norm_raw)?;
        let w = LotHc {
            norm,
            down,
            up,
            eps: job.eps,
        };
        rt.dev.lot_hc(&w, job.with_inject)
    })
}

/// DeltaNet của cả lô rồi combine. Trạng thái sau mỗi token trừ token cuối được lưu cho `seq_restore`.
pub(crate) fn lot_delta(job: &DeltaJob<'_>, n: usize) -> Result<(), GemvError> {
    with(|rt| {
        let Some((qkv, beta, proj)) = delta_mats(rt, job).filter(|_| job.stable) else {
            return Err(gone("DeltaNet"));
        };
        rt.dev.silu_gate = job.silu;
        if !rt.ensure_ssm(job.slots, job.n_v, job.d)? {
            return Err(gone("DeltaNet"));
        }
        let hist = rt.ensure_conv(job.slots, job.slot, job.conv_k, job.channels)?;
        let state = rt.ssm + (job.slot * job.n_v * job.d * job.d * 4) as u64;
        let [(ssm, _), (conv_base, _)] = rt.recurrent();
        if rt.ckpt.len() + 1 < n {
            return Err(gone(llmk_env::tr!("mốc DeltaNet", "DeltaNet mark")));
        }
        let saves: Vec<[u64; 2]> = rt.ckpt[..n - 1]
            .iter()
            .map(|&[s, c]| [s + (state - ssm), c + (hist - conv_base)])
            .collect();
        let l = FlowDelta {
            qkv,
            beta,
            proj,
            x: job.x_dev,
            hist,
            conv: rt.pinned_vec(f32_slice_bytes(job.conv))?,
            state,
            norm: rt.pinned_vec(f32_slice_bytes(job.norm))?,
            dt: rt.pinned_vec(f32_slice_bytes(job.dt))?,
            a: rt.pinned_vec(f32_slice_bytes(job.ssm_a))?,
            channels: job.channels,
            k: job.conv_k,
            n_qk: job.n_qk,
            n_v: job.n_v,
            d: job.d,
            eps: job.eps,
        };
        rt.dev.lot_delta(&l, &saves)?;
        rt.dev.lot_combine()
    })
}

/// Attention của cả lô rồi combine. `slots`: số slot attention của model.
pub(crate) fn lot_attn(
    job: &AttnRelayJob<'_>,
    tables: &[Vec<f32>],
    slots: usize,
) -> Result<(), GemvError> {
    with(|rt| {
        let Some((mats, out, pick)) = rt.relay_mats(job) else {
            return Err(gone("attention"));
        };
        let q_norm = rt.pinned_vec(job.q_norm)?;
        let k_norm = rt.pinned_vec(job.k_norm)?;
        rt.relay_kv(job, tables.len())?;
        let w = AttnRelay {
            mats,
            out,
            pick,
            x: job.x_dev,
            q_norm,
            k_norm,
            table: &tables[0],
            slot: job.slot,
            eps: job.eps,
        };
        rt.dev.lot_attn(&w, tables, slots)?;
        rt.dev.lot_gate(None)?;
        rt.dev.lot_combine()
    })
}

/// MoE của cả lô rồi combine; expert trượt do CPU trả qua hộp thư.
pub(crate) fn lot_moe(
    router: &[u8],
    layer: usize,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    types: [GemvDType; 3],
) -> Result<(), GemvError> {
    let kind = |ty| match quant_of(ty) {
        Some((0, _)) => Some(DevKind::Q4),
        Some((1, _)) => Some(DevKind::Q6),
        _ => None,
    };
    with(|rt| {
        let (Some(gate), Some(down)) = (kind(types[0]), kind(types[2])) else {
            return Err(gone("MoE"));
        };
        let router = rt
            .resident_mat(router, 256, hidden)
            .filter(|_| types[0] == types[1] && layer < ETAB_LAYERS && sgate.len() == hidden)
            .ok_or_else(|| gone("router"))?;
        rt.ensure_etab()?;
        let w = LotMoe {
            router,
            tab_row: rt.etab + (layer * ETAB_EXPERTS * 32) as u64,
            sgate: rt.pinned_vec(f32_slice_bytes(sgate))?,
            kinds: [gate, down],
            shared,
        };
        rt.with_etab_pending(layer, |dev, pending| {
            dev.etab_write(pending)?;
            dev.lot_moe(&w, layer)
        })?;
        rt.dev.lot_gate(None)?;
        rt.dev.lot_combine()
    })
}

/// Đợi card rồi đọc `x` của cả lô: đầu ra HC cuối.
pub(crate) fn lot_read(out: &mut [f32]) -> Result<(), GemvError> {
    with(|rt| {
        let x = rt.dev.lot_x();
        rt.dev.finish_into(x, out)
    })
}

/// Địa chỉ `x` của lô đang mở.
pub(crate) fn lot_x() -> Result<u64, GemvError> {
    with(|rt| Ok(rt.dev.lot_x()))
}
