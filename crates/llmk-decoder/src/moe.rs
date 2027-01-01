//! MoE một lớp: router top-k, SwiGLU, shared expert (mốc 5).

use std::fmt;

use std::sync::atomic::{AtomicU8, Ordering};

use llmk_core::{ExpertKey, GgmlType, Session, SessionError};
use llmk_cpu::{GemvDType, GemvError, WorkerPool, gemv_f32};

use crate::gpu::gemv_or_cpu as gemv;
use llmk_consts::decoder::moe::TOPK_MAX;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertWeights<'a> {
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub intermediate: usize,
    pub hidden: usize,
}

#[derive(Debug)]
pub enum MoeError {
    Gemv(GemvError),
    Shape,
    TopK,
    Session(SessionError),
    Layout,
    Dtype,
}

impl std::fmt::Display for MoeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gemv(err) => write!(f, "MoE: {err}"),
            Self::Shape => f.write_str(llmk_env::tr!(
                "MoE: kích thước không khớp",
                "MoE: size mismatch"
            )),
            Self::TopK => f.write_str(llmk_env::tr!(
                "MoE: top-k vượt giới hạn",
                "MoE: top-k exceeds the limit"
            )),
            Self::Session(err) => write!(f, "MoE: {err}"),
            Self::Layout => f.write_str(llmk_env::tr!(
                "MoE: bố cục expert không khớp catalog",
                "MoE: expert layout does not match the catalog"
            )),
            Self::Dtype => f.write_str(llmk_env::tr!(
                "MoE: kiểu lượng tử chưa có GEMV",
                "MoE: no GEMV yet for this quantization type"
            )),
        }
    }
}

impl From<SessionError> for MoeError {
    fn from(err: SessionError) -> Self {
        Self::Session(err)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeGeom {
    pub hidden: usize,
    pub intermediate: usize,
    pub num_experts: usize,
    pub top_k: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct MoeResidentNames<'a> {
    pub router: &'a str,
    pub shared_gate: &'a str,
    pub shared_up: &'a str,
    pub shared_down: &'a str,
}

pub fn ggml_gemv_dtype(ty: GgmlType) -> Option<GemvDType> {
    Some(match ty {
        GgmlType::F32 => GemvDType::F32,
        GgmlType::BF16 => GemvDType::BF16,
        GgmlType::Q8_0 => GemvDType::Q8_0,
        GgmlType::Q5_0 => GemvDType::Q5_0,
        GgmlType::Q4K => GemvDType::Q4K,
        GgmlType::Q6K => GemvDType::Q6K,
        GgmlType::Mxfp4 => GemvDType::Mxfp4,
        _ => return None,
    })
}

/// Ba ma trận gate/up/down trong buffer `with_expert` (thứ tự catalog).
pub fn expert_weights_from_packed<'a>(
    buf: &'a [u8],
    part_lens: &[usize],
    hidden: usize,
    intermediate: usize,
) -> Result<ExpertWeights<'a>, MoeError> {
    let [gate, up, down] = llmk_core::expert_parts(buf, part_lens).ok_or(MoeError::Layout)?;
    Ok(ExpertWeights {
        gate,
        up,
        down,
        intermediate,
        hidden,
    })
}

impl std::error::Error for MoeError {}

fn softmax(logits: &mut [f32]) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in logits.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in logits.iter_mut() {
            *v /= sum;
        }
    }
}

/// `new` đứng trước `old`: logit hữu hạn lớn hơn; hoà thì chỉ số nhỏ hơn.
/// NaN xếp sau mọi số hữu hạn. Hai NaN thì chỉ số nhỏ hơn đứng trước.
fn outranks(new_v: f32, new_i: u32, old_v: f32, old_i: u32) -> bool {
    match (new_v.is_nan(), old_v.is_nan()) {
        (false, true) => true,
        (true, false) => false,
        (false, false) => new_v > old_v || (new_v == old_v && new_i < old_i),
        (true, true) => new_i < old_i,
    }
}

/// Trả về `top_k` chỉ số expert theo logit giảm dần, tie-break chỉ số nhỏ hơn trước.
/// Không cấp phát. NaN xếp sau mọi số hữu hạn.
pub fn top_k_indices(logits: &[f32], top_k: usize, out: &mut [u32]) -> Result<(), MoeError> {
    if top_k > TOPK_MAX || out.len() < top_k || top_k > logits.len() {
        return Err(MoeError::TopK);
    }
    if top_k == 0 {
        out.fill(u32::MAX);
        return Ok(());
    }
    let mut best = [(f32::NAN, u32::MAX); TOPK_MAX];
    let mut filled = 0usize;
    for (i, &logit) in logits.iter().enumerate() {
        let idx = i as u32;
        if filled == top_k && !outranks(logit, idx, best[top_k - 1].0, best[top_k - 1].1) {
            continue;
        }
        let mut pos = 0usize;
        while pos < filled && !outranks(logit, idx, best[pos].0, best[pos].1) {
            pos += 1;
        }
        if pos == top_k {
            continue;
        }
        let last = if filled < top_k { filled } else { top_k - 1 };
        for slot in (pos..last).rev() {
            best[slot + 1] = best[slot];
        }
        best[pos] = (logit, idx);
        if filled < top_k {
            filled += 1;
        }
    }
    for slot in 0..top_k {
        out[slot] = best[slot].1;
    }
    out[top_k..].fill(u32::MAX);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn swiglu(
    ty: GemvDType,
    gate_w: &[u8],
    up_w: &[u8],
    down_w: &[u8],
    hidden: usize,
    intermediate: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), GemvError> {
    swiglu_parts(
        ty,
        ty,
        ty,
        gate_w,
        up_w,
        down_w,
        hidden,
        intermediate,
        x,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn swiglu_parts(
    gate_ty: GemvDType,
    up_ty: GemvDType,
    down_ty: GemvDType,
    gate_w: &[u8],
    up_w: &[u8],
    down_w: &[u8],
    hidden: usize,
    intermediate: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), GemvError> {
    let mut gate = vec![0f32; intermediate];
    let mut up = vec![0f32; intermediate];
    gemv(gate_ty, gate_w, intermediate, hidden, x, &mut gate)?;
    gemv(up_ty, up_w, intermediate, hidden, x, &mut up)?;
    for (g, u) in gate.iter_mut().zip(up.iter()) {
        let silu = *g / (1.0 + (-*g).exp());
        *g = silu * u;
    }
    gemv(down_ty, down_w, hidden, intermediate, &gate, out)
}

fn swiglu_f32(
    gate_w: &[u8],
    up_w: &[u8],
    down_w: &[u8],
    hidden: usize,
    intermediate: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), GemvError> {
    swiglu(
        GemvDType::F32,
        gate_w,
        up_w,
        down_w,
        hidden,
        intermediate,
        x,
        out,
    )
}

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: mỗi chỉ số một luồng ghi một đoạn riêng, không chồng.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

impl OutPtr {
    fn with_row<R>(self, index: usize, hidden: usize, body: impl FnOnce(&mut [f32]) -> R) -> R {
        // SAFETY: caller giữ buffer đến khi `join_n` xong và chỉ số không chồng.
        let dst = unsafe { std::slice::from_raw_parts_mut(self.0.add(index * hidden), hidden) };
        body(dst)
    }
}

/// Cộng expert theo đúng thứ tự `picked`. Nhiều luồng chỉ khi pool đang gắn và top-k > 1.
pub(crate) fn add_routed<F>(
    picked: &[u32],
    scales: &[f32],
    hidden: usize,
    out: &mut [f32],
    scratch: &mut [f32],
    one: &F,
) -> Result<(), MoeError>
where
    F: Fn(usize, u32, &mut [f32]) -> Result<(), GemvError> + Sync,
{
    let parallel = WorkerPool::with_current(|pool| {
        pool.is_some_and(|pool| pool.workers() > 1 && picked.len() > 1)
    });
    if !parallel {
        for (i, &eid) in picked.iter().enumerate() {
            scratch.fill(0.0);
            one(i, eid, scratch).map_err(MoeError::Gemv)?;
            let scale = scales[eid as usize];
            for (slot, value) in out.iter_mut().zip(scratch.iter()) {
                *slot += scale * value;
            }
        }
        return Ok(());
    }
    WorkerPool::with_current(|pool| {
        let pool = pool.expect("pool expert");
        let k = picked.len();
        let mut buf = vec![0f32; k * hidden];
        let ptr = OutPtr(buf.as_mut_ptr());
        let flags: Vec<AtomicU8> = (0..k).map(|_| AtomicU8::new(0)).collect();
        let flag_ref = flags.as_slice();
        pool.join_n(k, &move |i| {
            ptr.with_row(i, hidden, |dst| {
                if one(i, picked[i], dst).is_err() {
                    flag_ref[i].store(1, Ordering::Relaxed);
                }
            });
        });
        if flags.iter().any(|flag| flag.load(Ordering::Relaxed) != 0) {
            return Err(MoeError::Gemv(GemvError::Shape));
        }
        for (i, &eid) in picked.iter().enumerate() {
            let scale = scales[eid as usize];
            let part = &buf[i * hidden..(i + 1) * hidden];
            for (slot, value) in out.iter_mut().zip(part) {
                *slot += scale * value;
            }
        }
        Ok(())
    })
}

/// Router + shared + top-k routed expert. `routed[i]` là bộ ba gate/up/down của expert `i`.
#[allow(clippy::too_many_arguments)]
pub fn moe_layer_f32(
    router: &[u8],
    routed: &[ExpertWeights<'_>],
    shared: ExpertWeights<'_>,
    num_experts: usize,
    top_k: usize,
    hidden: usize,
    x: &[f32],
    out: &mut [f32],
    scratch_logits: &mut [f32],
    scratch_hidden: &mut [f32],
) -> Result<Vec<u32>, MoeError> {
    if x.len() != hidden
        || out.len() != hidden
        || scratch_logits.len() < num_experts
        || routed.len() < num_experts
    {
        return Err(MoeError::Shape);
    }
    out.fill(0.0);
    gemv_f32(
        router,
        num_experts,
        hidden,
        x,
        &mut scratch_logits[..num_experts],
    )
    .map_err(MoeError::Gemv)?;
    softmax(&mut scratch_logits[..num_experts]);
    let mut picked = vec![0u32; top_k];
    top_k_indices(&scratch_logits[..num_experts], top_k, &mut picked)?;

    swiglu_f32(
        shared.gate,
        shared.up,
        shared.down,
        hidden,
        shared.intermediate,
        x,
        out,
    )
    .map_err(MoeError::Gemv)?;

    add_routed(
        &picked,
        scratch_logits,
        hidden,
        out,
        scratch_hidden,
        &|_index, eid, dst| {
            let ew = routed[eid as usize];
            swiglu_f32(ew.gate, ew.up, ew.down, hidden, ew.intermediate, x, dst)
        },
    )?;
    picked.sort_unstable();
    Ok(picked)
}

/// Giống `moe_layer_f32` nhưng chọn backend GEMV theo kiểu lượng tử.
#[allow(clippy::too_many_arguments)]
pub fn moe_layer(
    ty: GemvDType,
    router: &[u8],
    routed: &[ExpertWeights<'_>],
    shared: ExpertWeights<'_>,
    num_experts: usize,
    top_k: usize,
    hidden: usize,
    x: &[f32],
    out: &mut [f32],
    scratch_logits: &mut [f32],
    scratch_hidden: &mut [f32],
) -> Result<Vec<u32>, MoeError> {
    if x.len() != hidden
        || out.len() != hidden
        || scratch_logits.len() < num_experts
        || routed.len() < num_experts
    {
        return Err(MoeError::Shape);
    }
    out.fill(0.0);
    gemv(
        ty,
        router,
        num_experts,
        hidden,
        x,
        &mut scratch_logits[..num_experts],
    )
    .map_err(MoeError::Gemv)?;
    softmax(&mut scratch_logits[..num_experts]);
    let mut picked = vec![0u32; top_k];
    top_k_indices(&scratch_logits[..num_experts], top_k, &mut picked)?;

    swiglu(
        ty,
        shared.gate,
        shared.up,
        shared.down,
        hidden,
        shared.intermediate,
        x,
        out,
    )
    .map_err(MoeError::Gemv)?;

    add_routed(
        &picked,
        scratch_logits,
        hidden,
        out,
        scratch_hidden,
        &|_index, eid, dst| {
            let ew = routed[eid as usize];
            swiglu(ty, ew.gate, ew.up, ew.down, hidden, ew.intermediate, x, dst)
        },
    )?;
    picked.sort_unstable();
    Ok(picked)
}

/// MoE một lớp: router/shared từ `HotPool`, routed qua `with_expert`.
#[allow(clippy::too_many_arguments)]
pub fn moe_layer_session(
    session: &mut Session,
    layer: u32,
    ty: GemvDType,
    geom: MoeGeom,
    names: MoeResidentNames<'_>,
    x: &[f32],
    out: &mut [f32],
    scratch_logits: &mut [f32],
    scratch_hidden: &mut [f32],
) -> Result<Vec<u32>, MoeError> {
    let MoeGeom {
        hidden,
        intermediate,
        num_experts,
        top_k,
    } = geom;
    if x.len() != hidden || out.len() != hidden {
        return Err(MoeError::Shape);
    }
    let router = session.resident_tensor(names.router)?;
    let shared = ExpertWeights {
        gate: session.resident_tensor(names.shared_gate)?,
        up: session.resident_tensor(names.shared_up)?,
        down: session.resident_tensor(names.shared_down)?,
        intermediate,
        hidden,
    };
    out.fill(0.0);
    gemv(
        ty,
        router,
        num_experts,
        hidden,
        x,
        &mut scratch_logits[..num_experts],
    )
    .map_err(MoeError::Gemv)?;
    softmax(&mut scratch_logits[..num_experts]);
    let mut picked = vec![0u32; top_k];
    top_k_indices(&scratch_logits[..num_experts], top_k, &mut picked)?;

    swiglu(
        ty,
        shared.gate,
        shared.up,
        shared.down,
        hidden,
        intermediate,
        x,
        out,
    )
    .map_err(MoeError::Gemv)?;

    let part_lens = session.catalog()?.part_byte_lens(layer)?;
    // Song song cần giữ cùng lúc `top_k` expert trong cache, nên cần đủ slot.
    let parallel = top_k > 1
        && session.expert_cache().capacity() >= top_k
        && WorkerPool::with_current(|pool| pool.is_some_and(|pool| pool.workers() > 1));
    if !parallel {
        for &eid in picked.iter().take(top_k) {
            let scale = scratch_logits[eid as usize];
            scratch_hidden.fill(0.0);
            session.with_expert(ExpertKey { layer, expert: eid }, |blob| {
                let ew = expert_weights_from_packed(blob, &part_lens, hidden, intermediate)
                    .map_err(|e| SessionError::ExpertLayout(format!("{e}")))?;
                let _hold = crate::gpu::hold_expert(crate::gpu::ExpertJob {
                    key: ExpertKey { layer, expert: eid },
                    blob,
                    part_lens: &part_lens,
                    types: [ty, ty, ty],
                    hidden,
                    intermediate,
                })
                .map_err(|e| SessionError::ExpertLayout(format!("{e}")))?;
                swiglu(
                    ty,
                    ew.gate,
                    ew.up,
                    ew.down,
                    hidden,
                    intermediate,
                    x,
                    scratch_hidden,
                )
                .map_err(|e| SessionError::ExpertLayout(format!("{e}")))?;
                Ok::<(), SessionError>(())
            })?;
            for (slot, value) in out.iter_mut().zip(scratch_hidden.iter()) {
                *slot += scale * value;
            }
        }
    } else {
        let keys: Vec<ExpertKey> = picked
            .iter()
            .take(top_k)
            .map(|&eid| ExpertKey { layer, expert: eid })
            .collect();
        // Đọc thẳng từ slot cache, không chép expert ra buffer riêng.
        session.with_experts(&keys, |blobs| {
            Ok(add_routed(
                &picked[..top_k],
                scratch_logits,
                hidden,
                out,
                scratch_hidden,
                &|index, eid, dst| {
                    let ew =
                        expert_weights_from_packed(blobs[index], &part_lens, hidden, intermediate)
                            .map_err(|_| GemvError::Shape)?;
                    let _hold = crate::gpu::hold_expert(crate::gpu::ExpertJob {
                        key: ExpertKey { layer, expert: eid },
                        blob: blobs[index],
                        part_lens: &part_lens,
                        types: [ty, ty, ty],
                        hidden,
                        intermediate,
                    })?;
                    swiglu(ty, ew.gate, ew.up, ew.down, hidden, intermediate, x, dst)
                },
            ))
        })??;
    }
    picked.sort_unstable();
    Ok(picked)
}

#[cfg(test)]
mod tests;
