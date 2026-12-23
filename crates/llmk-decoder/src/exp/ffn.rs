use std::sync::atomic::{AtomicBool, Ordering};

use llmk_core::{ExpertKey, Session, SessionError, ShareRam};
use llmk_cpu::{GemvDType, GemvError, Q8kAct, WorkerPool, gemv, gemv_q8k, uses_q8k};

use super::ExpError;
use super::config::ExpConfig;
use super::copy_plan::{
    Admission, Decision, DecodeCache, MissPath, admit, admit_window, insert_budget, is_hot,
    miss_path, x_contiguous,
};
use super::math::sigmoid;
use super::weights::FfnWeights;
use crate::moe::{add_routed, expert_weights_from_packed, swiglu_parts, top_k_indices};
use llmk_consts::decoder::exp::ffn::{
    GROUP_LEGACY, GROUP_SKIP, MOE_LAYER_MAX, ROUTE_SLOTS, ROUTE_WORDS, TASK_BYTES,
};

mod step;
pub use step::*;
mod step_dev;
pub(crate) use step_dev::*;
mod stats;
pub use stats::*;
mod chunk;
pub(crate) use chunk::*;
mod route_trace;
pub(crate) use route_trace::*;
mod routed;
pub(crate) use routed::*;
mod miss;
pub(crate) use miss::*;
mod miss_card;
use miss_card::*;
mod prefetch;
pub(crate) use prefetch::*;
mod flow;
pub(crate) use flow::*;
mod prewarm;
mod relay;
pub(crate) use prewarm::*;
pub(crate) use relay::*;
mod host_rows;
pub(crate) use host_rows::*;
mod router;
pub(crate) use router::*;

/// L16: `LLMK_GPU_ROUTE=0` tắt chọn expert trên card (về đường host của L12).
pub(crate) fn gpu_route_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_ROUTE.on())
}

#[cfg(test)]
mod group_size_tests;
#[cfg(test)]
mod routed_tests;

/// Bước A2: `LLMK_GPU_MOE_ROUTE_BATCH` (mặc định bật): router + shared expert của cả lô prefill
/// chạy theo lô trên card thay cho vòng `chunk_route` từng token. `0` về đường từng token.
pub(crate) fn route_batch_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_MOE_ROUTE_BATCH.on())
}

/// Bước A: `LLMK_GPU_MOE_COMB_BATCH` (mặc định bật): combine MoE vào residual của cả lô prefill
/// trong một launch, đầu ra expert trượt dùng thẳng trên card. `0` về combine từng token.
pub(crate) fn comb_batch_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_MOE_COMB_BATCH.on())
}

/// Bước B: `LLMK_GPU_MOE_MMA` (mặc định bật; `0` về đường từng token của Bước A2) và
/// `LLMK_GPU_MOE_MMA_MIN` (mặc định 16, đo trên RTX 4060): expert trượt có từ ngần ấy token của lô chạy GEMM FP16
/// Tensor Core trên card. 0 là tắt.
fn mma_min() -> usize {
    use std::sync::OnceLock;
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        if !llmk_env::GPU_MOE_MMA.on() {
            return 0;
        }
        llmk_env::GPU_MOE_MMA_MIN.parse().unwrap_or(16)
    })
}

/// `LLMK_PREFILL_GPU` (mặc định bật): prefill theo lô tính expert trượt trên card.
pub(super) fn chunk_gpu_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    !MISS_ON_CPU.get() && *ON.get_or_init(|| llmk_env::PREFILL_GPU.on())
}

thread_local! {
    static MISS_ON_CPU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// D5: trong phạm vi này lô tính expert trượt trên CPU như decode từng token, thay vì chép
/// mọi expert trượt lên card như prefill. Lượt kiểm chỉ có vài token nên chép không kịp hoàn vốn.
pub(crate) struct MissOnCpu(bool);

impl MissOnCpu {
    pub(crate) fn scope() -> Self {
        Self(MISS_ON_CPU.replace(true))
    }

    pub(crate) fn active() -> bool {
        MISS_ON_CPU.get()
    }
}

impl Drop for MissOnCpu {
    fn drop(&mut self) {
        MISS_ON_CPU.set(self.0);
    }
}

#[derive(Clone, Copy)]
enum MatInput<'a> {
    F32(&'a [f32]),
    Q8k(&'a Q8kAct),
}

/// Một ma trận trong một pha: `rows` hàng nhân `input`, ghi vào `out[out_at..out_at + rows]`.
struct Mat<'a> {
    ty: GemvDType,
    w: &'a [u8],
    rows: usize,
    cols: usize,
    input: MatInput<'a>,
    out_at: usize,
}

pub(crate) struct OutPtr(pub(crate) *mut f32);

// SAFETY: mỗi task ghi một đoạn hàng riêng, `run_mats` join trước khi trả.
unsafe impl Sync for OutPtr {}

impl OutPtr {
    pub(crate) fn get(&self) -> *mut f32 {
        self.0
    }
}

/// Chạy mọi ma trận của một pha trong một lần chia pool, theo khúc hàng.
/// Mỗi hàng tính đúng như `gemv` trên cả ma trận.
fn run_mats(mats: &[Mat<'_>], out: &mut [f32]) -> Result<(), GemvError> {
    let mut tasks = Vec::new();
    for (m, mat) in mats.iter().enumerate() {
        if mat.rows == 0
            || !mat.w.len().is_multiple_of(mat.rows)
            || mat.out_at + mat.rows > out.len()
        {
            return Err(GemvError::Shape);
        }
        let row_bytes = (mat.w.len() / mat.rows).max(1);
        let step = TASK_BYTES.div_ceil(row_bytes).clamp(1, mat.rows);
        let mut start = 0;
        while start < mat.rows {
            let end = (start + step).min(mat.rows);
            tasks.push((m, start, end));
            start = end;
        }
    }
    let ptr = OutPtr(out.as_mut_ptr());
    let failed = AtomicBool::new(false);
    let run = |i: usize| {
        let (m, start, end) = tasks[i];
        let mat = &mats[m];
        let row_bytes = mat.w.len() / mat.rows;
        // SAFETY: `out_at + rows <= out.len()` đã kiểm; các task không chồng hàng.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(ptr.get().add(mat.out_at + start), end - start)
        };
        let w = &mat.w[start * row_bytes..end * row_bytes];
        let result = match mat.input {
            MatInput::F32(x) => gemv(mat.ty, w, end - start, mat.cols, x, dst),
            MatInput::Q8k(act) => gemv_q8k(mat.ty, w, end - start, mat.cols, act, dst),
        };
        if result.is_err() {
            failed.store(true, Ordering::Relaxed);
        }
    };
    WorkerPool::with_current(|pool| match pool {
        Some(pool) => pool.join_n(tasks.len(), &run),
        None => (0..tasks.len()).for_each(run),
    });
    if failed.load(Ordering::Relaxed) {
        return Err(GemvError::Shape);
    }
    Ok(())
}

/// Top-k expert trên CPU: pha gate+up cho mọi expert, SwiGLU, rồi pha down.
/// Cộng theo thứ tự `picked` như `add_routed`.
#[allow(clippy::too_many_arguments)]
fn routed_batched(
    blobs: &[&[u8]],
    picked: &[u32],
    scales: &[f32],
    part_lens: &[usize],
    types: [GemvDType; 3],
    hidden: usize,
    inter: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), GemvError> {
    if blobs.len() != picked.len() {
        return Err(GemvError::Shape);
    }
    let jobs: Vec<RowMiss<'_>> = blobs
        .iter()
        .zip(picked)
        .map(|(&blob, &id)| RowMiss {
            row: 0,
            blob,
            scale: scales[id as usize],
        })
        .collect();
    routed_rows(&jobs, part_lens, types, (hidden, inter), &[x], out)
}

/// Một expert trượt của token `row`.
pub(crate) struct RowMiss<'a> {
    pub row: usize,
    pub blob: &'a [u8],
    pub scale: f32,
}

/// SwiGLU của từng expert trong `jobs` trên `xs[row]`, nhân `scale` rồi cộng vào hàng `row` của `out`
/// theo thứ tự `jobs`. Mỗi pha chạy một lượt trên pool cho mọi token, kết quả trùng bit với tính
/// riêng từng expert.
fn routed_rows(
    jobs: &[RowMiss<'_>],
    part_lens: &[usize],
    types: [GemvDType; 3],
    (hidden, inter): (usize, usize),
    xs: &[&[f32]],
    out: &mut [f32],
) -> Result<(), GemvError> {
    let k = jobs.len();
    if out.len() != xs.len() * hidden || jobs.iter().any(|job| job.row >= xs.len()) {
        return Err(GemvError::Shape);
    }
    let ews = jobs
        .iter()
        .map(|job| expert_weights_from_packed(job.blob, part_lens, hidden, inter))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| GemvError::Shape)?;
    let [gate_ty, up_ty, down_ty] = types;
    // Pha gate + up của mọi expert của một token đọc cùng một hàng x.
    let quantized = uses_q8k(gate_ty) && uses_q8k(up_ty);
    let mut shared = Vec::with_capacity(xs.len());
    for (row, x) in xs.iter().enumerate() {
        let used = quantized && jobs.iter().any(|job| job.row == row);
        shared.push(if used { Some(Q8kAct::new(x)?) } else { None });
    }
    let input = |row: usize| match &shared[row] {
        Some(act) => MatInput::Q8k(act),
        None => MatInput::F32(xs[row]),
    };
    let mut gu = vec![0f32; 2 * k * inter];
    let mats: Vec<Mat<'_>> = ews
        .iter()
        .enumerate()
        .flat_map(|(e, ew)| {
            let input = input(jobs[e].row);
            [
                Mat {
                    ty: gate_ty,
                    w: ew.gate,
                    rows: inter,
                    cols: hidden,
                    input,
                    out_at: 2 * e * inter,
                },
                Mat {
                    ty: up_ty,
                    w: ew.up,
                    rows: inter,
                    cols: hidden,
                    input,
                    out_at: (2 * e + 1) * inter,
                },
            ]
        })
        .collect();
    run_mats(&mats, &mut gu)?;
    let mut act = vec![0f32; k * inter];
    let mut quantized = uses_q8k(down_ty).then(|| Vec::with_capacity(k));
    for (e, a) in act.chunks_exact_mut(inter).enumerate() {
        let gate = &gu[2 * e * inter..(2 * e + 1) * inter];
        let up = &gu[(2 * e + 1) * inter..(2 * e + 2) * inter];
        a.copy_from_slice(gate);
        llmk_cpu::silu_inplace(a);
        for (a, u) in a.iter_mut().zip(up) {
            *a *= u;
        }
        // Mỗi expert có một hàng SwiGLU riêng, dùng chung cho mọi khúc down.
        if let Some(rows) = &mut quantized {
            rows.push(Q8kAct::new(a)?);
        }
    }
    let mut down = vec![0f32; k * hidden];
    let mats: Vec<Mat<'_>> = ews
        .iter()
        .enumerate()
        .map(|(e, ew)| Mat {
            ty: down_ty,
            w: ew.down,
            rows: hidden,
            cols: inter,
            input: match &quantized {
                Some(rows) => MatInput::Q8k(&rows[e]),
                None => MatInput::F32(&act[e * inter..(e + 1) * inter]),
            },
            out_at: e * hidden,
        })
        .collect();
    run_mats(&mats, &mut down)?;
    for (job, down) in jobs.iter().zip(down.chunks_exact(hidden)) {
        let row = &mut out[job.row * hidden..(job.row + 1) * hidden];
        for (slot, value) in row.iter_mut().zip(down) {
            *slot += job.scale * value;
        }
    }
    Ok(())
}

fn softmax(logits: &mut [f32]) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = super::math::exp32(*v - max);
        sum += *v;
    }
    if sum > 0.0 {
        for v in logits.iter_mut() {
            *v /= sum;
        }
    }
}
