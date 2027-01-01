use std::sync::atomic::{AtomicBool, Ordering};

use llmk_core::{ExpertKey, Session, SessionError, ShareRam};
use llmk_cpu::{
    GemvDType, GemvError, Q8kAct, Q80Act, WorkerPool, gemv, gemv_mxfp4, gemv_q8k, uses_q8k,
    uses_q80,
};

use super::ExpError;
use super::config::ExpConfig;
use super::copy_plan::{
    Admission, Decision, DecodeCache, MissPath, admit, admit_window, insert_budget, is_hot,
    miss_path, x_contiguous,
};
use super::math::sigmoid;
use super::weights::{FfnOss, FfnWeights, SharedWeights};
use crate::moe::{add_routed, expert_weights_from_packed, swiglu_parts, top_k_indices};
use llmk_consts::decoder::exp::ffn::{
    GROUP_LEGACY, GROUP_SKIP, MOE_LAYER_MAX, ROUTE_SLOTS, ROUTE_WORDS, TASK_BYTES,
};

mod step;
pub use step::*;
mod step_dev;
mod token;
pub(crate) use step_dev::*;
use token::*;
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
mod dense;
pub(crate) use dense::*;
mod prefetch;
pub(crate) use prefetch::*;
mod flow;
pub(crate) use flow::*;
mod cold_host;
mod prewarm;
mod relay;
pub(crate) use cold_host::side_len;
use cold_host::*;
pub(crate) use prewarm::*;
pub(crate) use relay::*;
mod foresee;
mod heat;
mod host_rows;
mod oss;
pub(crate) use heat::Heat;
pub(crate) use host_rows::*;
pub(crate) use oss::*;
mod router;
pub(crate) use router::*;

#[cfg(test)]
mod routed_tests;

/// Bước B: expert trượt có từ `LLMK_GPU_MOE_MMA_MIN` token của lô (mặc định 16, đo trên RTX 4060)
/// chạy GEMM FP16 Tensor Core trên card. 0 là tắt.
fn mma_min() -> usize {
    use std::sync::OnceLock;
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| llmk_env::GPU_MOE_MMA_MIN.parse().unwrap_or(16))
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
    /// Phần thô và phần dư (`Q8kAct::split`).
    Fine(&'a [Q8kAct; 2]),
    Q80(&'a Q80Act),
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
            MatInput::Fine([coarse, rest]) => {
                let mut more = vec![0f32; end - start];
                gemv_q8k(mat.ty, w, end - start, mat.cols, coarse, dst)
                    .and_then(|()| gemv_q8k(mat.ty, w, end - start, mat.cols, rest, &mut more))
                    .map(|()| dst.iter_mut().zip(&more).for_each(|(d, m)| *d += m))
            }
            MatInput::Q80(act) => gemv_mxfp4(w, end - start, act, dst),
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
    oss: Option<&FfnOss>,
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
            bias: oss.map(|oss| oss.expert(id as usize)),
        })
        .collect();
    routed_rows(&jobs, part_lens, types, (hidden, inter), &[x], out, false)
}

/// Một expert trượt của token `row`.
pub(crate) struct RowMiss<'a> {
    pub row: usize,
    pub blob: &'a [u8],
    pub scale: f32,
    /// Bias gate, up, down của `gpt-oss`; có thì SwiGLU là loại có chặn.
    pub bias: Option<[&'a [f32]; 3]>,
}

/// Một hàng activation đã lượng tử theo kiểu của trọng số.
enum Act {
    Q8k(Q8kAct),
    Fine(Box<[Q8kAct; 2]>),
    Q80(Q80Act),
}

impl Act {
    /// `None`: kiểu này nhân thẳng với f32.
    fn of(ty: GemvDType, x: &[f32], fine: bool) -> Result<Option<Self>, GemvError> {
        Ok(if uses_q8k(ty) && fine {
            Some(Self::Fine(Box::new(Q8kAct::split(x)?)))
        } else if uses_q8k(ty) {
            Some(Self::Q8k(Q8kAct::new(x)?))
        } else if uses_q80(ty) {
            Some(Self::Q80(Q80Act::new(x)?))
        } else {
            None
        })
    }

    fn input(&self) -> MatInput<'_> {
        match self {
            Self::Q8k(act) => MatInput::Q8k(act),
            Self::Fine(acts) => MatInput::Fine(acts),
            Self::Q80(act) => MatInput::Q80(act),
        }
    }
}

/// SwiGLU của `gpt-oss`: `gate` và `up` đã cộng bias, kết quả ở `gate`.
fn clamped_glu(gate: &mut [f32], up: &[f32]) {
    const LIMIT: f32 = 7.0;
    const SLOPE: f32 = 1.702;
    let mut open: Vec<f32> = gate.iter().map(|g| SLOPE * g.min(LIMIT)).collect();
    llmk_cpu::sigmoid_inplace(&mut open);
    for ((g, o), u) in gate.iter_mut().zip(open).zip(up) {
        *g = g.min(LIMIT) * o * (u.clamp(-LIMIT, LIMIT) + 1.0);
    }
}

/// SwiGLU của từng expert trong `jobs` trên `xs[row]`, nhân `scale` rồi cộng vào hàng `row` của `out`
/// theo thứ tự `jobs`. Mỗi pha chạy một lượt trên pool cho mọi token, kết quả trùng bit với tính
/// riêng từng expert. `fine`: activation 16 bit thay vì 8 bit, cho lô đọc prompt.
fn routed_rows(
    jobs: &[RowMiss<'_>],
    part_lens: &[usize],
    types: [GemvDType; 3],
    (hidden, inter): (usize, usize),
    xs: &[&[f32]],
    out: &mut [f32],
    fine: bool,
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
    let one_type = gate_ty == up_ty || uses_q8k(gate_ty) && uses_q8k(up_ty);
    let mut shared = Vec::with_capacity(xs.len());
    for (row, x) in xs.iter().enumerate() {
        let used = one_type && jobs.iter().any(|job| job.row == row);
        shared.push(if used {
            Act::of(gate_ty, x, fine)?
        } else {
            None
        });
    }
    let input = |row: usize| match &shared[row] {
        Some(act) => act.input(),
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
    let mut quantized = Vec::with_capacity(k);
    for (e, a) in act.chunks_exact_mut(inter).enumerate() {
        let (gate, up) = gu[2 * e * inter..(2 * e + 2) * inter].split_at_mut(inter);
        a.copy_from_slice(gate);
        if let Some([gate, more, _]) = jobs[e].bias {
            a.iter_mut().zip(gate).for_each(|(a, b)| *a += b);
            up.iter_mut().zip(more).for_each(|(u, b)| *u += b);
            clamped_glu(a, up);
        } else {
            llmk_cpu::silu_inplace(a);
            for (a, u) in a.iter_mut().zip(up) {
                *a *= *u;
            }
        }
        // Mỗi expert có một hàng SwiGLU riêng, dùng chung cho mọi khúc down.
        quantized.push(Act::of(down_ty, a, fine)?);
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
            input: match &quantized[e] {
                Some(act) => act.input(),
                None => MatInput::F32(&act[e * inter..(e + 1) * inter]),
            },
            out_at: e * hidden,
        })
        .collect();
    run_mats(&mats, &mut down)?;
    for (job, down) in jobs.iter().zip(down.chunks_exact_mut(hidden)) {
        if let Some([_, _, bias]) = job.bias {
            down.iter_mut().zip(bias).for_each(|(d, b)| *d += b);
        }
        let row = &mut out[job.row * hidden..(job.row + 1) * hidden];
        for (slot, value) in row.iter_mut().zip(down) {
            *slot += job.scale * *value;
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
