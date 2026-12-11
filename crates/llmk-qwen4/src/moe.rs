//! MoE một lớp: router top-k, SwiGLU, shared expert (mốc 5).

use std::fmt;

use llmk_core::{ExpertKey, GgmlType, Session, SessionError};
use llmk_cpu::{GemvDType, GemvError, gemv, gemv_f32};

const TOPK_MAX: usize = 8;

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
            Self::Shape => f.write_str("MoE: kích thước không khớp"),
            Self::TopK => f.write_str("MoE: top-k vượt giới hạn"),
            Self::Session(err) => write!(f, "MoE: {err}"),
            Self::Layout => f.write_str("MoE: bố cục expert không khớp catalog"),
            Self::Dtype => f.write_str("MoE: kiểu lượng tử chưa có GEMV"),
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
    if part_lens.len() < 3 {
        return Err(MoeError::Layout);
    }
    let mut pos = 0usize;
    let mut slice_at = |len: usize| -> Result<&'a [u8], MoeError> {
        if pos + len > buf.len() {
            return Err(MoeError::Layout);
        }
        let s = &buf[pos..pos + len];
        pos += len;
        Ok(s)
    };
    let gate = slice_at(part_lens[0])?;
    let up = slice_at(part_lens[1])?;
    let down = slice_at(part_lens[2])?;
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
    let max = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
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

/// Trả về `top_k` chỉ số expert theo logit giảm dần, tie-break chỉ số nhỏ hơn trước.
pub fn top_k_indices(logits: &[f32], top_k: usize, out: &mut [u32]) -> Result<(), MoeError> {
    if top_k > TOPK_MAX || out.len() < top_k || top_k > logits.len() {
        return Err(MoeError::TopK);
    }
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(b))
    });
    for (slot, &idx) in order.iter().take(top_k).enumerate() {
        out[slot] = idx as u32;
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
    let mut gate = vec![0f32; intermediate];
    let mut up = vec![0f32; intermediate];
    gemv(ty, gate_w, intermediate, hidden, x, &mut gate)?;
    gemv(ty, up_w, intermediate, hidden, x, &mut up)?;
    for (g, u) in gate.iter_mut().zip(up.iter()) {
        let silu = *g / (1.0 + (-*g).exp());
        *g = silu * u;
    }
    gemv(ty, down_w, hidden, intermediate, &gate, out)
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
    gemv_f32(router, num_experts, hidden, x, &mut scratch_logits[..num_experts])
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

    for &eid in picked.iter().take(top_k) {
        let ew = routed[eid as usize];
        scratch_hidden.fill(0.0);
        let scale = scratch_logits[eid as usize];
        swiglu_f32(
            ew.gate,
            ew.up,
            ew.down,
            hidden,
            ew.intermediate,
            x,
            scratch_hidden,
        )
        .map_err(MoeError::Gemv)?;
        for (o, h) in out.iter_mut().zip(scratch_hidden.iter()) {
            *o += scale * h;
        }
    }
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
    gemv(ty, router, num_experts, hidden, x, &mut scratch_logits[..num_experts])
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

    for &eid in picked.iter().take(top_k) {
        let ew = routed[eid as usize];
        scratch_hidden.fill(0.0);
        let scale = scratch_logits[eid as usize];
        swiglu(
            ty,
            ew.gate,
            ew.up,
            ew.down,
            hidden,
            ew.intermediate,
            x,
            scratch_hidden,
        )
        .map_err(MoeError::Gemv)?;
        for (o, h) in out.iter_mut().zip(scratch_hidden.iter()) {
            *o += scale * h;
        }
    }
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
    gemv(ty, router, num_experts, hidden, x, &mut scratch_logits[..num_experts])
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
    for &eid in picked.iter().take(top_k) {
        let scale = scratch_logits[eid as usize];
        scratch_hidden.fill(0.0);
        session.with_expert(
            ExpertKey {
                layer,
                expert: eid,
            },
            |blob| {
                let ew = expert_weights_from_packed(blob, &part_lens, hidden, intermediate).map_err(
                    |e| SessionError::ExpertLayout(format!("{e}")),
                )?;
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
            },
        )?;
        for (o, h) in out.iter_mut().zip(scratch_hidden.iter()) {
            *o += scale * h;
        }
    }
    picked.sort_unstable();
    Ok(picked)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_row(slice: &[f32]) -> Vec<u8> {
        slice.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut v = [1.0f32, 2.0, 3.0];
        softmax(&mut v);
        let s: f32 = v.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        assert!(v[2] > v[1] && v[1] > v[0]);
    }

    #[test]
    fn top_k_rejects_overflow() {
        let logits = [0.0; 4];
        let mut out = [0u32; 2];
        assert!(top_k_indices(&logits, 9, &mut out).is_err());
        assert!(top_k_indices(&logits, 2, &mut [0u32; 1]).is_err());
    }

    #[test]
    fn moe_returns_sorted_expert_ids() {
        const H: usize = 2;
        const I: usize = 2;
        let router = f32_row(&[0.0, 1.0, 10.0, 0.0]);
        let zgate = f32_row(&[0.0; H * I]);
        let zup = f32_row(&[0.0; H * I]);
        let zdown = f32_row(&[0.0; I * H]);
        let zero = ExpertWeights {
            gate: &zgate,
            up: &zup,
            down: &zdown,
            intermediate: I,
            hidden: H,
        };
        let routed = [zero, zero];
        let shared = zero;
        let x = [1.0, 0.0];
        let mut out = [0.0; H];
        let mut logits = [0.0; 2];
        let mut scratch = [0.0; H];
        let picked = moe_layer_f32(
            &router,
            &routed,
            shared,
            2,
            2,
            H,
            &x,
            &mut out,
            &mut logits,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(picked, vec![0, 1]);
    }

    #[test]
    fn top_k_tie_breaks_by_index() {
        let logits = [1.0, 1.0, 0.5];
        let mut idx = [0u32; 2];
        top_k_indices(&logits, 2, &mut idx).unwrap();
        assert_eq!(idx[0], 0);
        assert_eq!(idx[1], 1);
    }

    #[test]
    fn tiny_moe_matches_manual_two_expert_paths() {
        const HIDDEN: usize = 2;
        const INTER: usize = 2;
        let router = f32_row(&[1.0, 0.0]);
        let shared_gate = f32_row(&[0.0; HIDDEN * INTER]);
        let shared_up = f32_row(&[0.0; HIDDEN * INTER]);
        let shared_down = f32_row(&[0.0; INTER * HIDDEN]);
        let gate0 = f32_row(&[8.0, 0.0, 0.0, 0.0]);
        let up0 = f32_row(&[1.0, 0.0, 1.0, 0.0]);
        let down0 = f32_row(&[1.0, 0.0, 0.0, 1.0]);
        let experts = [ExpertWeights {
            gate: &gate0,
            up: &up0,
            down: &down0,
            intermediate: INTER,
            hidden: HIDDEN,
        }];
        let shared = ExpertWeights {
            gate: &shared_gate,
            up: &shared_up,
            down: &shared_down,
            intermediate: INTER,
            hidden: HIDDEN,
        };
        let x = [1.0, 0.0];
        let mut out = [0.0; 2];
        let mut logits = [0.0; 1];
        let mut scratch = [0.0; 2];
        let picked = moe_layer_f32(
            &router,
            &experts,
            shared,
            1,
            1,
            HIDDEN,
            &x,
            &mut out,
            &mut logits,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(picked, vec![0]);
        assert!(out[0] > 0.5);
        assert!(out[1].abs() < 1e-5);
    }

    fn f32_mat(rows: usize, cols: usize, fill: impl Fn(usize, usize) -> f32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(rows * cols * 4);
        for r in 0..rows {
            for c in 0..cols {
                bytes.extend_from_slice(&fill(r, c).to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn moe_session_matches_preload_bit_exact_with_two_cache_slots() {
        use llmk_core::{GgmlType, OutValue, Session, TensorOut, write_gguf};
        use llmk_cpu::GemvDType;

        const H: usize = 2;
        const I: usize = 2;
        const E: usize = 4;
        const TOP: usize = 2;
        let slice = H * I * 4;

        let router = f32_mat(E, H, |e, c| match c {
            0 => match e {
                0 => 0.0,
                1 => 3.0,
                2 => 2.0,
                3 => 1.0,
                _ => 0.0,
            },
            1 => match e {
                0 => 0.0,
                1 => 0.5,
                2 => 3.0,
                3 => 2.0,
                _ => 0.0,
            },
            _ => 0.0,
        });
        let z = f32_mat(I, H, |_, _| 0.0);
        let shared_gate = z.clone();
        let shared_up = z.clone();
        let shared_down = z.clone();

        let mut gate_blocks = Vec::new();
        let mut up_blocks = Vec::new();
        let mut down_blocks = Vec::new();
        for e in 0..E {
            let strength = 4.0 + e as f32;
            gate_blocks.extend(f32_mat(I, H, |r, c| {
                if r == 0 && c == 0 {
                    strength
                } else {
                    0.0
                }
            }));
            up_blocks.extend(f32_mat(I, H, |r, c| if r == 0 && c == 0 { 1.0 } else { 0.0 }));
            down_blocks.extend(f32_mat(H, I, |r, c| if r == 0 && c == 0 { 1.0 } else { 0.0 }));
        }

        let meta = vec![
            ("llama.block_count".into(), OutValue::U32(1)),
            ("llama.expert_count".into(), OutValue::U32(E as u32)),
            ("llama.expert_used_count".into(), OutValue::U32(TOP as u32)),
        ];
        let tensors = vec![
            TensorOut {
                name: "blk.0.ffn_gate_inp.weight".into(),
                dims: vec![E as u64, H as u64],
                ty: GgmlType::F32,
                data: router.clone(),
            },
            TensorOut {
                name: "blk.0.ffn_gate_shexp.weight".into(),
                dims: vec![I as u64, H as u64],
                ty: GgmlType::F32,
                data: shared_gate,
            },
            TensorOut {
                name: "blk.0.ffn_up_shexp.weight".into(),
                dims: vec![I as u64, H as u64],
                ty: GgmlType::F32,
                data: shared_up,
            },
            TensorOut {
                name: "blk.0.ffn_down_shexp.weight".into(),
                dims: vec![H as u64, I as u64],
                ty: GgmlType::F32,
                data: shared_down,
            },
            TensorOut {
                name: "blk.0.ffn_gate_exps.weight".into(),
                dims: vec![(E * I * H) as u64],
                ty: GgmlType::F32,
                data: gate_blocks.clone(),
            },
            TensorOut {
                name: "blk.0.ffn_up_exps.weight".into(),
                dims: vec![(E * I * H) as u64],
                ty: GgmlType::F32,
                data: up_blocks.clone(),
            },
            TensorOut {
                name: "blk.0.ffn_down_exps.weight".into(),
                dims: vec![(E * H * I) as u64],
                ty: GgmlType::F32,
                data: down_blocks.clone(),
            },
        ];
        let bytes = write_gguf(&meta, &tensors).unwrap();
        let path = std::env::temp_dir().join(format!(
            "llmk-moe-ab-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();

        let pinned = router.len() as u64 + 3 * slice as u64;
        let per_expert = (3 * slice) as u64;
        let ram_two_slots = pinned + per_expert * 2 + 8;

        let geom = MoeGeom {
            hidden: H,
            intermediate: I,
            num_experts: E,
            top_k: TOP,
        };
        let names = MoeResidentNames {
            router: "blk.0.ffn_gate_inp.weight",
            shared_gate: "blk.0.ffn_gate_shexp.weight",
            shared_up: "blk.0.ffn_up_shexp.weight",
            shared_down: "blk.0.ffn_down_shexp.weight",
        };
        let x = [1.0, 0.0];
        let mut logits = [0.0; E];
        let mut scratch = [0.0; H];

        let mut routed = Vec::new();
        for e in 0..E {
            let base = e * slice;
            routed.push(ExpertWeights {
                gate: &gate_blocks[base..base + slice],
                up: &up_blocks[base..base + slice],
                down: &down_blocks[base..base + slice],
                intermediate: I,
                hidden: H,
            });
        }
        let zeros = f32_mat(I, H, |_, _| 0.0);
        let down_zeros = f32_mat(H, I, |_, _| 0.0);
        let shared = ExpertWeights {
            gate: &zeros,
            up: &zeros,
            down: &down_zeros,
            intermediate: I,
            hidden: H,
        };
        let mut preload = [0.0; H];
        let picked_a = moe_layer(
            GemvDType::F32,
            &router,
            &routed,
            shared,
            E,
            TOP,
            H,
            &x,
            &mut preload,
            &mut logits,
            &mut scratch,
        )
        .unwrap();

        let mut session =
            Session::open(&path, ram_two_slots, 0).expect("plan phải chạy với 2 slot");
        assert_eq!(session.plan().file.decision.slots, 2);
        let mut via_cache = [0.0; H];
        let picked_b = moe_layer_session(
            &mut session,
            0,
            GemvDType::F32,
            geom,
            names,
            &x,
            &mut via_cache,
            &mut logits,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(picked_a, picked_b);
        assert_eq!(preload.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), via_cache.iter().map(|v| v.to_bits()).collect::<Vec<_>>());

        assert_eq!(session.expert_cache().read_count(), TOP as u64);
        let mut logits2 = [0.0; E];
        let mut scratch2 = [0.0; H];
        let mut out2 = [0.0; H];
        let x_alt = [0.0, 1.0];
        let reads_before_alt = session.expert_cache().read_count();
        let _picked_alt = moe_layer_session(
            &mut session,
            0,
            GemvDType::F32,
            geom,
            names,
            &x_alt,
            &mut out2,
            &mut logits2,
            &mut scratch2,
        )
        .unwrap();
        assert!(session.expert_cache().read_count() > reads_before_alt);

        let _ = std::fs::remove_file(&path);
    }
}