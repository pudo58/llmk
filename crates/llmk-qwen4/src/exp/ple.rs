use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::deltanet::causal_conv;
use super::math::sigmoid;
use super::state::ExpState;
use super::tensor::{f32_named, gemv_named};
use crate::embedding::dequant_row;
use crate::norm::rms_norm;

/// Băm n-gram u64. `before` là token đã thấy, cũ nhất trước. EOS cắt từ chỗ đó trở về trước.
pub fn context(before: &[u32], current: u32, ngram: usize, eos: u32) -> Vec<u64> {
    let mut ctx = vec![current as u64; ngram.max(1)];
    let mut cut = false;
    for s in 1..ngram {
        let token = if cut {
            None
        } else if before.len() >= s {
            Some(before[before.len() - s])
        } else {
            None
        };
        cut = cut || token.is_none_or(|t| t == eos);
        ctx[s] = if cut {
            u64::from(eos)
        } else {
            u64::from(token.unwrap_or(eos))
        };
    }
    ctx
}

#[cfg(test)]
fn row_index(ctx: &[u64], n: usize, multipliers: &[u64], vocab: u64, offset: u64) -> u64 {
    let mut mixed = ctx[0].wrapping_mul(multipliers[0]);
    for j in 1..n {
        mixed ^= ctx[j].wrapping_mul(multipliers[j]);
    }
    mixed % vocab + offset
}

pub fn gather(
    session: &mut Session,
    cfg: &ExpConfig,
    before: &[u32],
    token: u32,
) -> Result<Vec<f32>, ExpError> {
    let ple = &cfg.ple;
    let ctx = context(before, token, ple.ngram, ple.eos);
    let mut rows = Vec::with_capacity(ple.heads);
    for n in 2..=ple.ngram {
        let base = (n - 2) * ple.per_gram;
        for g in 0..ple.per_gram {
            let h = base + g;
            let mut mixed = ctx[0].wrapping_mul(ple.multipliers[0]);
            for (token, mul) in ctx[1..n].iter().zip(ple.multipliers[1..n].iter()) {
                mixed ^= token.wrapping_mul(*mul);
            }
            let row = mixed % ple.vocabs[h] + ple.offsets[h];
            let row =
                u32::try_from(row).map_err(|_| ExpError::Layout("hàng PLE vượt u32".into()))?;
            rows.push(row);
        }
    }
    let (ty, row_bytes, table) = {
        let table = ple.table.clone();
        let tensor = session
            .index()
            .tensors
            .iter()
            .find(|t| t.name == table)
            .ok_or_else(|| ExpError::Layout(format!("thiếu {table}")))?;
        let axis = *tensor
            .dims
            .last()
            .ok_or_else(|| ExpError::Layout("PLE không có hàng".into()))?;
        let row_bytes = usize::try_from(tensor.nbytes / axis)
            .map_err(|_| ExpError::Layout("hàng PLE".into()))?;
        (tensor.ty, row_bytes, table)
    };
    let mut raw = vec![0u8; row_bytes * rows.len()];
    session.gather_tensor_rows(&table, &rows, &mut raw)?;
    let mut out = vec![0f32; ple.head_dim * rows.len()];
    for (i, chunk) in raw.chunks(row_bytes).enumerate() {
        let dst = &mut out[i * ple.head_dim..(i + 1) * ple.head_dim];
        dequant_row(ty, chunk, dst).map_err(|_| ExpError::Layout("giải nén hàng PLE".into()))?;
    }
    Ok(out)
}

pub fn apply(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    ple: &[f32],
) -> Result<(), ExpError> {
    let mut key = vec![0f32; cfg.hc * cfg.hidden];
    gemv_named(
        session,
        &format!("blk.{layer}.ple_key.weight"),
        ple,
        &mut key,
    )?;
    let mut value = vec![0f32; cfg.hidden];
    gemv_named(
        session,
        &format!("blk.{layer}.ple_value.weight"),
        ple,
        &mut value,
    )?;
    apply_kv(session, cfg, state, layer, &key, &value)
}

/// Key (`[n, hc * hidden]`) và value (`[n, hidden]`) PLE của cả lô.
pub type PleKv = (Vec<f32>, Vec<f32>);

/// Bước 7: key/value PLE (`ple_key`, `ple_value`) của cả lô prefill trong hai GEMM trên
/// card (`q4gemm8`/`q6gemm8`, từng vector trùng bit với GEMV). `None` khi thiếu PLE của
/// token nào đó hoặc ma trận không ở card (caller dùng `apply` từng token).
pub fn batch_kv(
    session: &Session,
    cfg: &ExpConfig,
    layer: usize,
    ples: &[Option<Vec<f32>>],
) -> Result<Option<PleKv>, ExpError> {
    let Some(cols) = ples.first().and_then(|p| p.as_ref()).map(Vec::len) else {
        return Ok(None);
    };
    let mut xs = Vec::with_capacity(ples.len() * cols);
    for p in ples {
        match p {
            Some(p) if p.len() == cols => xs.extend_from_slice(p),
            _ => return Ok(None),
        }
    }
    let width = cfg.hc * cfg.hidden;
    let key_w = session.resident_tensor(&format!("blk.{layer}.ple_key.weight"))?;
    let value_w = session.resident_tensor(&format!("blk.{layer}.ple_value.weight"))?;
    let mut keys = vec![0f32; ples.len() * width];
    let mut values = vec![0f32; ples.len() * cfg.hidden];
    if !crate::gpu::try_gemm_host(
        &[(key_w, width), (value_w, cfg.hidden)],
        cols,
        &xs,
        &mut [&mut keys, &mut values],
    )? {
        return Ok(None);
    }
    Ok(Some((keys, values)))
}

/// Norm của PLE lớp `layer`: (key, query, conv).
struct PleNorms {
    key: Vec<f32>,
    query: Vec<f32>,
    conv: Vec<f32>,
}

impl PleNorms {
    fn load(session: &Session, layer: usize) -> Result<Self, ExpError> {
        Ok(Self {
            key: f32_named(session, &format!("blk.{layer}.ple_norm_key.weight"))?,
            query: f32_named(session, &format!("blk.{layer}.ple_norm_query.weight"))?,
            conv: f32_named(session, &format!("blk.{layer}.ple_norm_conv.weight"))?,
        })
    }
}

/// Phần PLE chỉ phụ thuộc token này: gate theo residual, `gated` và `normed` (trước conv).
fn pre_conv(
    cfg: &ExpConfig,
    norms: &PleNorms,
    residual: &[f32],
    key: &[f32],
    value: &[f32],
    gated: &mut [f32],
    normed: &mut [f32],
) -> Result<(), ExpError> {
    let hidden = cfg.hidden;
    let hc = cfg.hc;
    let width = hc * hidden;
    if key.len() != width
        || value.len() != hidden
        || residual.len() != width
        || gated.len() != width
        || normed.len() != width
    {
        return Err(ExpError::Layout("PLE key/value lệch kích thước".into()));
    }
    let mut key_n = vec![0f32; width];
    for s in 0..hc {
        rms_norm(
            &key[s * hidden..(s + 1) * hidden],
            &norms.key[s * hidden..(s + 1) * hidden],
            cfg.eps,
            &mut key_n[s * hidden..(s + 1) * hidden],
        )?;
    }
    let mut query = vec![0f32; width];
    for s in 0..hc {
        rms_norm(
            &residual[s * hidden..(s + 1) * hidden],
            &norms.query[s * hidden..(s + 1) * hidden],
            cfg.eps,
            &mut query[s * hidden..(s + 1) * hidden],
        )?;
    }
    let scale = 1.0 / (hidden as f32).sqrt();
    let mut gates = vec![0f32; hc];
    for s in 0..hc {
        let mut dot = 0.0f32;
        for i in 0..hidden {
            dot += key_n[s * hidden + i] * query[s * hidden + i];
        }
        let score = dot * scale;
        let mag = score.abs().max(1e-6).sqrt();
        gates[s] = sigmoid(score.signum() * mag);
    }
    for s in 0..hc {
        for i in 0..hidden {
            gated[s * hidden + i] = value[i] * gates[s];
        }
    }
    for s in 0..hc {
        rms_norm(
            &gated[s * hidden..(s + 1) * hidden],
            &norms.conv[s * hidden..(s + 1) * hidden],
            cfg.eps,
            &mut normed[s * hidden..(s + 1) * hidden],
        )?;
    }
    Ok(())
}

/// Phần PLE theo thứ tự token: conv nhân quả (lịch sử PLE), SiLU, cộng vào `residual`.
fn conv_add(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    residual: &mut [f32],
    gated: &[f32],
    normed: &mut [f32],
) -> Result<(), ExpError> {
    let ple_slot = cfg
        .ple_layers
        .iter()
        .position(|id| *id == layer)
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không có PLE")))?;
    causal_conv(
        session,
        &format!("blk.{layer}.ple_conv1d.weight"),
        &mut state.ple_hist[ple_slot],
        normed,
        cfg.ple.conv_k,
        cfg.ple.ngram,
        true,
    )?;
    for v in normed.iter_mut() {
        *v = super::math::silu(*v);
    }
    for (slot, (g, c)) in residual.iter_mut().zip(gated.iter().zip(normed.iter())) {
        *slot += g + c;
    }
    Ok(())
}

/// Phần PLE sau hai GEMV: gate theo residual, conv nhân quả, cộng vào residual.
pub fn apply_kv(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    key: &[f32],
    value: &[f32],
) -> Result<(), ExpError> {
    let width = cfg.hc * cfg.hidden;
    let norms = PleNorms::load(session, layer)?;
    let mut gated = vec![0f32; width];
    let mut normed = vec![0f32; width];
    pre_conv(
        cfg,
        &norms,
        &state.residual,
        key,
        value,
        &mut gated,
        &mut normed,
    )?;
    let mut residual = std::mem::take(&mut state.residual);
    let done = conv_add(
        session,
        cfg,
        state,
        layer,
        &mut residual,
        &gated,
        &mut normed,
    );
    state.residual = residual;
    done
}

/// Bước 7: PLE của cả lô. `residuals` là `n` residual liền nhau (`hc * hidden` mỗi token,
/// sửa tại chỗ); phần riêng từng token chạy song song trên pool, conv nhân quả theo thứ tự
/// token. Cùng phép tính với `apply_kv` từng token.
pub fn apply_batch(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    keys: &[f32],
    values: &[f32],
    residuals: &mut [f32],
) -> Result<(), ExpError> {
    let hidden = cfg.hidden;
    let width = cfg.hc * hidden;
    let n = residuals.len() / width.max(1);
    if residuals.len() != n * width || keys.len() != n * width || values.len() != n * hidden {
        return Err(ExpError::Layout("PLE lô lệch kích thước".into()));
    }
    let norms = PleNorms::load(session, layer)?;
    let mut gated = vec![0f32; n * width];
    let mut normed = vec![0f32; n * width];
    let gated_ptr = super::ffn::OutPtr(gated.as_mut_ptr());
    let normed_ptr = super::ffn::OutPtr(normed.as_mut_ptr());
    let failed = std::sync::atomic::AtomicBool::new(false);
    let res: &[f32] = residuals;
    llmk_cpu::parallel_for(n, &|start, end| {
        for t in start..end {
            // SAFETY: token `t` chỉ ghi `gated`/`normed` đoạn `[t * width, (t + 1) * width)`;
            // các phần của pool không chồng nhau, hai buffer sống tới hết `parallel_for`.
            let (g, m) = unsafe {
                (
                    std::slice::from_raw_parts_mut(gated_ptr.get().add(t * width), width),
                    std::slice::from_raw_parts_mut(normed_ptr.get().add(t * width), width),
                )
            };
            let done = pre_conv(
                cfg,
                &norms,
                &res[t * width..(t + 1) * width],
                &keys[t * width..(t + 1) * width],
                &values[t * hidden..(t + 1) * hidden],
                g,
                m,
            );
            if done.is_err() {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(ExpError::Layout("PLE lô lỗi norm".into()));
    }
    // Conv nhân quả chỉ đọc `normed` của token cũ hơn (hoặc lịch sử trước lô), nên mọi token
    // tính song song; cùng thứ tự cộng với `causal_conv`.
    let ple_slot = cfg
        .ple_layers
        .iter()
        .position(|id| *id == layer)
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không có PLE")))?;
    let kernel = cfg.ple.conv_k;
    let dil = cfg.ple.ngram.max(1);
    let hist = kernel.saturating_sub(1) * dil;
    let init = state.ple_hist[ple_slot].clone();
    let raw = session.resident_tensor(&format!("blk.{layer}.ple_conv1d.weight"))?;
    if kernel == 0 || init.len() != hist * width || raw.len() < kernel * width * 2 {
        return Err(ExpError::Layout("PLE conv lô lệch kích thước".into()));
    }
    let w: Vec<f32> = raw[..kernel * width * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| llmk_cpu::f16_to_f32(u16::from_le_bytes(*b)))
        .collect();
    let normed_ref: &[f32] = &normed;
    let res_ptr = super::ffn::OutPtr(residuals.as_mut_ptr());
    llmk_cpu::parallel_for(n, &|start, end| {
        for t in start..end {
            // SAFETY: token `t` chỉ ghi residual đoạn `[t * width, (t + 1) * width)`; các phần
            // của pool không chồng nhau, `residuals` sống tới hết `parallel_for`.
            let res =
                unsafe { std::slice::from_raw_parts_mut(res_ptr.get().add(t * width), width) };
            for c in 0..width {
                let mut sum = 0.0f32;
                for k in 0..kernel {
                    let lag = (kernel - 1 - k) * dil;
                    let sample = if lag <= t {
                        normed_ref[(t - lag) * width + c]
                    } else {
                        init[(hist + t - lag) * width + c]
                    };
                    sum += w[k + kernel * c] * sample;
                }
                res[c] += gated[t * width + c] + super::math::silu(sum);
            }
        }
    });
    let mut next = vec![0f32; hist * width];
    for j in 0..hist {
        let row = if n + j >= hist {
            &normed[(n + j - hist) * width..(n + j - hist + 1) * width]
        } else {
            &init[(n + j) * width..(n + j + 1) * width]
        };
        next[j * width..(j + 1) * width].copy_from_slice(row);
    }
    state.ple_hist[ple_slot] = next;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_tokens_and_recent_eos_become_pad() {
        let eos = 248044u32;
        let ctx = context(&[], 5, 3, eos);
        assert_eq!(ctx, vec![5, u64::from(eos), u64::from(eos)]);
        let ctx = context(&[9, eos], 7, 3, eos);
        assert_eq!(ctx, vec![7, u64::from(eos), u64::from(eos)]);
        let ctx = context(&[eos, 3], 7, 3, eos);
        assert_eq!(ctx, vec![7, 3, u64::from(eos)]);
    }

    #[test]
    fn hash_wraps_like_u64() {
        let m = [23703573157769u64, 20109073645365, 8052911324071];
        let ctx = context(&[], 5, 3, 248044);
        assert_eq!(row_index(&ctx, 2, &m, 10000019, 0), 4_616_835);
        let big = context(&[], 4_000_000_000, 3, 248044);
        let mixed = 4_000_000_000u64.wrapping_mul(m[0]) ^ 248044u64.wrapping_mul(m[1]);
        assert_eq!(row_index(&big, 2, &m, u64::MAX, 0), mixed);
    }
}
