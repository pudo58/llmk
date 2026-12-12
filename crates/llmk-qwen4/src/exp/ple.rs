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
    let hidden = cfg.hidden;
    let hc = cfg.hc;
    let width = hc * hidden;
    let mut key = vec![0f32; width];
    gemv_named(
        session,
        &format!("blk.{layer}.ple_key.weight"),
        ple,
        &mut key,
    )?;
    let key_norm = f32_named(session, &format!("blk.{layer}.ple_norm_key.weight"))?;
    let mut key_n = vec![0f32; width];
    for s in 0..hc {
        rms_norm(
            &key[s * hidden..(s + 1) * hidden],
            &key_norm[s * hidden..(s + 1) * hidden],
            cfg.eps,
            &mut key_n[s * hidden..(s + 1) * hidden],
        )?;
    }
    let query_norm = f32_named(session, &format!("blk.{layer}.ple_norm_query.weight"))?;
    let mut query = vec![0f32; width];
    for s in 0..hc {
        rms_norm(
            &state.residual[s * hidden..(s + 1) * hidden],
            &query_norm[s * hidden..(s + 1) * hidden],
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
    let mut value = vec![0f32; hidden];
    gemv_named(
        session,
        &format!("blk.{layer}.ple_value.weight"),
        ple,
        &mut value,
    )?;
    let mut gated = vec![0f32; width];
    for s in 0..hc {
        for i in 0..hidden {
            gated[s * hidden + i] = value[i] * gates[s];
        }
    }
    let conv_norm = f32_named(session, &format!("blk.{layer}.ple_norm_conv.weight"))?;
    let mut normed = vec![0f32; width];
    for s in 0..hc {
        rms_norm(
            &gated[s * hidden..(s + 1) * hidden],
            &conv_norm[s * hidden..(s + 1) * hidden],
            cfg.eps,
            &mut normed[s * hidden..(s + 1) * hidden],
        )?;
    }
    let ple_slot = cfg
        .ple_layers
        .iter()
        .position(|id| *id == layer)
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không có PLE")))?;
    causal_conv(
        session,
        &format!("blk.{layer}.ple_conv1d.weight"),
        &mut state.ple_hist[ple_slot],
        &mut normed,
        cfg.ple.conv_k,
        cfg.ple.ngram,
        true,
    )?;
    for v in &mut normed {
        *v = super::math::silu(*v);
    }
    for (slot, (g, c)) in state
        .residual
        .iter_mut()
        .zip(gated.iter().zip(normed.iter()))
    {
        *slot += g + c;
    }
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
