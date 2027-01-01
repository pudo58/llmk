use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

use llmk_core::Session;

use super::ExpError;
use super::config::{ExpConfig, PleMeta};
use super::deltanet::causal_conv;
use super::math::sigmoid;
use super::state::ExpState;
use super::tensor::{Matrix, f32_named};
use crate::embedding::dequant_row;
use crate::norm::rms_norm;

mod run;
mod token;
pub(crate) use run::PleRun;
pub(crate) use token::PleToken;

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

/// Thêm hàng bảng PLE của `token` (sau `before`) vào `rows`: `heads` hàng, n-gram 2 trước.
fn push_rows(
    ple: &PleMeta,
    before: &[u32],
    token: u32,
    rows: &mut Vec<u32>,
) -> Result<(), ExpError> {
    let ctx = context(before, token, ple.ngram, ple.eos);
    for n in 2..=ple.ngram {
        let base = (n - 2) * ple.per_gram;
        for g in 0..ple.per_gram {
            let h = base + g;
            let mut mixed = ctx[0].wrapping_mul(ple.multipliers[0]);
            for (token, mul) in ctx[1..n].iter().zip(ple.multipliers[1..n].iter()) {
                mixed ^= token.wrapping_mul(*mul);
            }
            let row = mixed % ple.vocabs[h] + ple.offsets[h];
            let row = u32::try_from(row).map_err(|_| {
                ExpError::Layout(llmk_env::tr!("hàng PLE vượt u32", "PLE row exceeds u32").into())
            })?;
            rows.push(row);
        }
    }
    Ok(())
}

/// `LLMK_PROFILE`: thời gian gom hàng PLE (ns: băm, tra cache, đọc file, giải nén) và số hàng
/// trượt row cache (đọc qua handle file; có thể vẫn trúng page cache của hệ điều hành), cộng dồn
/// cho cả tiến trình kể từ lần đọc trước.
static GATHER_NS: AtomicU64 = AtomicU64::new(0);
static GATHER_ROWS: AtomicU64 = AtomicU64::new(0);

/// `(ms, số hàng trượt row cache)` của các lần gom hàng PLE kể từ lần gọi trước.
pub(crate) fn gather_take() -> (f64, u64) {
    (
        GATHER_NS.swap(0, Relaxed) as f64 / 1e6,
        GATHER_ROWS.swap(0, Relaxed),
    )
}

/// Vector PLE (`heads × head_dim`) của từng token trong `tokens`; token thứ i đứng sau
/// `before` và `tokens[..i]`. Mọi hàng của cả lô đi qua một lần `gather_rows`: mỗi hàng
/// phân biệt đọc một lần, hàng thiếu đọc song song.
/// Byte giống hệt gom từng token.
pub fn gather_many(
    session: &mut Session,
    table: llmk_core::GatherPlan,
    cfg: &ExpConfig,
    before: &[u32],
    tokens: &[u32],
) -> Result<Vec<Vec<f32>>, ExpError> {
    gather_while(
        session,
        table,
        cfg,
        before,
        tokens,
        None,
        None::<fn(&mut Session) -> Result<(), ExpError>>,
    )
}

/// Bắt đầu đọc trước mọi hàng PLE của lô; `ends` là token cuối (không gồm) của từng đoạn sẽ gom.
pub(super) fn read_ahead(
    session: &mut Session,
    table: llmk_core::GatherPlan,
    cfg: &ExpConfig,
    before: &[u32],
    tokens: &[u32],
    ends: &[usize],
) -> Result<Option<llmk_core::RowAhead>, ExpError> {
    let rows = batch_rows(&cfg.ple, before, tokens)?;
    let mut from = 0;
    let parts: Vec<Vec<u32>> = ends
        .iter()
        .map(|&end| {
            let part = rows[from * cfg.ple.heads..end * cfg.ple.heads].to_vec();
            from = end;
            part
        })
        .collect();
    Ok(table.read_ahead(session, &parts))
}

/// Khi lớp đầu không đọc bảng PLE, chạy lớp đó trong lúc nhóm đọc gom hàng. `ahead` là lượt
/// `read_ahead` và số thứ tự đoạn của `tokens` trong nó.
#[allow(clippy::type_complexity)]
pub(super) fn gather_while(
    session: &mut Session,
    table: llmk_core::GatherPlan,
    cfg: &ExpConfig,
    before: &[u32],
    tokens: &[u32],
    ahead: Option<(&llmk_core::RowAhead, usize)>,
    work: Option<impl FnOnce(&mut Session) -> Result<(), ExpError>>,
) -> Result<Vec<Vec<f32>>, ExpError> {
    let started = std::time::Instant::now();
    let ple = &cfg.ple;
    let rows = batch_rows(ple, before, tokens)?;
    let (ty, row_bytes) = (table.ty(), table.row_bytes());
    let mut raw = vec![0u8; row_bytes * rows.len()];
    let moved = if let Some(work) = work {
        let (bytes, done) = table.gather_while(session, &rows, &mut raw, ahead, work)?;
        done?;
        bytes
    } else {
        session.gather_rows(table, &rows, &mut raw)?
    };
    let per = ple.heads * ple.head_dim;
    let mut out = Vec::with_capacity(tokens.len());
    for chunk in raw.chunks(row_bytes * ple.heads.max(1)) {
        let mut vec = vec![0f32; per];
        for (i, row) in chunk.chunks(row_bytes).enumerate() {
            let dst = &mut vec[i * ple.head_dim..(i + 1) * ple.head_dim];
            dequant_row(ty, row, dst).map_err(|_| {
                ExpError::Layout(llmk_env::tr!("giải nén hàng PLE", "PLE row decompression").into())
            })?;
        }
        out.push(vec);
    }
    out.resize_with(tokens.len(), || vec![0f32; per]);
    GATHER_NS.fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    GATHER_ROWS.fetch_add(moved / row_bytes.max(1) as u64, Relaxed);
    Ok(out)
}

/// Hàng bảng PLE của cả lô, `heads` hàng mỗi token theo thứ tự token.
fn batch_rows(ple: &PleMeta, before: &[u32], tokens: &[u32]) -> Result<Vec<u32>, ExpError> {
    let mut rows = Vec::with_capacity(ple.heads * tokens.len());
    // `context` chỉ nhìn `ngram - 1` token trước, nên chỉ chép chừng đó (decode có `before`
    // là cả lịch sử chuỗi).
    let keep = before.len().saturating_sub(ple.ngram.saturating_sub(1));
    let mut prefix = before[keep..].to_vec();
    for &token in tokens {
        push_rows(ple, &prefix, token, &mut rows)?;
        prefix.push(token);
    }
    Ok(rows)
}

pub struct PleWeights {
    key: Matrix,
    value: Matrix,
    norms: PleNorms,
    conv: Vec<f32>,
    pub(super) slot: usize,
}

impl PleWeights {
    pub fn load(session: &Session, layer: usize, slot: usize) -> Result<Self, ExpError> {
        Ok(Self {
            key: Matrix::load(session, &format!("blk.{layer}.ple_key.weight"))?,
            value: Matrix::load(session, &format!("blk.{layer}.ple_value.weight"))?,
            norms: PleNorms::load(session, layer)?,
            conv: f32_named(session, &format!("blk.{layer}.ple_conv1d.weight"))?,
            slot,
        })
    }
}

pub fn apply(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    weights: &PleWeights,
    ple: &[f32],
) -> Result<(), ExpError> {
    let (key, value) = token_kv(session, cfg, weights, ple)?;
    apply_kv(cfg, state, weights, &key, &value)
}

/// Key và value PLE của một token, một lần đợi card.
pub(crate) fn token_kv(
    session: &Session,
    cfg: &ExpConfig,
    weights: &PleWeights,
    ple: &[f32],
) -> Result<PleKv, ExpError> {
    let mut key = vec![0f32; cfg.hc * cfg.hidden];
    let mut value = vec![0f32; cfg.hidden];
    let mats = [weights.key, weights.value];
    super::tensor::gemv_many(session, &mats, ple, &mut [&mut key, &mut value])?;
    Ok((key, value))
}

/// Key (`[n, hc * hidden]`) và value (`[n, hidden]`) PLE của cả lô.
pub type PleKv = (Vec<f32>, Vec<f32>);

/// Bước 7: key/value PLE (`ple_key`, `ple_value`) của cả lô prefill trong hai GEMM trên
/// card (`q4gemmr`/`q6gemm8`, từng vector trùng bit với GEMV). `None` khi thiếu PLE của
/// token nào đó hoặc ma trận không ở card (caller dùng `apply` từng token).
pub fn batch_kv(
    session: &Session,
    cfg: &ExpConfig,
    weights: &PleWeights,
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
    kv_rows(session, cfg, weights, &xs, ples.len())
}

/// Hai GEMM key/value PLE cho `m` vector liền nhau trong `xs` (`[m, cols]`). `None` khi ma
/// trận không ở card.
fn kv_rows(
    session: &Session,
    cfg: &ExpConfig,
    weights: &PleWeights,
    xs: &[f32],
    m: usize,
) -> Result<Option<PleKv>, ExpError> {
    let cols = xs.len() / m.max(1);
    let width = cfg.hc * cfg.hidden;
    let key_w = weights.key.bytes(session);
    let value_w = weights.value.bytes(session);
    let mut keys = vec![0f32; m * width];
    let mut values = vec![0f32; m * cfg.hidden];
    if !crate::gpu::try_gemm_host(
        &[(key_w, width), (value_w, cfg.hidden)],
        cols,
        xs,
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
        return Err(ExpError::Layout(
            llmk_env::tr!(
                "PLE key/value lệch kích thước",
                "PLE key/value size mismatch"
            )
            .into(),
        ));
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
    cfg: &ExpConfig,
    state: &mut ExpState,
    weights: &PleWeights,
    residual: &mut [f32],
    gated: &[f32],
    normed: &mut [f32],
) -> Result<(), ExpError> {
    let ple_slot = weights.slot;
    causal_conv(
        &weights.conv,
        &mut state.ple_hist[ple_slot],
        normed,
        cfg.ple.conv_k,
        cfg.ple.ngram,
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
    cfg: &ExpConfig,
    state: &mut ExpState,
    weights: &PleWeights,
    key: &[f32],
    value: &[f32],
) -> Result<(), ExpError> {
    let width = cfg.hc * cfg.hidden;
    let norms = &weights.norms;
    let mut gated = vec![0f32; width];
    let mut normed = vec![0f32; width];
    pre_conv(
        cfg,
        norms,
        &state.residual,
        key,
        value,
        &mut gated,
        &mut normed,
    )?;
    let mut residual = std::mem::take(&mut state.residual);
    let done = conv_add(cfg, state, weights, &mut residual, &gated, &mut normed);
    state.residual = residual;
    done
}

/// Bước 7: PLE của cả lô. `residuals` là `n` residual liền nhau (`hc * hidden` mỗi token,
/// sửa tại chỗ); phần riêng từng token chạy song song trên pool, conv nhân quả theo thứ tự
/// token. Cùng phép tính với `apply_kv` từng token.
pub fn apply_batch(
    cfg: &ExpConfig,
    state: &mut ExpState,
    weights: &PleWeights,
    keys: &[f32],
    values: &[f32],
    residuals: &mut [f32],
    rows: &mut [super::state::StateMark],
) -> Result<(), ExpError> {
    let hidden = cfg.hidden;
    let width = cfg.hc * hidden;
    let n = residuals.len() / width.max(1);
    if residuals.len() != n * width || keys.len() != n * width || values.len() != n * hidden {
        return Err(ExpError::Layout(
            llmk_env::tr!("PLE lô lệch kích thước", "PLE batch size mismatch").into(),
        ));
    }
    let norms = &weights.norms;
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
                norms,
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
        return Err(ExpError::Layout(
            llmk_env::tr!("PLE lô lỗi norm", "PLE batch norm failed").into(),
        ));
    }
    // Conv nhân quả chỉ đọc `normed` của token cũ hơn (hoặc lịch sử trước lô), nên mọi token
    // tính song song; cùng thứ tự cộng với `causal_conv`.
    let ple_slot = weights.slot;
    let kernel = cfg.ple.conv_k;
    let dil = cfg.ple.ngram.max(1);
    let hist = kernel.saturating_sub(1) * dil;
    let init = state.ple_hist[ple_slot].clone();
    let w = &weights.conv;
    if kernel == 0 || init.len() != hist * width || w.len() < kernel * width {
        return Err(ExpError::Layout(
            llmk_env::tr!(
                "PLE conv lô lệch kích thước",
                "PLE batch conv size mismatch"
            )
            .into(),
        ));
    }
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
    // Lịch sử sau a hàng là cửa sổ cuối của [init | normed[..a]].
    for (t, row) in rows.iter_mut().enumerate() {
        let dst = &mut row.ple_hist[ple_slot];
        let end = (t + 1) * width;
        dst.clear();
        dst.extend_from_slice(&init[end.min(init.len())..]);
        dst.extend_from_slice(&normed[end.saturating_sub(init.len())..end]);
    }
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
mod tests;
