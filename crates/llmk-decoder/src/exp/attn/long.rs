//! Attention của chuỗi rất dài (`exp/long.rs`): đọc theo lô, và chọn khối cho token đang viết.

use llmk_consts::decoder::exp::long::RING;

use super::super::long::{LongSlot, Pool};
use super::*;
use crate::gpu::{FillBox, PackedRows};

/// Nối khoá indexer thô (128 số mỗi vị trí) và chốt các khối vừa đủ.
fn push_keys(
    cfg: &ExpConfig,
    w: &AttnWeights,
    slot: &mut LongSlot,
    keys: &[f32],
) -> Result<(), ExpError> {
    let compress = w.plan.compress;
    let norm = &w.indexer()?.k_norm;
    slot.raw.extend_from_slice(keys);
    let whole = slot.raw.len() / 128 / compress;
    let first = slot.index.len();
    let raw = &slot.raw[..];
    let block = |i: usize, out: &mut [f32]| -> Result<(), ExpError> {
        let mut mean = [0f32; 128];
        for key in raw[i * compress * 128..][..compress * 128]
            .as_chunks::<128>()
            .0
        {
            for (sum, v) in mean.iter_mut().zip(key) {
                *sum += v;
            }
        }
        for v in &mut mean {
            *v /= compress as f32;
        }
        rms_norm(&mean, norm, cfg.eps, out)?;
        let pos = ((first + i) * compress) as u32;
        imrope(out, pos, cfg.rope_dim, cfg.rope_base, cfg.rope_sections);
        Ok(())
    };
    for key in fill_rows(whole, 128, &block)?.as_chunks::<128>().0 {
        slot.index.push(key);
    }
    slot.raw.drain(..whole * compress * 128);
    Ok(())
}

type Make<'a> = &'a (dyn Fn(usize, &mut [f32]) -> Result<(), ExpError> + Sync);

/// `rows` hàng `width` số, mỗi hàng do `make(i, hàng)` ghi. Nhiều hàng thì chia cho các luồng.
fn fill_rows(rows: usize, width: usize, make: Make<'_>) -> Result<Vec<f32>, ExpError> {
    let mut out = vec![0f32; rows * width];
    if rows < 64 {
        for (i, row) in out.chunks_exact_mut(width).enumerate() {
            make(i, row)?;
        }
        return Ok(out);
    }
    let at = out.as_mut_ptr() as usize;
    let failed = std::sync::OnceLock::new();
    llmk_cpu::parallel_for(rows, &|from, to| {
        for i in from..to {
            // SAFETY: `i < rows` nên hàng nằm trong `out`; mỗi `i` chỉ một luồng ghi.
            let row =
                unsafe { std::slice::from_raw_parts_mut((at as *mut f32).add(i * width), width) };
            if let Err(err) = make(i, row) {
                let _ = failed.set(err);
            }
        }
    });
    failed.into_inner().map_or(Ok(out), Err)
}

/// Các vị trí của những khối được chọn, và phần đuôi chưa đủ khối.
fn spread(blocks: &[u32], n_pos: usize, compress: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity((blocks.len() + 1) * compress);
    for &block in blocks {
        let start = block * compress as u32;
        out.extend(start..start + compress as u32);
    }
    out.extend((n_pos / compress * compress) as u32..n_pos as u32);
    out
}

/// Chuyển K/V và khoá của một lớp từ dạng thường.
pub(crate) fn lengthen(
    cfg: &ExpConfig,
    state: &mut ExpState,
    slot: usize,
    w: &AttnWeights,
) -> Result<LongSlot, ExpError> {
    let mut long = LongSlot::default();
    long.push(&state.k_cache[slot], &state.v_cache[slot]);
    push_keys(cfg, w, &mut long, &state.idx_k[slot])?;
    for rows in [
        &mut state.k_cache[slot],
        &mut state.v_cache[slot],
        &mut state.k_lanes[slot],
        &mut state.idx_k[slot],
        &mut state.idx_blk[slot],
        &mut state.idx_lanes[slot],
    ] {
        *rows = Vec::new();
    }
    Ok(long)
}

/// Như `dense_batch` cho chuỗi dài. K/V cũ của lớp lên card trong lúc CPU chọn khối.
#[allow(clippy::too_many_arguments)]
pub(crate) fn long_batch(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    layer: usize,
    w: &AttnWeights,
    plan: &mut crate::gpu::DenseBatch,
    rope: &mut Option<(usize, Vec<f32>)>,
    x: u64,
    out: u64,
    n: usize,
    inject: (u64, &mut [f32]),
) -> Result<KvLate, ExpError> {
    let gone = || {
        ExpError::Layout(llmk_env::text!(
            "attention lớp {layer} của chuỗi dài rời card",
            "attention of layer {layer} for the long sequence left the card"
        ))
    };
    let (Some(slot), Some(long)) = (state.attn_slot[layer], &mut state.long) else {
        return Err(gone());
    };
    let long = &mut long.slots[slot];
    let base = long.len();
    let compress = w.plan.compress;
    let t0 = cfg.indexer_topk.saturating_sub(base).min(n);
    let since = std::time::Instant::now();
    // Chép K/V trước khi đợi card: phần này chạy gối lên việc card đang làm.
    let rows = PackedRows {
        count: base,
        row: &|at| long.row(at),
    };
    crate::gpu::long_load(slot, rows, n)?;
    let mut keys = vec![0.; n * 128];
    let mut q = vec![0.; (n - t0) * 512];
    let key_w = w.idx_k.ok_or_else(gone)?.bytes(session);
    let query_w = w.indexer()?.q.bytes(session);
    let run = |weights: &[(&[u8], usize)], at: usize, ys: &mut [&mut [f32]]| {
        let from = (x + at as u64 * 8192, 2048, n - at);
        crate::gpu::try_gemv_rows_dev(weights, 2048, from, ys)
    };
    let ran = if t0 == 0 {
        let both = [(key_w, 128), (query_w, 512)];
        run(&both, 0, &mut [&mut keys, &mut q])?
    } else {
        run(&[(key_w, 128)], 0, &mut [&mut keys])?
            && (t0 == n || run(&[(query_w, 512)], t0, &mut [&mut q])?)
    };
    if !ran {
        return Err(gone());
    }
    crate::gpu::dev_read(inject.0, inject.1)?;
    push_keys(cfg, w, long, &keys)?;
    let norm = &w.indexer()?.q_norm;
    let query = |i: usize, out: &mut [f32]| {
        out.copy_from_slice(&q[i * 512..(i + 1) * 512]);
        indexer_query(cfg, out, norm, (base + t0 + i) as u32)
    };
    if t0 < n {
        // Chỉ sai cỡ mới lỗi, và mọi hàng cùng cỡ.
        query(0, &mut [0f32; 512])?;
    }
    if rope.as_ref().is_some_and(|(pos, _)| *pos != base) {
        *rope = None;
    }
    let table = &rope
        .get_or_insert_with(|| (base, rope_rows(cfg, base, n)))
        .1;
    let weights = [w.proj[0], w.proj[1], w.proj[2], w.out].map(|m| m.bytes(session));
    let norms = w.norms(session);
    let mut selected = vec![Vec::new(); n];
    let slots = state.k_cache.len();
    // Xếp attention tới hết hàng `upto` khi các hàng đó đã chọn xong.
    let mut from = None;
    let mut attend = |selected: &[Vec<u32>], upto: usize| -> Result<(), ExpError> {
        let done = crate::gpu::attention_dense(
            plan,
            &mut crate::gpu::DenseAttention {
                weights,
                norms,
                slot,
                slots,
                x,
                out,
                table,
                eps: cfg.eps,
                selected,
                keys: &[],
                values: &[],
                long: true,
                fresh: from.is_none(),
                from: from.unwrap_or(0),
                upto,
            },
        )?;
        from = Some(done.ok_or_else(gone)?);
        Ok(())
    };
    let blocks: Vec<usize> = (t0..n).map(|i| (base + i + 1) / compress).collect();
    let keep = cfg.indexer_topk / compress;
    let mut fill = |first: usize, picked: Vec<Vec<u32>>| -> Result<(), ExpError> {
        let upto = t0 + first + picked.len();
        for (i, picked) in (t0 + first..).zip(picked) {
            selected[i] = spread(&picked, base + i + 1, compress);
        }
        attend(&selected, upto)
    };
    if !long
        .index
        .pick_on_card(&|i, out| drop(query(i, out)), &blocks, keep, &mut fill)?
    {
        let queries = fill_rows(n - t0, 512, &query)?;
        fill(0, long.index.pick_rows(&queries, &blocks, keep))?;
    }
    IDX_US.fetch_add(
        since.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    Ok(KvLate {
        slot,
        base,
        n,
        lanes: true,
        kv_dim: 512,
        room: 0,
    })
}

/// Một lớp trong lúc token đang chạy.
pub(super) struct LongPick {
    pub(super) rows: LongSlot,
    pub(super) pool: Pool,
}

impl LongPick {
    /// Nối khoá của vị trí mới, chọn khối cho nó, ghi các hàng card còn thiếu vào `fill`. Trả ô trong vùng của
    /// lớp mà token nhìn.
    pub(super) fn pick(
        &mut self,
        cfg: &ExpConfig,
        w: &AttnWeights,
        n_pos: usize,
        (query, key): (&[f32], &[f32]),
        fill: FillBox,
    ) -> Result<Vec<u32>, ExpError> {
        let slots = pick_long(
            cfg,
            w,
            (&mut self.rows, &mut self.pool),
            n_pos,
            (query, key),
        )?;
        fill.write(&slots.1, |at| self.rows.row(at))
            .map_err(ExpError::Layout)?;
        Ok(slots.0)
    }
}

type Placed = (Vec<u32>, Vec<(u32, u32)>);

fn pick_long(
    cfg: &ExpConfig,
    w: &AttnWeights,
    (rows, pool): (&mut LongSlot, &mut Pool),
    n_pos: usize,
    (query, key): (&[f32], &[f32]),
) -> Result<Placed, ExpError> {
    if key.len() != 128 || query.len() != 512 || rows.len() + 1 != n_pos {
        return Err(ExpError::Layout(
            llmk_env::tr!(
                "indexer decode lệch kích thước",
                "decode indexer size mismatch"
            )
            .into(),
        ));
    }
    let compress = w.plan.compress;
    push_keys(cfg, w, rows, key)?;
    let mut q = query.to_vec();
    indexer_query(cfg, &mut q, &w.indexer()?.q_norm, n_pos as u32 - 1)?;
    let blocks = rows
        .index
        .pick(&q, n_pos / compress, cfg.indexer_topk / compress);
    let mut missing = Vec::new();
    if let Some(last) = n_pos.checked_sub(2) {
        pool.settle(last, &mut missing);
    }
    let slots = pool.place(&spread(&blocks, n_pos, compress), &mut missing);
    Ok((slots, missing))
}

/// Ô mà K/V của token ở vị trí `have` ghi vào, giống nhau ở mọi lớp.
pub(crate) fn put_of(have: usize) -> usize {
    have % RING
}

/// Attention một token khi không tiếp sức: host đợi query rồi chọn khối, như đường `Pipeline`. `flow`: xem
/// `step_flow`.
#[allow(clippy::too_many_arguments)]
pub(super) fn long_step(
    session: &Session,
    cfg: &ExpConfig,
    state: &mut ExpState,
    slot: usize,
    w: &AttnWeights,
    x_dev: u64,
    inject: &mut [f32],
    flow: bool,
) -> Result<Option<u64>, ExpError> {
    let gone = || {
        ExpError::Layout(llmk_env::tr!("chuỗi dài cần card", "long sequences need a card").into())
    };
    let have = state.tokens.len();
    let n_slots = state.k_cache.len();
    let table = rope_row(cfg, have);
    let fill = crate::gpu::long_box(slot).ok_or_else(gone)?;
    let long = state.long.as_mut().ok_or_else(gone)?;
    let (rows, pool) = (&mut long.slots[slot], &mut long.pools[slot]);
    let put = pool.put(have);
    let mut kv_new = vec![0f32; 2 * 512 + 128];
    let mut pick = |query: &[f32], key: &[f32]| -> Result<Vec<u32>, String> {
        let placed = pick_long(cfg, w, (&mut *rows, &mut *pool), have + 1, (query, key));
        let (slots, missing) = placed.map_err(|err| err.to_string())?;
        fill.write(&missing, |at| rows.row(at))?;
        Ok(slots)
    };
    let y = crate::gpu::try_attn_dev(crate::gpu::AttnJob {
        proj: proj_rows(session, cfg, w),
        out: w.out.bytes(session),
        hidden: cfg.hidden,
        x_dev,
        q_norm: w.norms(session)[0],
        k_norm: w.norms(session)[1],
        full: None,
        table: &table,
        slot,
        slots: n_slots,
        n_q: cfg.n_q,
        n_kv: cfg.n_kv,
        head: cfg.head_dim,
        eps: cfg.eps,
        k_cache: &[],
        v_cache: &[],
        kv_new: &mut kv_new,
        inject,
        sel: &[],
        direct: true,
        index: Some((w.indexer()?.q.bytes(session), &mut pick)),
        flow,
        put: Some(put),
    })?
    .ok_or_else(gone)?;
    if !flow {
        rows.push(&kv_new[..512], &kv_new[512..1024]);
    }
    Ok(Some(y))
}
