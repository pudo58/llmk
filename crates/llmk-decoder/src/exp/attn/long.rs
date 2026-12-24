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
    let mut normed = vec![0f32; 128];
    for block in slot.raw[..whole * compress * 128].chunks_exact(compress * 128) {
        let mut mean = vec![0f32; 128];
        for key in block.as_chunks::<128>().0 {
            for (sum, v) in mean.iter_mut().zip(key) {
                *sum += v;
            }
        }
        for v in &mut mean {
            *v /= compress as f32;
        }
        rms_norm(&mean, norm, cfg.eps, &mut normed)?;
        let pos = (slot.index.len() * compress) as u32;
        imrope(
            &mut normed,
            pos,
            cfg.rope_dim,
            cfg.rope_base,
            cfg.rope_sections,
        );
        slot.index.push(&normed);
    }
    slot.raw.drain(..whole * compress * 128);
    Ok(())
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
    let gone = || ExpError::Layout(format!("attention lớp {layer} của chuỗi dài rời card"));
    let (Some(slot), Some(long)) = (state.attn_slot[layer], &mut state.long) else {
        return Err(gone());
    };
    let long = &mut long.slots[slot];
    let base = long.len();
    let compress = w.plan.compress;
    let t0 = cfg.indexer_topk.saturating_sub(base).min(n);
    let since = std::time::Instant::now();
    let mut keys = vec![0.; n * 128];
    let mut q = vec![0.; (n - t0) * 512];
    let key_w = w.idx_k.ok_or_else(gone)?.bytes(session);
    let query_w = w.indexer()?.q.bytes(session);
    if !crate::gpu::try_gemv_rows_dev(&[(key_w, 128)], 2048, (x, 2048, n), &mut [&mut keys])?
        || t0 < n
            && !crate::gpu::try_gemv_rows_dev(
                &[(query_w, 512)],
                2048,
                (x + t0 as u64 * 8192, 2048, n - t0),
                &mut [&mut q],
            )?
    {
        return Err(gone());
    }
    crate::gpu::dev_read(inject.0, inject.1)?;
    let rows = PackedRows {
        count: base,
        row: &|at| long.row(at),
    };
    crate::gpu::long_load(slot, rows, n)?;
    push_keys(cfg, w, long, &keys)?;
    let norm = &w.indexer()?.q_norm;
    let normed: Vec<_> = (t0..n).map(|_| std::sync::OnceLock::new()).collect();
    llmk_cpu::parallel_for(n - t0, &|start, end| {
        for i in start..end {
            let mut row = q[i * 512..(i + 1) * 512].to_vec();
            let run = indexer_query(cfg, &mut row, norm, (base + t0 + i) as u32);
            let _ = normed[i].set(run.map(|()| row));
        }
    });
    let mut queries = Vec::with_capacity(q.len());
    for row in normed {
        let row = row.into_inner().ok_or_else(gone)??;
        queries.extend_from_slice(&row);
    }
    let blocks: Vec<usize> = (t0..n).map(|i| (base + i + 1) / compress).collect();
    let mut selected = vec![Vec::new(); n];
    let picked = long
        .index
        .pick_rows(&queries, &blocks, cfg.indexer_topk / compress);
    for (i, picked) in picked.into_iter().enumerate() {
        selected[t0 + i] = spread(&picked, base + t0 + i + 1, compress);
    }
    if rope.as_ref().is_some_and(|(pos, _)| *pos != base) {
        *rope = None;
    }
    let table = &rope
        .get_or_insert_with(|| (base, rope_rows(cfg, base, n)))
        .1;
    IDX_US.fetch_add(
        since.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    crate::gpu::attention_dense(
        plan,
        &mut crate::gpu::DenseAttention {
            weights: [w.proj[0], w.proj[1], w.proj[2], w.out].map(|m| m.bytes(session)),
            norms: [session.resident(w.q_norm), session.resident(w.k_norm)],
            slot,
            x,
            out,
            table,
            eps: cfg.eps,
            selected: &selected,
            keys: &[],
            values: &[],
            long: true,
            fresh: true,
            from: 0,
            upto: n,
        },
    )?
    .ok_or_else(gone)?;
    Ok(KvLate { slot, base, n })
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
        return Err(ExpError::Layout("indexer decode lệch kích thước".into()));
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
    let gone = || ExpError::Layout("chuỗi dài cần card".into());
    let have = state.tokens.len();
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
        q_norm: session.resident(w.q_norm),
        k_norm: session.resident(w.k_norm),
        table: &table,
        slot,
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
