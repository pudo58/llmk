//! Attention prefill theo lô trên card (`dense_batch`).

use super::super::weights::Indexer;
use super::*;
use llmk_consts::decoder::exp::attn::PICK_ROWS;
use std::ops::Range;

/// K/V mới của một lớp attention đang đọc về host sau `dense_batch`: `n` hàng từ vị trí `base`.
/// Tối đa hai lớp cùng treo; phải gọi `finish` theo thứ tự lớp và trước khi đọc KV của slot trên host.
pub(crate) struct KvLate {
    pub(super) slot: usize,
    pub(super) base: usize,
    pub(super) n: usize,
    /// Có nối bản K xếp làn không. Bỏ thì CPU tính từ `k_cache`, trùng bit.
    pub(super) lanes: bool,
    /// Số giá trị K (hoặc V) mỗi vị trí, và số vị trí nên chừa chỗ trong cache host.
    pub(super) kv_dim: usize,
    pub(super) room: usize,
}

impl KvLate {
    /// Đợi K/V rồi nối vào cache host. Gọi khi card đang có việc khác để chạy. `later`: số
    /// lớp đã xếp sau lớp này mà chưa nối.
    pub(crate) fn finish(self, state: &mut ExpState, later: usize) -> Result<(), ExpError> {
        let Self {
            slot,
            base,
            n,
            lanes,
            kv_dim,
            room,
        } = self;
        if let Some(long) = &mut state.long {
            let mut kv = [Vec::with_capacity(n * 512), Vec::with_capacity(n * 512)];
            let [k, v] = &mut kv;
            crate::gpu::attention_kv_take(k, v, later)?;
            long.slots[slot].push(k, v);
            return Ok(());
        }
        let (k, v) = (&mut state.k_cache[slot], &mut state.v_cache[slot]);
        let rows = room.max(base + n + 256);
        if n >= 2048 && k.capacity() < rows * kv_dim {
            // Các lô sau và lúc bắt đầu decode không phải cấp lại hai vùng này.
            k.reserve_exact((rows - base) * kv_dim);
            v.reserve_exact((rows - base) * kv_dim);
        }
        crate::gpu::attention_kv_take(k, v, later)?;
        if !lanes {
            // Chỉ giữ khối đủ `DOT_LANES` vị trí: `push_lanes` không nối tiếp vào bản thiếu.
            state.k_lanes[slot].truncate(base / DOT_LANES * kv_dim * DOT_LANES);
            return Ok(());
        }
        let rows = &k[base * 512..];
        for (i, row) in rows.as_chunks::<512>().0.iter().enumerate() {
            push_lanes(&mut state.k_lanes[slot], row, base + i, 256);
        }
        Ok(())
    }
}

/// Bảng RoPE phẳng của `n` vị trí từ `base`.
pub(super) fn rope_rows(cfg: &ExpConfig, base: usize, n: usize) -> Vec<f32> {
    let mut table = Vec::with_capacity(n * cfg.rope_dim.min(cfg.head_dim));
    for pos in base..base + n {
        for (s, c) in cfg.rope_at(pos as u32) {
            table.extend_from_slice(&[s, c]);
        }
    }
    table
}

/// D1–D3: giữ phép chọn block chính xác trên host, gom projection và attention trên GPU. `inject`
/// là (vùng trên card, đích) của gain HC, đọc cùng lúc với q/khoá indexer để cuối lớp không phải
/// đợi card. `None`: chưa xếp gì vào `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dense_batch(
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
) -> Result<Option<KvLate>, ExpError> {
    let Some(slot) = state.attn_slot[layer] else {
        return Ok(None);
    };
    let base = state.k_cache[slot].len() / 512;
    if !w.plan.batch_allowed(base + n)
        || state.idx_k[slot].len() != base * cfg.indexer_dim
        || state.v_cache[slot].len() != base * 512
    {
        return Ok(None);
    }
    // Không có indexer (`qwen35moe`): mọi hàng nhìn cả prefix, không cần khoá indexer.
    let t0 = match w.idx_k {
        Some(_) => cfg.indexer_topk.saturating_sub(base).min(n),
        None => n,
    };
    let since = std::time::Instant::now();
    let Some((q, keys)) = indexer_rows(session, cfg, w, x, (t0, n))? else {
        return Ok(None);
    };
    crate::gpu::dev_read(inject.0, inject.1)?;
    let before = state.idx_blk[slot].len();
    state.idx_k[slot].extend_from_slice(&keys);
    // Cùng ChunkRun nên n và cấu hình RoPE giống nhau ở mọi lớp: dựng bảng một lần.
    if rope.as_ref().is_some_and(|(pos, _)| *pos != base) {
        *rope = None;
    }
    let table = &rope
        .get_or_insert_with(|| (base, rope_rows(cfg, base, n)))
        .1;
    let mut tiles = |state: &ExpState, selected: &[Vec<u32>], rows: Range<usize>, fresh: bool| {
        let weights = [w.proj[0], w.proj[1], w.proj[2], w.out].map(|m| m.bytes(session));
        let mut job = crate::gpu::DenseAttention {
            weights,
            norms: w.norms(session),
            slot,
            slots: state.k_cache.len(),
            x,
            out,
            table,
            eps: cfg.eps,
            selected,
            keys: &state.k_cache[slot],
            values: &state.v_cache[slot],
            long: false,
            fresh,
            from: rows.start,
            upto: rows.end,
        };
        crate::gpu::attention_dense(plan, &mut job)
    };
    let mut run = || -> Result<bool, ExpError> {
        let mut selected = vec![Vec::new(); n];
        // Hàng dưới `t0` không cần indexer chọn block: xếp các tile của chúng lên card trước,
        // để card chạy trong lúc CPU chấm điểm các hàng còn lại. Thứ tự kernel không đổi.
        let mut from = None;
        if !q.is_empty() && t0 > 0 {
            from = tiles(state, &selected, 0..t0, true)?;
            if from.is_none() {
                return Ok(false);
            }
        }
        if !q.is_empty() {
            let packed = pack_blocks(cfg, w, state, slot, base + n)?;
            // Chọn xong đoạn nào thì xếp tile của đoạn đó, để card không phải đợi cả lô.
            for first in (t0..n).step_by(PICK_ROWS) {
                let upto = (first + PICK_ROWS).min(n);
                let q = &q[(first - t0) * 512..(upto - t0) * 512];
                select_rows(cfg, w, &packed, base + first, q, &mut selected[first..upto])?;
                if upto < n {
                    from = tiles(state, &selected, from.unwrap_or(0)..upto, from.is_none())?;
                    if from.is_none() {
                        return Ok(false);
                    }
                }
            }
            state.idx_lanes[slot] = packed;
        }
        IDX_US.fetch_add(
            since.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let rest = tiles(state, &selected, from.unwrap_or(0)..n, from.is_none())?;
        Ok(rest.is_some())
    };
    let result = run();
    if !matches!(result, Ok(true)) {
        state.idx_k[slot].truncate(base * 128);
        state.idx_blk[slot].truncate(before);
        state.idx_lanes[slot].clear();
    }
    Ok(result?.then_some(KvLate {
        slot,
        base,
        n,
        lanes: true,
        kv_dim: 512,
        room: 0,
    }))
}

/// q indexer thô của các hàng từ `t0` và khoá indexer của cả lô `n` hàng, đọc từ card. Rỗng khi lớp
/// không có indexer. `None`: card không nhận.
fn indexer_rows(
    session: &Session,
    cfg: &ExpConfig,
    w: &AttnWeights,
    x: u64,
    (t0, n): (usize, usize),
) -> Result<Option<IdxPre>, ExpError> {
    let mut keys = vec![0.; n * cfg.indexer_dim];
    if let Some(idx_k) = w.idx_k {
        let mats = [(idx_k.bytes(session), 128)];
        if !crate::gpu::try_gemv_rows_dev(&mats, 2048, (x, 2048, n), &mut [&mut keys])? {
            return Ok(None);
        }
    }
    let mut q = vec![0.; (n - t0) * 512];
    if t0 < n {
        let mats = [(w.indexer()?.q.bytes(session), 512)];
        let rows = (x + t0 as u64 * 8192, 2048, n - t0);
        if !crate::gpu::try_gemv_rows_dev(&mats, 2048, rows, &mut [&mut q])? {
            return Ok(None);
        }
    }
    Ok(Some((q, keys)))
}

/// Khoá của mọi khối đủ trong `len` vị trí đầu, xếp làn. Khoá thô đã nằm trong `idx_k`.
fn pack_blocks(
    cfg: &ExpConfig,
    w: &AttnWeights,
    state: &mut ExpState,
    slot: usize,
    len: usize,
) -> Result<Vec<f32>, ExpError> {
    let compress = w.plan.compress;
    let blocks = len / compress;
    let (keys, sums) = (&state.idx_k[slot], &mut state.idx_blk[slot]);
    indexer_blocks(cfg, keys, sums, blocks, compress, &w.indexer()?.k_norm)?;
    let mut packed = Vec::new();
    pack_indexer(&mut packed, sums, blocks);
    Ok(packed)
}

/// Chọn vị trí cho các hàng từ vị trí `first`, mỗi hàng một danh sách trong `selected`. `q` là q
/// indexer thô, 512 số mỗi hàng; `packed` là khoá khối (`pack_blocks`), hàng chỉ chấm các khối trước nó.
fn select_rows(
    cfg: &ExpConfig,
    w: &AttnWeights,
    packed: &[f32],
    first: usize,
    q: &[f32],
    selected: &mut [Vec<u32>],
) -> Result<(), ExpError> {
    let (compress, m) = (w.plan.compress, selected.len());
    let Indexer { q_norm, .. } = w.indexer()?;
    let results: Vec<_> = (0..m).map(|_| std::sync::OnceLock::new()).collect();
    llmk_cpu::parallel_for(m, &|start, end| {
        for i in start..end {
            let n_pos = first + i + 1;
            results[i].get_or_init(|| -> Result<Vec<u32>, ExpError> {
                let mut query = [0.; 512];
                query.copy_from_slice(&q[i * 512..(i + 1) * 512]);
                indexer_query(cfg, &mut query, q_norm, (n_pos - 1) as u32)?;
                let scores = indexer_scores(&query, packed, n_pos / compress);
                Ok(select_blocks(&scores, n_pos, compress, 2048)
                    .into_iter()
                    .map(|p| p as u32)
                    .collect())
            });
        }
    });
    for (dst, src) in selected.iter_mut().zip(results) {
        *dst = src.into_inner().ok_or_else(|| {
            ExpError::Layout(llmk_env::tr!("thiếu hàng indexer", "missing indexer row").into())
        })??;
    }
    Ok(())
}

/// q indexer thô (`[m, indexer_heads * indexer_dim]`) và khoá indexer mới (`[m, indexer_dim]`).
pub type IdxPre = (Vec<f32>, Vec<f32>);

/// Bước 9: q indexer thô và khoá indexer mới của `m` token liên tiếp có `x` trên card (token
/// `i` ở `x_base + i * stride` f32): mỗi token một lượt GEMV, cả lô một lần đợi card.
/// `None` khi ma trận không ở card.
pub fn indexer_batch(
    session: &Session,
    cfg: &ExpConfig,
    w: &AttnWeights,
    x_base: u64,
    stride: usize,
    m: usize,
) -> Result<Option<IdxPre>, ExpError> {
    let since = std::time::Instant::now();
    let qd = cfg.indexer_heads * cfg.indexer_dim;
    let qp = w.indexer()?.q.bytes(session);
    let mut q = vec![0f32; m * qd];
    let mut k = vec![0f32; m * cfg.indexer_dim];
    let ok = crate::gpu::try_gemv_rows_dev(
        &[(qp, qd), (w.proj4()?[3].bytes(session), cfg.indexer_dim)],
        cfg.hidden,
        (x_base, stride, m),
        &mut [&mut q, &mut k],
    )?;
    IDX_US.fetch_add(
        since.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    Ok(ok.then_some((q, k)))
}
