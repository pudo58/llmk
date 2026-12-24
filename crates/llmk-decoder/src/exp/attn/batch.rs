//! Attention prefill theo lô trên card (`dense_batch`).

use super::*;

/// K/V mới của một lớp attention đang đọc về host sau `dense_batch`: `n` hàng từ vị trí `base`.
/// Phải gọi `finish` trước lớp attention kế và trước khi đọc KV của slot trên host.
pub(crate) struct KvLate {
    pub(super) slot: usize,
    pub(super) base: usize,
    pub(super) n: usize,
}

impl KvLate {
    /// Đợi K/V rồi nối vào cache host. Gọi khi card đang có việc khác để chạy.
    pub(crate) fn finish(self, state: &mut ExpState) -> Result<(), ExpError> {
        let Self { slot, base, n } = self;
        if let Some(long) = &mut state.long {
            let mut kv = [Vec::with_capacity(n * 512), Vec::with_capacity(n * 512)];
            let [k, v] = &mut kv;
            crate::gpu::attention_kv_take(k, v)?;
            long.slots[slot].push(k, v);
            return Ok(());
        }
        let (k, v) = (&mut state.k_cache[slot], &mut state.v_cache[slot]);
        if base == 0 && n >= 2048 {
            // Khi decode bắt đầu, không phải cấp lại ngay hai vùng này.
            k.reserve_exact((n + 256) * 512);
            v.reserve_exact((n + 256) * 512);
        }
        crate::gpu::attention_kv_take(k, v)?;
        let rows = &k[base * 512..];
        for (i, row) in rows.as_chunks::<512>().0.iter().enumerate() {
            push_lanes(&mut state.k_lanes[slot], row, base + i, 256);
        }
        Ok(())
    }
}

/// Bảng RoPE phẳng của `n` vị trí từ `base`.
pub(super) fn rope_rows(cfg: &ExpConfig, base: usize, n: usize) -> Vec<f32> {
    let mut table = Vec::with_capacity(n * cfg.rope_dim.min(256));
    for pos in base..base + n {
        for (s, c) in imrope_table(
            256,
            pos as u32,
            cfg.rope_dim,
            cfg.rope_base,
            cfg.rope_sections,
        ) {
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
    let compress = w.plan.compress;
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
    let mut keys = vec![0.; n * cfg.indexer_dim];
    if let Some(idx_k) = w.idx_k
        && !crate::gpu::try_gemv_rows_dev(
            &[(idx_k.bytes(session), 128)],
            2048,
            (x, 2048, n),
            &mut [&mut keys],
        )?
    {
        return Ok(None);
    }
    let mut q = vec![0.; (n - t0) * 512];
    if t0 < n {
        let qp = w.indexer()?.q.bytes(session);
        if !crate::gpu::try_gemv_rows_dev(
            &[(qp, 512)],
            2048,
            (x + t0 as u64 * 8192, 2048, n - t0),
            &mut [&mut q],
        )? {
            return Ok(None);
        }
    }
    crate::gpu::dev_read(inject.0, inject.1)?;
    let mut selected = vec![Vec::new(); n];
    let before = state.idx_blk[slot].len();
    state.idx_k[slot].extend_from_slice(&keys);
    let result = (|| -> Result<bool, ExpError> {
        // Cùng ChunkRun nên n và cấu hình RoPE giống nhau ở mọi lớp: dựng bảng một lần.
        if rope.as_ref().is_some_and(|(pos, _)| *pos != base) {
            *rope = None;
        }
        let table = &rope
            .get_or_insert_with(|| (base, rope_rows(cfg, base, n)))
            .1;
        let weights = [w.proj[0], w.proj[1], w.proj[2], w.out].map(|m| m.bytes(session));
        let norms = [session.resident(w.q_norm), session.resident(w.k_norm)];
        // Hàng dưới `t0` không cần indexer chọn block: xếp các tile của chúng lên card trước,
        // để card chạy trong lúc CPU chấm điểm các hàng còn lại. Thứ tự kernel không đổi.
        let split = !q.is_empty() && t0 > 0;
        let mut from = None;
        if split {
            let Some(done) = crate::gpu::attention_dense(
                plan,
                &mut crate::gpu::DenseAttention {
                    weights,
                    norms,
                    slot,
                    x,
                    out,
                    table,
                    eps: cfg.eps,
                    selected: &selected,
                    keys: &state.k_cache[slot],
                    values: &state.v_cache[slot],
                    long: false,
                    fresh: true,
                    from: 0,
                    upto: t0,
                },
            )?
            else {
                return Ok(false);
            };
            from = Some(done);
        }
        if !q.is_empty() {
            let k_norm = &w.indexer()?.k_norm;
            let q_norm = &w.indexer()?.q_norm;
            let blocks = (base + n) / compress;
            indexer_blocks(
                cfg,
                &state.idx_k[slot],
                &mut state.idx_blk[slot],
                blocks,
                compress,
                k_norm,
            )?;
            let mut packed = Vec::new();
            pack_indexer(&mut packed, &state.idx_blk[slot], blocks);
            let workers = n - t0 >= 512;
            if !workers {
                for (i, row) in q.as_chunks_mut::<512>().0.iter_mut().enumerate() {
                    indexer_query(cfg, row, q_norm, (base + t0 + i) as u32)?;
                }
            }
            let results: Vec<_> = (t0..n).map(|_| std::sync::OnceLock::new()).collect();
            llmk_cpu::parallel_for(n - t0, &|start, end| {
                for i in start..end {
                    let n_pos = base + t0 + i + 1;
                    results[i].get_or_init(|| -> Result<Vec<u32>, ExpError> {
                        let row = &q[i * 512..(i + 1) * 512];
                        // Mỗi hàng độc lập. Dùng bản sao trên stack để luồng
                        // khác chỉ cần mượn q chung, không phải khoá từng hàng.
                        let mut local = [0.; 512];
                        let query = if workers {
                            local.copy_from_slice(row);
                            indexer_query(cfg, &mut local, q_norm, (n_pos - 1) as u32)?;
                            &local[..]
                        } else {
                            row
                        };
                        let scores = indexer_scores(query, &packed, n_pos / compress);
                        Ok(select_blocks(&scores, n_pos, compress, 2048)
                            .into_iter()
                            .map(|p| p as u32)
                            .collect())
                    });
                }
            });
            state.idx_lanes[slot] = packed;
            for (dst, src) in selected[t0..].iter_mut().zip(results) {
                *dst = src
                    .into_inner()
                    .ok_or_else(|| ExpError::Layout("thiếu hàng indexer".into()))??;
            }
        }
        IDX_US.fetch_add(
            since.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        if crate::gpu::attention_dense(
            plan,
            &mut crate::gpu::DenseAttention {
                weights,
                norms,
                slot,
                x,
                out,
                table,
                eps: cfg.eps,
                selected: &selected,
                keys: &state.k_cache[slot],
                values: &state.v_cache[slot],
                long: false,
                fresh: from.is_none(),
                from: from.unwrap_or(0),
                upto: n,
            },
        )?
        .is_none()
        {
            return Ok(false);
        }
        Ok(true)
    })();
    if !matches!(result, Ok(true)) {
        state.idx_k[slot].truncate(base * 128);
        state.idx_blk[slot].truncate(before);
        state.idx_lanes[slot].clear();
    }
    Ok(result?.then_some(KvLate { slot, base, n }))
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
