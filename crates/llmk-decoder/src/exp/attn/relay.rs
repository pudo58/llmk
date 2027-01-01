//! Attention của token tiếp sức: card xếp sẵn mọi lệnh, luồng CPU chọn khối cho lớp sparse.

use super::*;
use crate::gpu::RelayPort;
use std::sync::atomic::AtomicBool;

/// Lớp chạy được không đợi host cho token đứng sau `ahead` token đang chờ: `Some(true)` khi CPU phải chọn khối giữa token, `Some(false)` khi
/// nhìn mọi vị trí. `None`: đi `step_flow`. Dưới `ATTN_SPLIT_POS` vị trí đường cũ dùng kernel khác.
pub(crate) fn relay_kind(
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &AttnWeights,
    ahead: usize,
) -> Option<bool> {
    use super::super::plan::AttentionKernel::{Dense, Pipeline};
    use llmk_consts::decoder::gpu::drv::attn::ATTN_SPLIT_POS;
    let slot = state.attn_slot[layer]?;
    if state.long.is_some() {
        // Lô kiểm nhiều token chưa có cho chuỗi dài.
        return (ahead == 0).then_some(true);
    }
    let n_pos = state.k_cache[slot].len() / 512 + ahead + 1;
    let shape = (cfg.n_q, cfg.n_kv, cfg.head_dim, cfg.hidden) == (16, 2, 256, 2048);
    if !shape || n_pos <= ATTN_SPLIT_POS || cfg.rope_dim > 256 {
        return None;
    }
    match w.plan.select(n_pos, false) {
        Pipeline if (cfg.indexer_heads, cfg.indexer_dim) == (4, 128) => Some(true),
        Dense if w.idx_k.is_none() || cfg.indexer_dim == 128 => Some(false),
        _ => None,
    }
}

/// Xếp attention của token mới. `pick`: xem `relay_kind`.
pub(crate) fn step_relay(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &AttnWeights,
    x_dev: u64,
    pick: bool,
) -> Result<Option<u64>, ExpError> {
    let table = rope_row(cfg, state.tokens.len());
    let job = relay_job(session, cfg, state, layer, w, x_dev, pick, &table)?;
    Ok(crate::gpu::attn_relay(&job)?)
}

/// Bảng RoPE phẳng `[sin, cos, ..]` của vị trí `pos`.
pub(crate) fn rope_row(cfg: &ExpConfig, pos: usize) -> Vec<f32> {
    let (dim, base) = (cfg.rope_dim, cfg.rope_base);
    imrope_table(cfg.head_dim, pos as u32, dim, base, cfg.rope_sections)
        .into_iter()
        .flat_map(|(s, c)| [s, c])
        .collect()
}

/// Xếp attention của cả lô tiếp sức; `tables[t]` là bảng RoPE của token `t`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lot_step(
    session: &Session,
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &AttnWeights,
    x_dev: u64,
    pick: bool,
    tables: &[Vec<f32>],
) -> Result<(), ExpError> {
    let job = relay_job(session, cfg, state, layer, w, x_dev, pick, &tables[0])?;
    Ok(crate::gpu::lot_attn(&job, tables, state.k_cache.len())?)
}

#[allow(clippy::too_many_arguments)]
fn relay_job<'a>(
    session: &'a Session,
    cfg: &ExpConfig,
    state: &'a ExpState,
    layer: usize,
    w: &'a AttnWeights,
    x_dev: u64,
    pick: bool,
    table: &'a [f32],
) -> Result<crate::gpu::AttnRelayJob<'a>, ExpError> {
    let slot = state.attn_slot[layer].ok_or_else(|| {
        ExpError::Layout(llmk_env::text!(
            "lớp {layer} không phải attention",
            "layer {layer} is not attention"
        ))
    })?;
    Ok(crate::gpu::AttnRelayJob {
        proj: proj_rows(session, cfg, w),
        out: w.out.bytes(session),
        pick: pick
            .then(|| w.indexer().map(|i| i.q.bytes(session)))
            .transpose()?,
        hidden: cfg.hidden,
        x_dev,
        q_norm: w.norms(session)[0],
        k_norm: w.norms(session)[1],
        table,
        slot,
        eps: cfg.eps,
        k_cache: &state.k_cache[slot],
        v_cache: &state.v_cache[slot],
        put: state
            .long
            .is_some()
            .then(|| super::long::put_of(state.tokens.len())),
    })
}

/// Khoá indexer của một lớp, tách khỏi `ExpState` trong lúc luồng CPU cập nhật.
struct PickState {
    layer: usize,
    slot: usize,
    raw: Vec<f32>,
    blocks: Vec<f32>,
    lanes: Vec<f32>,
    /// Chuỗi dài thì các khoá ở trên để trống.
    long: Option<super::long::LongPick>,
    /// Sau mỗi token của lượt: độ dài `blocks`, `lanes`, và nhóm 8 cuối của `lanes`.
    marks: Vec<(usize, usize, Vec<f32>)>,
}

/// Các lớp mà CPU phải chọn khối trong token này.
pub(crate) struct Picks {
    layers: Vec<PickState>,
    /// Số vị trí trước token này.
    have: usize,
}

impl Picks {
    /// Lấy khoá indexer của các lớp trong `layers` ra khỏi `state`. Phải `put_back` sau token.
    pub(crate) fn take(state: &mut ExpState, layers: impl Iterator<Item = usize>) -> Self {
        let have = state.tokens.len();
        let layers = layers
            .filter_map(|layer| {
                let slot = state.attn_slot[layer]?;
                let long = state.long.as_mut().map(|long| {
                    let mut pool = std::mem::take(&mut long.pools[slot]);
                    pool.put(have);
                    super::long::LongPick {
                        rows: std::mem::take(&mut long.slots[slot]),
                        pool,
                    }
                });
                Some(PickState {
                    long,
                    layer,
                    slot,
                    raw: std::mem::take(&mut state.idx_k[slot]),
                    blocks: std::mem::take(&mut state.idx_blk[slot]),
                    lanes: std::mem::take(&mut state.idx_lanes[slot]),
                    marks: Vec::new(),
                })
            })
            .collect();
        Self {
            layers,
            have: state.tokens.len(),
        }
    }

    pub(crate) fn put_back(self, state: &mut ExpState) {
        for p in self.layers {
            if let (Some(long), Some(pick)) = (&mut state.long, p.long) {
                long.slots[p.slot] = pick.rows;
                long.pools[p.slot] = pick.pool;
                continue;
            }
            state.idx_k[p.slot] = p.raw;
            state.idx_blk[p.slot] = p.blocks;
            state.idx_lanes[p.slot] = p.lanes;
        }
    }

    /// Khoá khối của slot sau token thứ `t` của lượt: `(độ dài blocks, độ dài lanes, nhóm 8 cuối)`.
    pub(crate) fn mark(&self, slot: usize, t: usize) -> Option<&(usize, usize, Vec<f32>)> {
        self.layers.iter().find(|p| p.slot == slot)?.marks.get(t)
    }

    /// Phần CPU của attention ở `layer` cho token thứ `t` của lượt, hộp thư `t * slots + slot`: đợi
    /// khoá và query của card, trả các vị trí được chọn.
    /// `false`: `stop` đã đặt. Không làm gì khi lớp không cần chọn khối.
    pub(crate) fn serve(
        &mut self,
        cfg: &ExpConfig,
        layer: usize,
        w: &AttnWeights,
        port: RelayPort,
        (t, slots): (usize, usize),
        stop: &AtomicBool,
    ) -> Result<bool, ExpError> {
        let have = self.have + t;
        let Some(p) = self.layers.iter_mut().find(|p| p.layer == layer) else {
            return Ok(true);
        };
        let mailbox = t * slots + p.slot;
        let Some(sent) = port.wait_pick(mailbox, stop) else {
            return Ok(false);
        };
        let tick = std::time::Instant::now();
        let (key, query) = sent.split_at(cfg.indexer_dim);
        let mut last = have;
        let picked = if let Some(long) = &mut p.long {
            last = llmk_consts::decoder::exp::long::LAST_SLOT;
            let gone = || {
                ExpError::Layout(
                    llmk_env::tr!(
                        "thiếu hộp K/V của chuỗi dài",
                        "missing K/V box for the long sequence"
                    )
                    .into(),
                )
            };
            port.fill_box(p.slot)
                .ok_or_else(gone)
                .and_then(|fill| long.pick(cfg, w, have + 1, (query, key), fill))
        } else {
            let keys = (&mut p.raw, &mut p.blocks, &mut p.lanes);
            pick_positions(cfg, w, have + 1, keys, query, key)
        };
        // Lỗi vẫn phải trả lời để card không đợi hết hạn.
        let (list, failed) = match picked {
            Ok(list) => (list, None),
            Err(err) => (Vec::new(), Some(err)),
        };
        let sent = port.reply_pick(mailbox, last, list);
        if p.long.is_some() {
            return match failed {
                Some(err) => Err(err),
                None => sent.map(|()| true).map_err(ExpError::Layout),
            };
        }
        let tail = p.lanes.len().saturating_sub(128 * DOT_LANES);
        p.marks
            .push((p.blocks.len(), p.lanes.len(), p.lanes[tail..].to_vec()));
        ATTN_US[4].fetch_add(
            tick.elapsed().as_micros() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        match failed {
            Some(err) => Err(err),
            None => sent.map(|()| true).map_err(ExpError::Layout),
        }
    }
}
