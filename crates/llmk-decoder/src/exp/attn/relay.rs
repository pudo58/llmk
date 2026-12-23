//! Attention của token tiếp sức: card xếp sẵn mọi lệnh, luồng CPU chọn khối cho lớp sparse.

use super::*;
use crate::gpu::RelayPort;
use std::sync::atomic::AtomicBool;

/// Lớp chạy được không đợi host: `Some(true)` khi CPU phải chọn khối giữa token, `Some(false)` khi
/// nhìn mọi vị trí. `None`: đi `step_flow`. Dưới `ATTN_SPLIT_POS` vị trí đường cũ dùng kernel khác.
pub(crate) fn relay_kind(
    cfg: &ExpConfig,
    state: &ExpState,
    layer: usize,
    w: &AttnWeights,
) -> Option<bool> {
    use super::super::plan::AttentionKernel::{Dense, Pipeline};
    use llmk_consts::decoder::gpu::drv::attn::ATTN_SPLIT_POS;
    let slot = state.attn_slot[layer]?;
    let n_pos = state.k_cache[slot].len() / 512 + 1;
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
    let slot = state.attn_slot[layer]
        .ok_or_else(|| ExpError::Layout(format!("lớp {layer} không phải attention")))?;
    let pos = state.tokens.len() as u32;
    let table: Vec<f32> = imrope_table(
        cfg.head_dim,
        pos,
        cfg.rope_dim,
        cfg.rope_base,
        cfg.rope_sections,
    )
    .into_iter()
    .flat_map(|(s, c)| [s, c])
    .collect();
    Ok(crate::gpu::attn_relay(&crate::gpu::AttnRelayJob {
        proj: proj_rows(session, cfg, w),
        out: w.out.bytes(session),
        pick: pick
            .then(|| w.indexer().map(|i| i.q.bytes(session)))
            .transpose()?,
        hidden: cfg.hidden,
        x_dev,
        q_norm: session.resident(w.q_norm),
        k_norm: session.resident(w.k_norm),
        table: &table,
        slot,
        eps: cfg.eps,
        k_cache: &state.k_cache[slot],
        v_cache: &state.v_cache[slot],
    })?)
}

/// Khoá indexer của một lớp, tách khỏi `ExpState` trong lúc luồng CPU cập nhật.
struct PickState {
    layer: usize,
    slot: usize,
    raw: Vec<f32>,
    blocks: Vec<f32>,
    lanes: Vec<f32>,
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
        let layers = layers
            .filter_map(|layer| {
                let slot = state.attn_slot[layer]?;
                Some(PickState {
                    layer,
                    slot,
                    raw: std::mem::take(&mut state.idx_k[slot]),
                    blocks: std::mem::take(&mut state.idx_blk[slot]),
                    lanes: std::mem::take(&mut state.idx_lanes[slot]),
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
            state.idx_k[p.slot] = p.raw;
            state.idx_blk[p.slot] = p.blocks;
            state.idx_lanes[p.slot] = p.lanes;
        }
    }

    /// Phần CPU của attention ở `layer`: đợi khoá và query của card, trả các vị trí được chọn.
    /// `false`: `stop` đã đặt. Không làm gì khi lớp không cần chọn khối.
    pub(crate) fn serve(
        &mut self,
        cfg: &ExpConfig,
        layer: usize,
        w: &AttnWeights,
        port: RelayPort,
        stop: &AtomicBool,
    ) -> Result<bool, ExpError> {
        let have = self.have;
        let Some(p) = self.layers.iter_mut().find(|p| p.layer == layer) else {
            return Ok(true);
        };
        let Some(sent) = port.wait_pick(p.slot, stop) else {
            return Ok(false);
        };
        let tick = std::time::Instant::now();
        let (key, query) = sent.split_at(cfg.indexer_dim);
        let keys = (&mut p.raw, &mut p.blocks, &mut p.lanes);
        let picked = pick_positions(cfg, w, have + 1, keys, query, key);
        // Lỗi vẫn phải trả lời để card không đợi hết hạn.
        let (list, failed) = match picked {
            Ok(list) => (list, None),
            Err(err) => (Vec::new(), Some(err)),
        };
        let sent = port.reply_pick(p.slot, have, list);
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
