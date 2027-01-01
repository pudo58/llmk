//! MoE của gpt-oss khi có card: expert đang ở card tính trên card. Lúc viết, phần còn lại tính trên CPU;
//! lúc đọc prompt, mọi expert đi qua card.

use super::super::weights::FfnOss;
use super::*;
use crate::gpu::Fp4Use;
use llmk_core::{ReadEarly, ShareRam};

impl FfnOss {
    fn tables(&self) -> [&[f32]; 3] {
        self.bias.each_ref().map(Vec::as_slice)
    }
}

/// Một token có `x` cả ở host lẫn trên card. Card và CPU chạy cùng lúc, combine cộng hai phần.
pub(super) fn token_dev(
    session: &mut Session,
    token: &Picked<'_>,
    oss: &FfnOss,
    x_dev: u64,
    (cfg, layers): (&ExpConfig, &[super::super::weights::LayerWeights]),
    admission: &mut Admission,
) -> Result<DevFfn, ExpError> {
    let shape = &token.shape;
    let heat = &mut admission.heat;
    if shape.layer == 0 {
        heat.advance(1, cfg.n_layers, cfg.experts);
    }
    for &id in token.ids {
        heat.note(shape.key(id), 0);
    }
    let uses: Vec<(ExpertKey, f32)> = token
        .ids
        .iter()
        .map(|&id| (shape.key(id), token.logits[id as usize]))
        .collect();
    let size = (shape.hidden, shape.intermediate);
    let (y, missed) = crate::gpu::fp4_token(&uses, x_dev, oss.tables(), size)?;
    let ids: Vec<u32> = missed.iter().map(|&i| token.ids[i]).collect();
    if session.reads_early() {
        // Expert của lớp này được đọc ngay, rồi mới đoán cho các lớp sau.
        let now: Vec<ExpertKey> = ids.iter().map(|&id| shape.key(id)).collect();
        session.read_early(&now, &[]);
        let soon = foresee::foresee(session, cfg, layers, shape.layer, token.x)?;
        session.read_early(&[], &soon);
    }
    if missed.is_empty() {
        return Ok(DevFfn::Queued { y, cpu: None });
    }
    let rest = Picked {
        ids: &ids,
        ..*token
    };
    let mut out = vec![0f32; shape.hidden];
    let mut moved = Vec::new();
    rest.host_stream(session, &mut out, |i, blob| {
        let key = shape.key(ids[i]);
        if crate::gpu::fp4_trade(
            |other| heat.score(other),
            |coldest| heat.beats(key, coldest),
        ) && shape.hold(key, blob).map_err(layout_err)?.is_some()
        {
            moved.push(key);
        }
        Ok(())
    })?;
    // Card đã giữ thì bản trong RAM nhường chỗ cho expert khác.
    session.cool_experts(&moved);
    Ok(DevFfn::Queued { y, cpu: Some(out) })
}

/// Các token của một expert trong lô.
struct Group {
    id: u32,
    /// Chỗ trong danh sách phẳng của lớp.
    from: usize,
    count: usize,
}

/// Xếp mọi cặp (token, expert) theo expert: danh sách hàng, trọng số, và nhóm của từng expert.
fn by_expert(picks: &[(u32, u32, f32)], experts: usize) -> (Vec<u32>, Vec<f32>, Vec<Group>) {
    let mut lists: Vec<Vec<(u32, f32)>> = vec![Vec::new(); experts];
    for &(row, id, weight) in picks {
        lists[id as usize].push((row, weight));
    }
    let (mut rows, mut weights, mut groups) = (Vec::new(), Vec::new(), Vec::new());
    for (id, list) in lists.iter().enumerate().filter(|(_, l)| !l.is_empty()) {
        groups.push(Group {
            id: id as u32,
            from: rows.len(),
            count: list.len(),
        });
        rows.extend(list.iter().map(|p| p.0));
        weights.extend(list.iter().map(|p| p.1));
    }
    (rows, weights, groups)
}

/// Expert ở lại card sau lô: nóng nhất của mỗi lớp, chia đều chỗ cho các lớp.
#[derive(Default)]
pub(crate) struct LotKeep {
    card: Vec<ExpertKey>,
}

/// MoE của cả lô `n` token: `x` là `[n, hidden]` trên card, đầu ra cộng vào `ys` (đã bằng 0), `lists` là vùng
/// tạm `n * top_k * 8` byte. `false`: card không nhận, chưa đổi gì.
pub(crate) fn oss_lot(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    (x, ys, lists): (u64, u64, u64),
    n: usize,
    (keep, heat): (&mut LotKeep, &mut Heat),
) -> Result<bool, ExpError> {
    let Some(oss) = &w.oss else {
        return Ok(false);
    };
    let size = (cfg.hidden, cfg.ffn);
    let mut logits = vec![0f32; n * cfg.experts];
    let router = [(w.router_bytes(session), cfg.experts)];
    if !crate::gpu::fp4_ready(oss.tables(), size)?
        || !crate::gpu::try_gemv_rows_dev(
            &router,
            cfg.hidden,
            (x, cfg.hidden, n),
            &mut [&mut logits],
        )?
    {
        return Ok(false);
    }
    let mut picks = Vec::with_capacity(n * cfg.top_k);
    for (row, logits) in logits.chunks_exact_mut(cfg.experts).enumerate() {
        add_router_bias(w, logits);
        let ids = route(cfg, logits)?;
        picks.extend(ids.iter().map(|&id| (row as u32, id, logits[id as usize])));
    }
    let (rows, weights, groups) = by_expert(&picks, cfg.experts);
    // Số hàng đi như bit của f32: `dev_write` chép nguyên byte.
    let bits: Vec<f32> = rows.iter().map(|&row| f32::from_bits(row)).collect();
    crate::gpu::dev_write(lists, &bits)?;
    let weights_at = lists + (rows.len() * 4) as u64;
    crate::gpu::dev_write(weights_at, &weights)?;

    let shape = Shape::new(cfg, layer, w);
    if layer == 0 {
        heat.advance(n, cfg.n_layers, cfg.experts);
    }
    for &(row, id, _) in &picks {
        heat.note(shape.key(id), n - 1 - row as usize);
    }
    let run = |group: &Group| {
        let at = (group.from * 4) as u64;
        let job = Fp4Use {
            rows: lists + at,
            weights: weights_at + at,
            count: group.count,
        };
        crate::gpu::fp4_lot(shape.key(group.id), job, (x, ys), oss.tables(), size)
    };
    // Expert đang ở card trước, kẻo expert chép lên sau chiếm mất ô của nó.
    crate::gpu::restamp_experts(&keep.card);
    let mut rest = Vec::with_capacity(groups.len());
    for group in &groups {
        if !run(group)? {
            rest.push(group);
        }
    }
    let gone = || {
        SessionError::ExpertLayout(llmk_env::text!(
            "card không nhận expert lớp {layer}",
            "card did not accept an expert of layer {layer}"
        ))
    };
    for part in rest.chunks(session.expert_cache().capacity().clamp(1, cfg.experts)) {
        let keys: Vec<ExpertKey> = part.iter().map(|g| shape.key(g.id)).collect();
        session.with_experts_stream(&keys, &[], |stream| {
            for &i in stream.order() {
                let hold = shape.hold(keys[i], stream.get(i)?).map_err(layout_err)?;
                if hold.is_none() || !run(part[i]).map_err(layout_err)? {
                    return Err(gone());
                }
            }
            Ok(())
        })?;
    }
    let keys = groups.iter().map(|g| shape.key(g.id)).collect();
    keep.layer(session, cfg, keys, heat);
    Ok(true)
}

impl LotKeep {
    /// Sau một lớp: các expert `keys` nóng nhất ở lại card, nhóm kế ở lại RAM, còn lại nhường chỗ trước.
    fn layer(
        &mut self,
        session: &mut Session,
        cfg: &ExpConfig,
        mut keys: Vec<ExpertKey>,
        heat: &Heat,
    ) {
        keys.sort_by(|a, b| heat.score(*b).total_cmp(&heat.score(*a)));
        // Chừa chỗ ở card cho expert đi qua của các lớp sau.
        let card = (crate::gpu::expert_slots() * 3 / 4 / cfg.n_layers).min(keys.len());
        let ram = session.expert_cache().capacity() * 9 / 10 / cfg.n_layers;
        self.card.extend(&keys[..card]);
        session.cool_experts(&keys[..card]);
        session.cool_experts(&keys[(card + ram).min(keys.len())..]);
    }
}

#[test]
fn picks_group_by_expert_in_token_order() {
    let picks = [(0, 5, 0.75), (0, 2, 0.25), (1, 2, 1.0), (2, 5, 0.5)];
    let (rows, weights, groups) = by_expert(&picks, 8);
    assert_eq!(rows, [0, 1, 0, 2]);
    assert_eq!(weights, [0.25, 1.0, 0.75, 0.5]);
    let groups: Vec<_> = groups.iter().map(|g| (g.id, g.from, g.count)).collect();
    assert_eq!(groups, [(2, 0, 2), (5, 2, 2)]);
}
