//! Phần CPU của token tiếp sức: tính expert trượt trong lúc card chạy, ghi sổ cache ở cuối token.

use super::*;
use crate::gpu::RelayPort;
use std::sync::atomic::{AtomicBool, Ordering};

/// Tiếp sức chạy được với lớp này: router chạy trên card, tám expert mỗi token.
pub(crate) fn relay_fits(cfg: &ExpConfig, w: &FfnWeights) -> bool {
    use llmk_consts::decoder::gpu::drv::relay::RELAY_HIDDEN;
    w.gpu_route && router_shape8(cfg) && cfg.hidden == RELAY_HIDDEN
}

/// Trả lời hộp thư của mọi lớp theo thứ tự: chọn khối cho attention (`picks`) rồi MoE. Chạy trên
/// luồng phụ, trong pool GEMV. Mỗi expert trượt (byte lấy từ `ram`) tính như `gpu_route_rest`: cùng
/// thứ tự cộng, nên trùng bit. Lớp lỗi vẫn được trả lời (bằng 0) để card không đợi, và lỗi đầu tiên
/// được trả cho caller. Dừng sớm khi `stop`.
pub(crate) fn relay_serve<'a>(
    ram: super::super::RamView<'a>,
    cfg: &ExpConfig,
    layers: &[super::super::weights::LayerWeights],
    port: RelayPort,
    picks: &mut super::super::attn::Picks,
    stop: &AtomicBool,
) -> Result<(), ExpError> {
    let mut first = Ok(());
    let mut y = vec![0f32; cfg.hidden];
    for (layer, lw) in layers.iter().enumerate() {
        if let super::super::weights::BlockWeights::Attn(w) = &lw.block {
            match picks.serve(cfg, layer, w, port, (0, 0), stop) {
                Ok(true) => {}
                Ok(false) => break,
                Err(err) if first.is_ok() => first = Err(err),
                Err(_) => {}
            }
        }
        let Some((rb, x)) = port.wait(layer, stop) else {
            break;
        };
        let route = Routed::new(&rb, cfg.top_k);
        let miss: Vec<usize> = route.miss_slots().collect();
        if miss.is_empty() {
            // Card tự biết lớp này không có gì để đợi.
            continue;
        }
        y.fill(0.);
        let done = relay_layer(ram, cfg, layer, &lw.ffn, route, &miss, x, &mut y);
        if done.is_err() {
            y.fill(0.);
        }
        port.reply(layer, &y);
        MOE_N[0].fetch_add(miss.len() as u64, Ordering::Relaxed);
        if first.is_ok() {
            first = done;
        }
    }
    first
}

/// Như `relay_serve` cho lô `n` token: ở mỗi lớp trả lời attention rồi MoE của mọi token. Hộp thư MoE
/// của token `t` là `layer * n + t`; `picks` kèm số slot attention của model.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lot_serve<'a>(
    ram: super::super::RamView<'a>,
    cfg: &ExpConfig,
    layers: &[super::super::weights::LayerWeights],
    port: RelayPort,
    (picks, slots): (&mut super::super::attn::Picks, usize),
    n: usize,
    stop: &AtomicBool,
) -> Result<(), ExpError> {
    let mut first = Ok(());
    let mut ys = vec![0f32; n * cfg.hidden];
    'layers: for (layer, lw) in layers.iter().enumerate() {
        if let super::super::weights::BlockWeights::Attn(w) = &lw.block {
            for t in 0..n {
                match picks.serve(cfg, layer, w, port, (t, slots), stop) {
                    Ok(true) => {}
                    Ok(false) => break 'layers,
                    Err(err) if first.is_ok() => first = Err(err),
                    Err(_) => {}
                }
            }
        }
        let mut rows = Vec::with_capacity(n);
        for t in 0..n {
            let Some(row) = port.wait(layer * n + t, stop) else {
                break 'layers;
            };
            rows.push(row);
        }
        ys.fill(0.);
        let tick = std::time::Instant::now();
        let done = lot_layer(ram, cfg, layer, &lw.ffn, &rows, &mut ys);
        if done.is_err() {
            ys.fill(0.);
        }
        for (t, ((rb, _), y)) in rows.iter().zip(ys.chunks_exact(cfg.hidden)).enumerate() {
            if Routed::new(rb, cfg.top_k).hit_count() < cfg.top_k {
                port.reply(layer * n + t, y);
            }
        }
        match done {
            Ok(count) => {
                MOE_N[0].fetch_add(count as u64, Ordering::Relaxed);
                if layer_stats() {
                    layer_add(layer, 1, count as u64);
                    layer_add(layer, 3, tick.elapsed().as_micros() as u64);
                }
            }
            Err(err) if first.is_ok() => first = Err(err),
            Err(_) => {}
        }
    }
    first
}

/// Expert trượt của mọi token ở một lớp, cộng vào hàng của token trong `ys`. Trả số lần tính.
fn lot_layer<'a>(
    ram: super::super::RamView<'a>,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    rows: &[([u32; ROUTE_WORDS], &[f32])],
    ys: &mut [f32],
) -> Result<usize, ExpError> {
    let mut jobs = Vec::new();
    for (row, (rb, _)) in rows.iter().enumerate() {
        let route = Routed::new(rb, cfg.top_k);
        for slot in route.miss_slots() {
            let id = route.ids()[slot];
            let key = ExpertKey {
                layer: layer as u32,
                expert: id,
            };
            if id as usize >= cfg.experts {
                return Err(ExpError::Layout(
                    llmk_env::tr!(
                        "moe_route trả ID expert lệch",
                        "moe_route returned a bad expert ID"
                    )
                    .into(),
                ));
            }
            let blob = ram(key).ok_or_else(|| {
                ExpError::Layout(llmk_env::text!(
                    "expert {key:?} không ở RAM",
                    "expert {key:?} is not in RAM"
                ))
            })?;
            jobs.push(RowMiss {
                row,
                blob,
                scale: route.weight(slot),
                bias: w.oss.as_ref().map(|oss| oss.expert(id as usize)),
            });
        }
    }
    let xs: Vec<&[f32]> = rows.iter().map(|&(_, x)| x).collect();
    routed_rows(
        &jobs,
        &w.part_lens,
        w.types,
        (cfg.hidden, cfg.ffn),
        &xs,
        ys,
        false,
    )?;
    Ok(jobs.len())
}

/// Xếp MoE của lô tiếp sức.
pub(crate) fn lot_moe(
    session: &Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
) -> Result<(), ExpError> {
    let (shared, shared_gate) = shared_on_card(session, cfg, w, layer)?;
    let router = w.router_bytes(session);
    Ok(crate::gpu::lot_moe(
        router,
        layer,
        cfg.hidden,
        shared,
        shared_gate,
        w.types,
    )?)
}

#[allow(clippy::too_many_arguments)]
fn relay_layer<'a>(
    ram: super::super::RamView<'a>,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    route: Routed<'_>,
    miss: &[usize],
    x: &[f32],
    y: &mut [f32],
) -> Result<(), ExpError> {
    let tick = std::time::Instant::now();
    let mut weights = vec![0f32; cfg.experts];
    let mut ids = Vec::with_capacity(miss.len());
    let mut blobs = Vec::with_capacity(miss.len());
    for &i in miss {
        let id = route.ids()[i];
        let key = ExpertKey {
            layer: layer as u32,
            expert: id,
        };
        let slot = weights.get_mut(id as usize).ok_or_else(|| {
            ExpError::Layout(
                llmk_env::tr!(
                    "moe_route trả ID expert lệch",
                    "moe_route returned a bad expert ID"
                )
                .into(),
            )
        })?;
        *slot = route.weight(i);
        ids.push(id);
        blobs.push(ram(key).ok_or_else(|| {
            ExpError::Layout(llmk_env::text!(
                "expert {key:?} không ở RAM",
                "expert {key:?} is not in RAM"
            ))
        })?);
    }
    routed_batched(
        &blobs,
        &ids,
        &weights,
        &w.part_lens,
        w.types,
        cfg.hidden,
        cfg.ffn,
        x,
        w.oss.as_ref(),
        y,
    )?;
    if layer_stats() {
        layer_add(layer, 1, miss.len() as u64);
        layer_add(layer, 3, tick.elapsed().as_micros() as u64);
    }
    Ok(())
}

/// Cuối token: dấu LRU của expert trúng, rồi chính sách nhận expert trượt vào card như
/// `gpu_route_rest`. DMA chạy trong lúc host chuẩn bị token kế; card thấy expert mới từ token đó.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relay_settle(
    session: &Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    rb: &[u32; ROUTE_WORDS],
    mut cache: Option<&mut DecodeCache>,
    admission: &mut Admission,
) -> Result<(), ExpError> {
    let route = Routed::new(rb, cfg.top_k);
    if route.ids().iter().any(|&id| id as usize >= cfg.experts) {
        return Err(ExpError::Layout(
            llmk_env::tr!(
                "moe_route trả ID expert lệch",
                "moe_route returned a bad expert ID"
            )
            .into(),
        ));
    }
    trace_route(0, layer, route);
    let hits: Vec<ExpertKey> = route.hit_keys(layer).collect();
    crate::gpu::touch_experts(&hits);
    let stats = layer_stats();
    if stats {
        layer_add(layer, 0, hits.len() as u64);
    }
    let (budget, window) = (insert_budget(), admit_window());
    let mut inserted = 0usize;
    for slot in route.miss_slots() {
        let key = ExpertKey {
            layer: layer as u32,
            expert: route.ids()[slot],
        };
        if let Some(policy) = cache.as_deref_mut() {
            if !policy.miss(layer, key.expert, inserted < budget) {
                continue;
            }
        } else {
            match admit(admission, key, window, inserted, budget) {
                Decision::Take => {}
                Decision::Skip => continue,
                Decision::Stop => break,
            }
        }
        inserted += 1;
        let blob = session.expert_cache().peek(key).ok_or_else(|| {
            ExpError::Layout(llmk_env::text!(
                "expert {key:?} không ở RAM",
                "expert {key:?} is not in RAM"
            ))
        })?;
        drop(crate::gpu::hold_expert(crate::gpu::ExpertJob {
            key,
            blob,
            part_lens: &w.part_lens,
            types: w.types,
            hidden: cfg.hidden,
            intermediate: cfg.ffn,
        })?);
    }
    MOE_N[1].fetch_add(inserted as u64, Ordering::Relaxed);
    if stats {
        layer_add(layer, 2, inserted as u64);
    }
    Ok(())
}
