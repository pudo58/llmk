//! Bước FFN decode trên host: router, expert trúng trên card, phần còn lại trên CPU.

use super::*;

pub fn step(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    x: &[f32],
) -> Result<Vec<f32>, ExpError> {
    let mut out = vec![0f32; cfg.hidden];
    let Some(router) = w.router else {
        shared_host(session, cfg, w, x, &mut out)?;
        return Ok(out);
    };
    let mut logits = vec![0f32; cfg.experts];
    router.gemv(session, x, &mut logits)?;
    add_router_bias(w, &mut logits);
    let ids = route(cfg, &mut logits)?;
    let token = Picked {
        shape: Shape::new(cfg, layer, w),
        ids: &ids,
        logits: &logits,
        x,
    };
    let shared = shared_job(session, cfg, w, x);
    let with_shared = shared.is_some();
    if crate::gpu::gpu_on()
        && w.oss.is_none()
        && !ids.is_empty()
        && token.with_blobs(session, |blobs| {
            token.run(blobs, shared.flatten(), &mut out)
        })?
    {
        if !with_shared {
            shared_host(session, cfg, w, x, &mut out)?;
        }
        return Ok(out);
    }
    token.host(session, &mut out)?;
    shared_host(session, cfg, w, x, &mut out)?;
    Ok(out)
}

/// Shared expert trên CPU, nhân cổng tại `x` rồi cộng vào `out`. Không làm gì khi model không có shared.
fn shared_host(
    session: &Session,
    cfg: &ExpConfig,
    w: &FfnWeights,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), ExpError> {
    let Some(shared) = &w.shared else {
        return Ok(());
    };
    if cfg.dense() && dense_host(session, cfg, &shared.mats, x, out)? {
        return Ok(());
    }
    let gain = gate_dot(&shared.gate, x);
    let [gate, up, down] = shared.mats.map(|m| m.bytes(session));
    let [gate_ty, up_ty, down_ty] = shared.mats.map(|m| m.ty);
    let mut shexp = vec![0f32; cfg.hidden];
    swiglu_parts(
        gate_ty, up_ty, down_ty, gate, up, down, cfg.hidden, cfg.ffn, x, &mut shexp,
    )?;
    for (slot, value) in out.iter_mut().zip(shexp) {
        *slot += value * gain;
    }
    Ok(())
}

pub(super) fn add_router_bias(w: &FfnWeights, logits: &mut [f32]) {
    if let Some(oss) = &w.oss {
        let pairs = logits.iter_mut().zip(&oss.router_bias);
        pairs.for_each(|(x, b)| *x += b);
    }
}

/// Chọn `top_k` expert theo luật router của model (`select_row`).
pub(super) fn route(cfg: &ExpConfig, logits: &mut [f32]) -> Result<Vec<u32>, ExpError> {
    let mut picked = vec![0u32; cfg.top_k];
    select_row(cfg.router, logits, &mut picked)?;
    Ok(picked)
}

/// Kết quả MoE khi `x` nằm trên card (L1).
pub enum DevFfn {
    /// Đã xếp lên card: `y` là con trỏ device, `cpu` là phần expert trượt tính trên CPU.
    Queued { y: u64, cpu: Option<Vec<f32>> },
    /// Card không nhận; `x` đã đọc về host để chạy `step`.
    Host { x: Vec<f32> },
}

/// L16: phần host sau `moe_gpu_dev`: cập nhật LRU cho expert trúng, tính expert trượt trên CPU
/// (trọng số do card tính). G1 xếp DMA trước khi CPU tính phần trượt.
#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_route_rest(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    layers: &[super::super::weights::LayerWeights],
    x: &[f32],
    rb: &[u32; ROUTE_WORDS],
    since: &mut std::time::Instant,
    mut cache: Option<&mut DecodeCache>,
    admission: &mut Admission,
) -> Result<Option<Vec<f32>>, ExpError> {
    let w = &layers[layer].ffn;
    let hidden = cfg.hidden;
    let intermediate = cfg.ffn;
    let shape = Shape::new(cfg, layer, w);
    let key = |id: u32| shape.key(id);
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
    let mut hits = [key(0); ROUTE_SLOTS];
    let mut count = 0;
    for hit in route.hit_keys(layer) {
        hits[count] = hit;
        count += 1;
    }
    crate::gpu::touch_experts(&hits[..count]);
    let stats = layer_stats();
    if stats {
        layer_add(layer, 0, count as u64);
    }
    let budget = insert_budget();
    let miss: Vec<usize> = route.miss_slots().collect();
    moe_tick(1, since);
    moe_tick(2, since);
    if miss.is_empty() {
        moe_tick(3, since);
        moe_tick(4, since);
        return Ok(None);
    }
    let keys: Vec<ExpertKey> = miss.iter().map(|&i| key(route.ids()[i])).collect();
    let ids: Vec<u32> = miss.iter().map(|&i| route.ids()[i]).collect();
    let mut weights = vec![0f32; cfg.experts];
    for &i in &miss {
        let id = route.ids()[i] as usize;
        weights[id] = route.weight(i);
    }
    let part_lens = w.part_lens.as_slice();
    let types = w.types;
    let cpu = session.with_experts(&keys, |blobs| {
        let early = cache.is_some();
        let mut upload = || -> Result<(), SessionError> {
            let tick = std::time::Instant::now();
            let window = admit_window();
            let mut inserted = 0usize;
            for (index, &k) in keys.iter().enumerate() {
                if let Some(policy) = cache.as_deref_mut() {
                    if !policy.miss(layer, k.expert, inserted < budget) {
                        continue;
                    }
                } else {
                    match admit(admission, k, window, inserted, budget) {
                        Decision::Take => {}
                        Decision::Skip => continue,
                        Decision::Stop => break,
                    }
                }
                inserted += 1;
                drop(shape.hold(k, blobs[index]).map_err(layout_err)?);
            }
            MOE_N[1].fetch_add(inserted as u64, std::sync::atomic::Ordering::Relaxed);
            if stats {
                layer_add(layer, 2, inserted as u64);
                layer_add(layer, 4, tick.elapsed().as_micros() as u64);
            }
            Ok(())
        };
        // G1: DMA trên stream copy gối với phép tính CPU của cùng lượt miss.
        // Router vừa chạy vẫn dùng kết quả CPU, chỉ lần gọi sau thấy slot mới.
        if early {
            upload()?;
            moe_tick(4, since);
        }
        let mut out = vec![0f32; hidden];
        let tick = std::time::Instant::now();
        routed_batched(
            blobs,
            &ids,
            &weights,
            part_lens,
            types,
            hidden,
            intermediate,
            x,
            w.oss.as_ref(),
            &mut out,
        )
        .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
        if stats {
            layer_add(layer, 1, keys.len() as u64);
            layer_add(layer, 3, tick.elapsed().as_micros() as u64);
        }
        moe_tick(3, since);
        MOE_N[0].fetch_add(keys.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if !early {
            upload()?;
            moe_tick(4, since);
        }
        Ok(out)
    })?;
    Ok(Some(cpu))
}
