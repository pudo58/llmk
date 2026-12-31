//! Bước FFN decode khi residual nằm trên card (L1).

use super::*;

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_dev(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    layers: &[super::super::weights::LayerWeights],
    x_dev: u64,
    inject: &mut [f32],
    cache: Option<&mut DecodeCache>,
    admission: &mut Admission,
) -> Result<DevFfn, ExpError> {
    if layer == 0 {
        admission.clock += 1;
    }
    let w = &layers[layer].ffn;
    if let Some(y) = dense_step(session, cfg, w, x_dev)? {
        // Một luồng residual: inject luôn bằng 0, không cần đọc về.
        inject.fill(0.0);
        return Ok(DevFfn::Queued { y, cpu: None });
    }
    let mut logits = vec![0f32; cfg.experts];
    let mut x = vec![0f32; cfg.hidden];
    let mut since = std::time::Instant::now();
    // L16: chọn expert trên card, expert trúng + shared xếp ngay không đợi host.
    if w.gpu_route
        && let Some(shared) = shared_mats(session, cfg, w)
        && let Some(SharedWeights { gate, .. }) = &w.shared
    {
        let routed = crate::gpu::moe_gpu_dev(
            w.router_bytes(session),
            layer,
            x_dev,
            cfg.hidden,
            shared,
            gate,
            w.types,
            inject,
            &mut x,
        )?;
        if let Some((y, rb)) = routed {
            moe_tick(0, &mut since);
            let cpu = gpu_route_rest(
                session, cfg, layer, layers, &x, &rb, &mut since, cache, admission,
            )?;
            return Ok(DevFfn::Queued { y, cpu });
        }
    }
    let router = [(w.router_bytes(session), cfg.experts)];
    let routed = crate::gpu::try_gemv_many_dev(&router, x_dev, cfg.hidden, &mut [&mut logits])?;
    crate::gpu::mix_read(inject, Some(&mut x))?;
    moe_tick(0, &mut since);
    if !routed {
        return Ok(DevFfn::Host { x });
    }
    let Some(shared) = shared_job(session, cfg, w, &x) else {
        return Ok(DevFfn::Host { x });
    };
    add_router_bias(w, &mut logits);
    let ids = route(cfg, &mut logits)?;
    let token = Picked {
        shape: Shape::new(cfg, layer, w),
        ids: &ids,
        logits: &logits,
        x: &x,
    };
    if let Some(oss) = &w.oss {
        return oss::token_dev(session, &token, oss, x_dev, (cfg, layers), admission);
    }
    let queued = session.with_experts(&token.keys(), |blobs| {
        token.queue(blobs, x_dev, shared, admission, &mut since)
    })?;
    Ok(match queued {
        Some((y, cpu)) => DevFfn::Queued { y, cpu },
        None => DevFfn::Host { x },
    })
}
