//! MoE của token chạy liền (`LLMK_GPU_FLOW`) và nạp đủ expert lên card lớn.

use super::*;

/// MoE không đợi host: card tự tra bảng expert, kết quả router vào hàng `layer` của token.
/// `None` khi router của lớp không chạy trên card.
pub(crate) fn step_flow(
    session: &Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    x_dev: u64,
) -> Result<Option<u64>, ExpError> {
    if !w.gpu_route {
        return Ok(None);
    }
    let Some((shared, gate)) = shared_mats(session, cfg, w).zip(w.shared.as_ref()) else {
        return Ok(None);
    };
    let mut inject = vec![0f32; cfg.hc];
    let mut x = vec![0f32; cfg.hidden];
    crate::gpu::flow_route(Some(layer))?;
    let routed = crate::gpu::moe_gpu_dev(
        w.router_bytes(session),
        layer,
        x_dev,
        cfg.hidden,
        shared,
        &gate.gate,
        w.types,
        &mut inject,
        &mut x,
    );
    crate::gpu::flow_route(None)?;
    Ok(routed?.map(|(y, _)| y))
}

/// Cuối token: mọi expert router chọn ở `layer` phải trúng card. Cập nhật LRU và vết router như
/// đường thường.
pub(crate) fn settle_route(
    cfg: &ExpConfig,
    layer: usize,
    rb: &[u32; ROUTE_WORDS],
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
    let missed = route.miss_slots().count();
    if missed != 0 {
        return Err(ExpError::Layout(llmk_env::text!(
            "LLMK_GPU_FLOW: lớp {layer} có {missed} expert không ở trên card",
            "LLMK_GPU_FLOW: layer {layer} has {missed} experts not on the card"
        )));
    }
    trace_route(0, layer, route);
    let keys: Vec<ExpertKey> = route.hit_keys(layer).collect();
    crate::gpu::touch_experts(&keys);
    if layer_stats() {
        layer_add(layer, 0, keys.len() as u64);
    }
    Ok(())
}

/// Expert mà card đang giữ còn RAM không có thì dùng bản trên card, không đọc đĩa. Đúng khi RAM đã trả bớt
/// expert, và khi card đủ chỗ cho mọi expert của model: `fill_card` nạp đủ chúng, RAM không cần bản nào.
/// `LLMK_DETERMINISTIC` không dùng trường hợp sau, vì expert nào tính trên CPU sẽ tuỳ vào RAM đang giữ gì.
pub(crate) fn card_first(session: &Session, total: usize) -> bool {
    session.giving_ram() || card_keeps(total)
}

/// Card đủ chỗ cho cả `total` expert và `fill_card` nạp chúng (gọi trong `Owner::install`).
pub(crate) fn card_keeps(total: usize) -> bool {
    !llmk_env::DETERMINISTIC.on() && crate::gpu::card_fits(total)
}

/// Card chứa được mọi expert của model thì nạp nốt expert còn thiếu, theo lớp rồi ID. Trả số
/// expert đã nạp; 0 khi card không đủ chỗ hoặc đã đủ.
///
/// `LLMK_DETERMINISTIC` không nạp nốt. Ngân sách VRAM cố định của chế độ đó có thể chỉ vừa gần đủ, và
/// nạp tới khi hết chỗ thì tập expert trên card tuỳ vào các lần cấp trước: chuỗi đầu khác chuỗi sau `reset`.
pub(crate) fn fill_card(
    session: &mut Session,
    cfg: &ExpConfig,
    layers: &[super::super::weights::LayerWeights],
) -> Result<usize, ExpError> {
    const CHUNK: usize = 32;
    let total = layers.len() * cfg.experts;
    if llmk_env::DETERMINISTIC.on() || crate::gpu::card_missing(total) == 0 {
        return Ok(0);
    }
    let started = std::time::Instant::now();
    let chunk = CHUNK.min(session.expert_cache().capacity() / 2).max(1);
    let (mut sent, mut bytes) = (0usize, 0usize);
    'card: for (layer, lw) in layers.iter().enumerate() {
        let w = &lw.ffn;
        let keys: Vec<ExpertKey> = (0..cfg.experts as u32)
            .map(|expert| ExpertKey {
                layer: layer as u32,
                expert,
            })
            .filter(|&key| !crate::gpu::expert_cached(key))
            .collect();
        session.expert_cache().want(&keys);
        for part in keys.chunks(chunk) {
            let held = session.with_experts(part, |blobs| {
                let mut held = 0;
                for (&key, blob) in part.iter().zip(blobs) {
                    let hold = crate::gpu::hold_expert(crate::gpu::ExpertJob {
                        key,
                        blob,
                        part_lens: &w.part_lens,
                        types: w.types,
                        hidden: cfg.hidden,
                        intermediate: cfg.ffn,
                    })
                    .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                    if hold.is_none() {
                        break;
                    }
                    held += 1;
                    bytes += blob.len();
                }
                Ok(held)
            })?;
            sent += held;
            if held < part.len() {
                break 'card;
            }
        }
    }
    crate::gpu::copy_wait()?;
    llmk_env::say!(
        "llmk: card chứa đủ expert, nạp thêm {sent} ({:.2} GiB) trong {:.1}s",
        "llmk: the card holds every expert, loaded {sent} more ({:.2} GiB) in {:.1}s",
        bytes as f64 / (1u64 << 30) as f64,
        started.elapsed().as_secs_f64()
    );
    Ok(sent)
}
