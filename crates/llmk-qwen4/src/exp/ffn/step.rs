//! Bước FFN decode trên host: router, expert trúng trên card, phần còn lại trên CPU.

use super::*;

pub fn step(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    x: &[f32],
) -> Result<Vec<f32>, ExpError> {
    let hidden = cfg.hidden;
    let intermediate = cfg.ffn;
    let mut logits = vec![0f32; cfg.experts];
    w.router.gemv(session, x, &mut logits)?;
    let picked = route(cfg, &mut logits)?;
    let [gate_ty, up_ty, down_ty] = w.types;
    let part_lens = w.part_lens.as_slice();
    let mut out = vec![0f32; hidden];
    let gain = gate_dot(&w.shared_gate, x);
    let shared_mats = {
        let [gate, up, down] = w.shared.map(|m| m.bytes(session));
        crate::gpu::lookup_shared(gate, up, down, intermediate, hidden)
    };
    let (gpu_routed, gpu_shared) = gpu_routed(
        session,
        layer,
        &picked,
        &logits,
        gate_ty,
        up_ty,
        down_ty,
        part_lens,
        hidden,
        intermediate,
        x,
        &mut out,
        shared_mats,
        gain,
    )?;
    let parallel = !gpu_routed
        && cfg.top_k > 1
        && session.expert_cache().capacity() >= cfg.top_k
        && WorkerPool::with_current(|pool| pool.is_some_and(|pool| pool.workers() > 1));
    if !gpu_routed && !parallel {
        let mut scratch = vec![0f32; hidden];
        for &id in &picked {
            let scale = logits[id as usize];
            scratch.fill(0.0);
            session.with_expert(
                ExpertKey {
                    layer: layer as u32,
                    expert: id,
                },
                |blob| {
                    let ew = expert_weights_from_packed(blob, part_lens, hidden, intermediate)
                        .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                    let _hold = crate::gpu::hold_expert(crate::gpu::ExpertJob {
                        key: ExpertKey {
                            layer: layer as u32,
                            expert: id,
                        },
                        blob,
                        part_lens,
                        types: [gate_ty, up_ty, down_ty],
                        hidden,
                        intermediate,
                    })
                    .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                    swiglu_parts(
                        gate_ty,
                        up_ty,
                        down_ty,
                        ew.gate,
                        ew.up,
                        ew.down,
                        hidden,
                        intermediate,
                        x,
                        &mut scratch,
                    )
                    .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                    Ok(())
                },
            )?;
            for (slot, value) in out.iter_mut().zip(scratch.iter()) {
                *slot += scale * value;
            }
        }
    } else if !gpu_routed && !crate::gpu::gpu_on() {
        let keys: Vec<ExpertKey> = picked
            .iter()
            .map(|&id| ExpertKey {
                layer: layer as u32,
                expert: id,
            })
            .collect();
        session.with_experts(&keys, |blobs| {
            routed_batched(
                blobs,
                &picked,
                &logits,
                part_lens,
                [gate_ty, up_ty, down_ty],
                hidden,
                intermediate,
                x,
                &mut out,
            )
            .map_err(|err| SessionError::ExpertLayout(err.to_string()))
        })?;
    } else if !gpu_routed {
        let keys: Vec<ExpertKey> = picked
            .iter()
            .map(|&id| ExpertKey {
                layer: layer as u32,
                expert: id,
            })
            .collect();
        let mut scratch = vec![0f32; hidden];
        session.with_experts(&keys, |blobs| {
            add_routed(
                &picked,
                &logits,
                hidden,
                &mut out,
                &mut scratch,
                &|index, _, dst| {
                    let ew =
                        expert_weights_from_packed(blobs[index], part_lens, hidden, intermediate)
                            .map_err(|_| llmk_cpu::GemvError::Shape)?;
                    let _hold = crate::gpu::hold_expert(crate::gpu::ExpertJob {
                        key: ExpertKey {
                            layer: layer as u32,
                            expert: picked[index],
                        },
                        blob: blobs[index],
                        part_lens,
                        types: [gate_ty, up_ty, down_ty],
                        hidden,
                        intermediate,
                    })?;
                    swiglu_parts(
                        gate_ty,
                        up_ty,
                        down_ty,
                        ew.gate,
                        ew.up,
                        ew.down,
                        hidden,
                        intermediate,
                        x,
                        dst,
                    )
                },
            )
            .map_err(|err| SessionError::ExpertLayout(err.to_string()))
        })?;
    }
    if !gpu_shared {
        let [gate_s, up_s, down_s] = w.shared.map(|m| m.bytes(session));
        let [gate_ty, up_ty, down_ty] = w.shared.map(|m| m.ty);
        let mut shexp = vec![0f32; hidden];
        swiglu_parts(
            gate_ty,
            up_ty,
            down_ty,
            gate_s,
            up_s,
            down_s,
            hidden,
            intermediate,
            x,
            &mut shexp,
        )?;
        for (slot, value) in out.iter_mut().zip(shexp) {
            *slot += value * gain;
        }
    }
    Ok(out)
}

/// Softmax, top-k, chuẩn hoá lại khối lượng của các expert được chọn.
pub(super) fn route(cfg: &ExpConfig, logits: &mut [f32]) -> Result<Vec<u32>, ExpError> {
    softmax(logits);
    let mut picked = vec![0u32; cfg.top_k];
    top_k_indices(logits, cfg.top_k, &mut picked)
        .map_err(|err| ExpError::Layout(err.to_string()))?;
    let mut mass = 0.0f32;
    for &id in &picked {
        mass += logits[id as usize];
    }
    if mass > 0.0 {
        for &id in &picked {
            logits[id as usize] /= mass;
        }
    }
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
    let key = |id: u32| ExpertKey {
        layer: layer as u32,
        expert: id,
    };
    let route = Routed::new(rb, cfg.top_k);
    if route.ids().iter().any(|&id| id as usize >= cfg.experts) {
        return Err(ExpError::Layout("moe_route trả ID expert lệch".into()));
    }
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
    let prefetched = cache.as_ref().is_some_and(|c| c.prefetched(layer));
    let budget = insert_budget().saturating_sub(usize::from(prefetched));
    if let Some(policy) = cache.as_deref_mut()
        && let Some(id) = policy.observe(layer, route)
        && insert_budget() > 0
        && let Some(next) = layers.get(layer + 1)
    {
        let k = ExpertKey {
            layer: (layer + 1) as u32,
            expert: id as u32,
        };
        // Chỉ dùng expert có sẵn trong RAM. GPU đọc xong lớp hiện tại
        // trước khi stream copy ghi đè slot, lớp sau đợi DMA trước khi route.
        if !crate::gpu::expert_cached(k) && upload_from_ram(session, cfg, &next.ffn, k)? {
            policy.uploaded(layer + 1, id);
        }
        moe_tick(4, since);
    }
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
                } else if window > 0 {
                    let room = inserted < budget;
                    if !ghost(admission, k, window, room) {
                        continue;
                    }
                } else if inserted == budget {
                    break;
                }
                inserted += 1;
                let hold = crate::gpu::hold_expert(crate::gpu::ExpertJob {
                    key: k,
                    blob: blobs[index],
                    part_lens,
                    types,
                    hidden,
                    intermediate,
                })
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                drop(hold);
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
