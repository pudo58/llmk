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
    let hidden = cfg.hidden;
    let intermediate = cfg.ffn;
    let mut logits = vec![0f32; cfg.experts];
    let mut x = vec![0f32; hidden];
    let mut since = std::time::Instant::now();
    // L16: chọn expert trên card, expert trúng + shared xếp ngay không đợi host.
    if w.gpu_route {
        let shared = {
            let [gate, up, down] = w.shared.map(|m| m.bytes(session));
            crate::gpu::lookup_shared(gate, up, down, intermediate, hidden)
        };
        if let Some(shared) = shared {
            let router = w.router.bytes(session);
            let routed = crate::gpu::moe_gpu_dev(
                router,
                layer,
                x_dev,
                hidden,
                shared,
                &w.shared_gate,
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
    }
    let routed = {
        let router = w.router.bytes(session);
        crate::gpu::try_gemv_many_dev(&[(router, cfg.experts)], x_dev, hidden, &mut [&mut logits])?
    };
    crate::gpu::mix_read(inject, Some(&mut x))?;
    moe_tick(0, &mut since);
    if !routed {
        return Ok(DevFfn::Host { x });
    }
    let shared = {
        let [gate, up, down] = w.shared.map(|m| m.bytes(session));
        crate::gpu::lookup_shared(gate, up, down, intermediate, hidden)
    };
    let Some(shared) = shared else {
        return Ok(DevFfn::Host { x });
    };
    let picked = route(cfg, &mut logits)?;
    let part_lens = w.part_lens.as_slice();
    let gain = gate_dot(&w.shared_gate, &x);
    let keys: Vec<ExpertKey> = picked
        .iter()
        .map(|&id| ExpertKey {
            layer: layer as u32,
            expert: id,
        })
        .collect();
    let budget = insert_budget();
    let types = w.types;
    let queued = session.with_experts(&keys, |blobs| {
        let mut holds = Vec::with_capacity(keys.len());
        let mut gpu_keys = Vec::with_capacity(keys.len());
        let mut gpu_scales = Vec::with_capacity(keys.len());
        let mut cpu_index = Vec::new();
        for (index, key) in keys.iter().copied().enumerate() {
            let hold = if crate::gpu::expert_cached(key) {
                crate::gpu::hold_expert(crate::gpu::ExpertJob {
                    key,
                    blob: blobs[index],
                    part_lens,
                    types,
                    hidden,
                    intermediate,
                })
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?
            } else {
                None
            };
            match hold {
                Some(hold) => {
                    holds.push(hold);
                    gpu_keys.push(key);
                    gpu_scales.push(logits[key.expert as usize]);
                }
                None => cpu_index.push(index),
            }
        }
        moe_tick(1, &mut since);
        let Some(y) = crate::gpu::moe_routed_begin(
            &gpu_keys,
            &gpu_scales,
            &x,
            x_dev,
            hidden,
            intermediate,
            Some((shared, gain)),
        )
        .map_err(|err| SessionError::ExpertLayout(err.to_string()))?
        else {
            return Ok(None);
        };
        moe_tick(2, &mut since);
        let cpu = if cpu_index.is_empty() {
            None
        } else {
            let cpu_blobs: Vec<&[u8]> = cpu_index.iter().map(|&i| blobs[i]).collect();
            let cpu_picked: Vec<u32> = cpu_index.iter().map(|&i| picked[i]).collect();
            let mut cpu_out = vec![0f32; hidden];
            routed_batched(
                &cpu_blobs,
                &cpu_picked,
                &logits,
                part_lens,
                types,
                hidden,
                intermediate,
                &x,
                &mut cpu_out,
            )
            .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            Some(cpu_out)
        };
        moe_tick(3, &mut since);
        // Kernel MoE còn xếp trên stream khi bỏ hold: copy expert mới vào slot cũ chỉ chạy
        // sau mọi kernel đã xếp (`Device::upload_queued` ghi `compute_done` trước copy).
        drop(holds);
        MOE_N[0].fetch_add(cpu_index.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let window = admit_window();
        let mut inserted = 0usize;
        for &index in &cpu_index {
            if window > 0 {
                let room = inserted < budget;
                if !ghost(admission, keys[index], window, room) {
                    continue;
                }
            } else if inserted == budget {
                break;
            }
            inserted += 1;
            let hold = crate::gpu::hold_expert(crate::gpu::ExpertJob {
                key: keys[index],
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
        moe_tick(4, &mut since);
        Ok(Some((y, cpu)))
    })?;
    Ok(match queued {
        Some((y, cpu)) => DevFfn::Queued { y, cpu },
        None => DevFfn::Host { x },
    })
}

pub(super) fn gate_dot(gate_vec: &[f32], x: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    for (w, v) in gate_vec.iter().zip(x) {
        dot += w * v;
    }
    sigmoid(dot)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gpu_routed(
    session: &mut Session,
    layer: usize,
    picked: &[u32],
    logits: &[f32],
    gate_ty: llmk_cpu::GemvDType,
    up_ty: llmk_cpu::GemvDType,
    down_ty: llmk_cpu::GemvDType,
    part_lens: &[usize],
    hidden: usize,
    intermediate: usize,
    x: &[f32],
    out: &mut [f32],
    shared: Option<crate::gpu::SharedMats>,
    gain: f32,
) -> Result<(bool, bool), ExpError> {
    if !crate::gpu::gpu_on() || picked.is_empty() {
        return Ok((false, false));
    }
    let keys: Vec<ExpertKey> = picked
        .iter()
        .map(|&id| ExpertKey {
            layer: layer as u32,
            expert: id,
        })
        .collect();
    let budget = insert_budget();
    session
        .with_experts(&keys, |blobs| {
            // Expert đã trên card tính trên card; expert miss tính trên CPU cùng lúc,
            // đọc thẳng RAM, không chép 2 MB qua PCIe trên đường găng.
            let mut holds = Vec::with_capacity(keys.len());
            let mut gpu_keys = Vec::with_capacity(keys.len());
            let mut gpu_scales = Vec::with_capacity(keys.len());
            let mut cpu_index = Vec::new();
            for (index, key) in keys.iter().copied().enumerate() {
                let hold = if crate::gpu::expert_cached(key) {
                    crate::gpu::hold_expert(crate::gpu::ExpertJob {
                        key,
                        blob: blobs[index],
                        part_lens,
                        types: [gate_ty, up_ty, down_ty],
                        hidden,
                        intermediate,
                    })
                    .map_err(|err| SessionError::ExpertLayout(err.to_string()))?
                } else {
                    None
                };
                match hold {
                    Some(hold) => {
                        holds.push(hold);
                        gpu_keys.push(key);
                        gpu_scales.push(logits[key.expert as usize]);
                    }
                    None => cpu_index.push(index),
                }
            }
            let pending = crate::gpu::moe_routed_begin(
                &gpu_keys,
                &gpu_scales,
                x,
                0,
                hidden,
                intermediate,
                shared.map(|mats| (mats, gain)),
            )
            .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            let Some(y_dev) = pending else {
                return Ok((false, false));
            };
            let mut cpu_out = vec![0f32; hidden];
            if !cpu_index.is_empty() {
                let cpu_blobs: Vec<&[u8]> = cpu_index.iter().map(|&i| blobs[i]).collect();
                let cpu_picked: Vec<u32> = cpu_index.iter().map(|&i| picked[i]).collect();
                let ran = routed_batched(
                    &cpu_blobs,
                    &cpu_picked,
                    logits,
                    part_lens,
                    [gate_ty, up_ty, down_ty],
                    hidden,
                    intermediate,
                    x,
                    &mut cpu_out,
                );
                if let Err(err) = ran {
                    // Card vẫn đang chạy trên scratch; đợi xong trước khi trả lỗi.
                    let mut sink = vec![0f32; hidden];
                    let _ = crate::gpu::moe_routed_finish(y_dev, &mut sink);
                    return Err(SessionError::ExpertLayout(err.to_string()));
                }
            }
            crate::gpu::moe_routed_finish(y_dev, out)
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            drop(holds);
            for (slot, value) in out.iter_mut().zip(&cpu_out) {
                *slot += value;
            }
            // Đưa vài expert miss lên card cho token sau. Copy chạy trên stream riêng, không đợi.
            for &index in cpu_index.iter().take(budget) {
                let hold = crate::gpu::hold_expert(crate::gpu::ExpertJob {
                    key: keys[index],
                    blob: blobs[index],
                    part_lens,
                    types: [gate_ty, up_ty, down_ty],
                    hidden,
                    intermediate,
                })
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                drop(hold);
            }
            Ok((true, shared.is_some()))
        })
        .map_err(ExpError::from)
}
