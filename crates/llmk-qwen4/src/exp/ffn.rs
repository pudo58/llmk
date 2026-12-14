use std::sync::atomic::{AtomicBool, Ordering};

use llmk_core::{ExpertKey, Session, SessionError};
use llmk_cpu::{GemvDType, GemvError, WorkerPool, gemv};

use super::ExpError;
use super::config::ExpConfig;
use super::decode_cache::DecodeCache;
use super::math::sigmoid;
use super::weights::FfnWeights;
use crate::moe::{add_routed, expert_weights_from_packed, swiglu_parts, top_k_indices};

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
fn route(cfg: &ExpConfig, logits: &mut [f32]) -> Result<Vec<u32>, ExpError> {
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

/// MoE với `x` đã nằm trên card: router trên card, một lần đợi đọc logits, `x` và
/// `inject`; expert trúng cache cùng shared xếp lên card, expert trượt tính trên CPU
/// cùng lúc. Không đợi kết quả: caller cộng thẳng vào residual trên card.
/// Thời gian các pha MoE trên đường GPU (µs, cộng dồn tới lần `moe_note` kế):
/// router+đợi, chọn+giữ expert, xếp kernel, expert CPU, chép expert mới.
static MOE_US: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// Số expert chạy CPU (trượt thật) và số expert chép lên card, cộng dồn tới `moe_note`.
static MOE_N: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// D4: bộ đếm MoE theo lớp khi `LLMK_PROFILE=1`, cộng dồn tới `moe_layers_take`:
/// lượt chọn trúng card, expert tính trên CPU, expert chép lên card, µs CPU tính, µs chép.
static MOE_LAYER: [[std::sync::atomic::AtomicU64; 5]; MOE_LAYER_MAX] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; MOE_LAYER_MAX];
const MOE_LAYER_MAX: usize = 128;

fn layer_stats() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PROFILE.on())
}

fn layer_add(layer: usize, field: usize, value: u64) {
    if let Some(row) = MOE_LAYER.get(layer) {
        row[field].fetch_add(value, std::sync::atomic::Ordering::Relaxed);
    }
}

/// D4: lấy rồi đặt lại bộ đếm theo lớp của `layers` lớp đầu.
pub(crate) fn moe_layers_take(layers: usize) -> Vec<[u64; 5]> {
    MOE_LAYER
        .iter()
        .take(layers)
        .map(|row| std::array::from_fn(|i| row[i].swap(0, std::sync::atomic::Ordering::Relaxed)))
        .collect()
}

/// Lịch sử trượt chỉ thuộc chuỗi đang chạy, độc lập với các slot expert đã nạp.
#[derive(Default)]
pub(super) struct Admission {
    clock: u64,
    ghosts: std::collections::HashMap<ExpertKey, u64>,
}

/// Cửa sổ (token) của bộ lọc nhận: expert trượt chỉ được chép lên card nếu đã trượt một
/// lần trong `LLMK_GPU_ADMIT` token gần nhất. 0 = nhận mọi expert trượt (như trước).
fn admit_window() -> u64 {
    static WINDOW: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *WINDOW.get_or_init(|| llmk_env::GPU_ADMIT.parse().unwrap_or(ADMIT_DEFAULT))
}

/// Đo trên RTX 4060 (mục 10): 0 → 18,4 lần chép và 20,9 expert trượt/token;
/// 16 → 3,8 lần chép và 19,4 expert trượt/token.
const ADMIT_DEFAULT: u64 = 16;

/// `try_admit`: có nhận `key` không (xoá khỏi danh sách ma khi nhận). Không thử thì chỉ ghi.
fn ghost(admission: &mut Admission, key: ExpertKey, window: u64, try_admit: bool) -> bool {
    let now = admission.clock;
    let map = &mut admission.ghosts;
    let recent = map
        .get(&key)
        .is_some_and(|&seen| now.saturating_sub(seen) <= window);
    if try_admit && recent {
        map.remove(&key);
        return true;
    }
    map.insert(key, now);
    if map.len() > 1 << 16 {
        map.retain(|_, seen| now.saturating_sub(*seen) <= window);
    }
    false
}

fn moe_tick(phase: usize, since: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    MOE_US[phase].fetch_add(
        now.duration_since(*since).as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    *since = now;
}

/// `moe_wait_ms=.. moe_route_ms=.. moe_enq_ms=.. moe_cpu_ms=.. moe_ins_ms=..`, rồi đặt lại.
pub fn moe_note() -> String {
    let take = |i: usize| MOE_US[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
    let count = |i: usize| MOE_N[i].swap(0, std::sync::atomic::Ordering::Relaxed);
    format!(
        "moe_wait_ms={:.1} moe_route_ms={:.1} moe_enq_ms={:.1} moe_cpu_ms={:.1} moe_ins_ms={:.1} moe_cpu_n={} moe_ins_n={}",
        take(0),
        take(1),
        take(2),
        take(3),
        take(4),
        count(0),
        count(1)
    )
}

/// L16: `LLMK_GPU_ROUTE=0` tắt chọn expert trên card (về đường host của L12).
fn gpu_route_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_ROUTE.on())
}

/// L16: phần host sau `moe_gpu_dev`: cập nhật LRU cho expert trúng, tính expert trượt trên CPU
/// (trọng số do card tính). G1 xếp DMA trước khi CPU tính phần trượt.
#[allow(clippy::too_many_arguments)]
fn gpu_route_rest(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    layers: &[super::weights::LayerWeights],
    x: &[f32],
    rb: &[u32; 25],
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
    let mut hits = [key(0); 8];
    let mut count = 0;
    for i in 0..8 {
        if rb[i] >= 256 {
            return Err(ExpError::Layout("moe_route trả ID expert lệch".into()));
        }
        if rb[16 + i] != 0 {
            hits[count] = key(rb[i]);
            count += 1;
        }
    }
    crate::gpu::touch_experts(&hits[..count]);
    let stats = layer_stats();
    if stats {
        layer_add(layer, 0, count as u64);
    }
    let prefetched = cache.as_ref().is_some_and(|c| c.prefetched(layer));
    let budget = insert_budget().saturating_sub(usize::from(prefetched));
    if let Some(policy) = cache.as_deref_mut()
        && let Some(id) = policy.observe(layer, rb)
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
    let miss: Vec<usize> = (0..8).filter(|&i| rb[16 + i] == 0).collect();
    moe_tick(1, since);
    moe_tick(2, since);
    if miss.is_empty() {
        moe_tick(3, since);
        moe_tick(4, since);
        return Ok(None);
    }
    let keys: Vec<ExpertKey> = miss.iter().map(|&i| key(rb[i])).collect();
    let ids: Vec<u32> = miss.iter().map(|&i| rb[i]).collect();
    let mut weights = vec![0f32; cfg.experts];
    for &i in &miss {
        let id = rb[i] as usize;
        weights[id] = f32::from_bits(rb[8 + i]);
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

/// Prefill theo lô chỉ chạy khi router nằm trên card (L16).
pub(crate) fn chunk_ready(cfg: &ExpConfig) -> bool {
    gpu_route_on() && cfg.experts == 256 && cfg.top_k == 8
}

/// Một token của lô sau pha router: đầu ra trên card (chưa có expert trượt), kết quả router
/// (`[id; 8] [trọng số; 8] [trúng; 8]`) và `x` cho expert trượt.
pub(crate) struct ChunkTok {
    pub y: u64,
    rb: [u32; 25],
    x: Vec<f32>,
    /// Bước A2: `x` đã nằm trên card (căn 16 byte) cho expert trượt; 0 là chép từ `x`.
    xd: u64,
}

impl ChunkTok {
    /// 8 ID expert router chọn cho token (có sau `chunk_route`/`chunk_collect`).
    pub(crate) fn ids(&self) -> &[u32] {
        &self.rb[..8]
    }
}

/// Bước 2: thời gian (µs) vòng chép expert trượt lên card của prefill theo lô, gồm cả lúc đợi
/// luồng đọc SSD đưa expert tới (`pcie_upload_ms`).
static PCIE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lấy rồi đặt lại `PCIE_US` (ms).
pub(crate) fn take_pcie_ms() -> f64 {
    PCIE_US.swap(0, Ordering::Relaxed) as f64 / 1000.0
}

/// Bước 1: `LLMK_PREFILL_WARM_RAM` (mặc định bật): làm nóng cache RAM trước cache card.
pub(crate) fn warm_ram_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PREFILL_WARM_RAM.on())
}

/// Bước 1: đưa expert trong cửa sổ cuối prompt về đầu LRU của cache RAM theo lần dùng gần nhất
/// (cũ tới mới), tối đa sức chứa trừ 64 slot. Expert chưa có trong RAM được đọc (song song, như đuôi cũ từng đọc), để
/// decode ở mức RAM nhỏ (8 GiB) không trượt RAM nhiều. Trả số expert đã đọc từ SSD.
pub(crate) fn warm_ram(session: &mut Session, keys: &[ExpertKey]) -> Result<usize, ExpError> {
    let cap = session.expert_cache().capacity().saturating_sub(64);
    let keys = &keys[keys.len().saturating_sub(cap)..];
    let mut read = 0usize;
    for chunk in keys.chunks(256) {
        read += chunk
            .iter()
            .filter(|k| !session.expert_cache().contains(**k))
            .count();
        session.with_experts(chunk, |_| Ok(()))?;
    }
    Ok(read)
}

fn upload_from_ram(
    session: &mut Session,
    cfg: &ExpConfig,
    w: &FfnWeights,
    k: ExpertKey,
) -> Result<bool, ExpError> {
    if !session.expert_cache().contains(k) {
        return Ok(false);
    }
    Ok(session.with_expert(k, |blob| {
        crate::gpu::hold_expert(crate::gpu::ExpertJob {
            key: k,
            blob,
            part_lens: &w.part_lens,
            types: w.types,
            hidden: cfg.hidden,
            intermediate: cfg.ffn,
        })
        .map(|hold| hold.is_some())
        .map_err(|err| SessionError::ExpertLayout(err.to_string()))
    })?)
}

/// Bước 1: làm nóng cache expert trên card sau prefill theo lô, thay cho đuôi chạy từng token.
/// `keys` xếp từ nguội tới nóng: expert nóng nhất chèn sau cùng nên đứng ở đầu MRU. Chỉ dùng
/// expert đã nằm trong cache RAM: không đọc thêm SSD, Standby List không đổi. Trả
/// (chép lên card, đã trên card, bỏ qua).
pub(crate) fn warm(
    session: &mut Session,
    cfg: &ExpConfig,
    ffns: &[&FfnWeights],
    keys: &[ExpertKey],
) -> Result<(usize, usize, usize), ExpError> {
    let (mut up, mut touched, mut skipped) = (0usize, 0usize, 0usize);
    for &k in keys {
        if crate::gpu::expert_cached(k) {
            crate::gpu::touch_experts(&[k]);
            touched += 1;
            continue;
        }
        let Some(w) = ffns.get(k.layer as usize) else {
            skipped += 1;
            continue;
        };
        if upload_from_ram(session, cfg, w, k)? {
            up += 1;
        } else {
            skipped += 1;
        }
    }
    Ok((up, touched, skipped))
}

/// Pha 1 của MoE theo lô: router + expert trúng + shared xếp lên card như `step_dev` (L16),
/// expert trượt để dành cho `chunk_cpu` gom cả lô.
pub(crate) fn chunk_route(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    x_dev: u64,
    inject: &mut [f32],
    defer: u64,
) -> Result<ChunkTok, ExpError> {
    let hidden = cfg.hidden;
    let intermediate = cfg.ffn;
    let mut since = std::time::Instant::now();
    let shared = {
        let [gate, up, down] = w.shared.map(|m| m.bytes(session));
        crate::gpu::lookup_shared(gate, up, down, intermediate, hidden)
    }
    .ok_or_else(|| ExpError::Layout(format!("shared expert lớp {layer} không ở card")))?;
    let router = w.router.bytes(session);
    let mut x = vec![0f32; hidden];
    // M3: `defer != 0`: kết quả router + HC chép sang ô device của token, không đợi card;
    // `chunk_collect` đọc cả lớp một lần.
    crate::gpu::set_route_defer(defer);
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
    );
    crate::gpu::set_route_defer(0);
    let (y, rb) =
        routed?.ok_or_else(|| ExpError::Layout(format!("router lớp {layer} rời card")))?;
    moe_tick(0, &mut since);
    if defer != 0 {
        return Ok(ChunkTok {
            y,
            rb,
            x: Vec::new(),
            xd: 0,
        });
    }
    let hits: Vec<ExpertKey> = (0..8)
        .filter(|&i| rb[16 + i] != 0)
        .map(|i| ExpertKey {
            layer: layer as u32,
            expert: rb[i],
        })
        .collect();
    crate::gpu::touch_experts(&hits);
    moe_tick(1, &mut since);
    moe_tick(2, &mut since);
    Ok(ChunkTok { y, rb, x, xd: 0 })
}

/// D5: pha router + expert trúng của cả lô trong lượt kiểm. Hàm trả về ngay khi card chọn
/// expert xong, các GEMV expert trúng còn chạy, nên `chunk_cpu` tính song song với card. Kết quả
/// từng token trùng bit với `chunk_route`. `bufs = (x, inj, rb, ys)` trên card: `x` là
/// `[n, hidden]` và `inj` là `[n, hc]` do HC theo lô ghi, `rb` nhận 128 byte mỗi token, `ys`
/// (`[n, hidden]`) nhận đầu ra của expert trúng + shared. `None`: card không chạy được, chưa
/// xếp lệnh nào, caller về `chunk_route` từng token.
pub(crate) fn chunk_route_many(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    (x, inj, rb, ys): (u64, u64, u64, u64),
    n: usize,
    inject: &mut [f32],
) -> Result<Option<Vec<ChunkTok>>, ExpError> {
    let hidden = cfg.hidden;
    let mut since = std::time::Instant::now();
    let shared = {
        let [gate, up, down] = w.shared.map(|m| m.bytes(session));
        crate::gpu::lookup_shared(gate, up, down, cfg.ffn, hidden)
    }
    .ok_or_else(|| ExpError::Layout(format!("shared expert lớp {layer} không ở card")))?;
    let router = w.router.bytes(session);
    if inject.len() != n * cfg.hc {
        return Err(ExpError::Layout("inject của lô lệch kích thước".into()));
    }
    let mut early = vec![0f32; n * (32 + cfg.hc + hidden)];
    if !crate::gpu::moe_gpu_many(
        router,
        layer,
        hidden,
        shared,
        &w.shared_gate,
        w.types,
        (x, rb, ys),
        n,
        (inj, cfg.hc),
        &mut early,
    )? {
        return Ok(None);
    }
    let (words, rest) = early.split_at(n * 32);
    let (inj_host, mixed) = rest.split_at(n * cfg.hc);
    inject.copy_from_slice(inj_host);
    let mut toks = Vec::with_capacity(n);
    for t in 0..n {
        let mut rb = [0u32; 25];
        for (i, word) in rb.iter_mut().enumerate() {
            *word = words[t * 32 + i].to_bits();
        }
        let hits: Vec<ExpertKey> = (0..8)
            .filter(|&i| rb[16 + i] != 0)
            .map(|i| ExpertKey {
                layer: layer as u32,
                expert: rb[i],
            })
            .collect();
        crate::gpu::touch_experts(&hits);
        toks.push(ChunkTok {
            y: ys + (t * hidden * 4) as u64,
            rb,
            x: mixed[t * hidden..(t + 1) * hidden].to_vec(),
            xd: 0,
        });
    }
    moe_tick(0, &mut since);
    Ok(Some(toks))
}

/// Bước A2: `LLMK_GPU_MOE_ROUTE_BATCH` (mặc định bật): router + shared expert của cả lô prefill
/// chạy theo lô trên card thay cho vòng `chunk_route` từng token. `0` về đường từng token.
pub(crate) fn route_batch_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_MOE_ROUTE_BATCH.on())
}

/// Bước A2: pha 1 của MoE cho cả lô một lần. `bufs = (x, inj, ys)` trên card: `x` là
/// `[n, hidden]` (mixed của HC), `inj` là `[n, hc]`, `ys` (`[n, hidden]`) nhận đầu ra
/// shared đã nhân gain. Mọi expert routed báo trượt nên `chunk_cpu` tính hết (prefill ở
/// 24 GiB vốn không có expert trúng). `inject` (`[n, hc]`) cho combine. `None` khi card
/// không chạy được; caller về `chunk_route` từng token.
pub(crate) fn chunk_route_batch(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    (x, inj, ys): (u64, u64, u64),
    n: usize,
    inject: &mut [f32],
) -> Result<Option<Vec<ChunkTok>>, ExpError> {
    let hidden = cfg.hidden;
    let intermediate = cfg.ffn;
    let mut since = std::time::Instant::now();
    let shared = {
        let [gate, up, down] = w.shared.map(|m| m.bytes(session));
        crate::gpu::lookup_shared(gate, up, down, intermediate, hidden)
    }
    .ok_or_else(|| ExpError::Layout(format!("shared expert lớp {layer} không ở card")))?;
    let router = w.router.bytes(session);
    let mut rbs = vec![[0u32; 25]; n];
    if !crate::gpu::moe_route_batch(router, x, hidden, shared, &w.shared_gate, ys, &mut rbs)? {
        return Ok(None);
    }
    // F: bỏ DtoH của toàn bộ activation nếu cả hai đường expert dùng x_dev.
    // Hàng nào thực sự rơi về CPU được lấy riêng ngay trước routed_batched.
    let lazy = crate::gpu::dense_stage() >= 7 && chunk_gpu_on() && !chunk_gemm_on();
    let mut mixed = Vec::new();
    if !lazy {
        mixed.resize(n * hidden, 0.);
        crate::gpu::dev_read(x, &mut mixed)?;
    }
    crate::gpu::dev_read(inj, inject)?;
    let toks = rbs
        .into_iter()
        .enumerate()
        .map(|(t, rb)| ChunkTok {
            y: ys + (t * hidden * 4) as u64,
            rb,
            x: if lazy {
                Vec::new()
            } else {
                mixed[t * hidden..(t + 1) * hidden].to_vec()
            },
            xd: x + (t * hidden * 4) as u64,
        })
        .collect();
    moe_tick(0, &mut since);
    Ok(Some(toks))
}

/// M3: `LLMK_PREFILL_DEFER` (mặc định bật): prefill theo lô không đợi router từng token.
pub(crate) fn chunk_defer_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PREFILL_DEFER.on())
}

/// M3: đọc kết quả router hoãn của cả lớp (một lần đợi card), điền `rb`/`x` từng token,
/// `inject` (`[n, hc]`) cho combine, rồi cập nhật LRU expert trúng như `chunk_route`.
pub(crate) fn chunk_collect(
    cfg: &ExpConfig,
    layer: usize,
    toks: &mut [ChunkTok],
    base: u64,
    inject: &mut [f32],
) -> Result<(), ExpError> {
    let hidden = cfg.hidden;
    let mut since = std::time::Instant::now();
    let mut rbs = vec![[0u32; 25]; toks.len()];
    let mut mixed = vec![0f32; toks.len() * hidden];
    crate::gpu::route_slots_read(base, &mut rbs, inject, &mut mixed)?;
    for (t, tok) in toks.iter_mut().enumerate() {
        tok.rb = rbs[t];
        tok.x = mixed[t * hidden..(t + 1) * hidden].to_vec();
        let hits: Vec<ExpertKey> = (0..8)
            .filter(|&i| tok.rb[16 + i] != 0)
            .map(|i| ExpertKey {
                layer: layer as u32,
                expert: tok.rb[i],
            })
            .collect();
        crate::gpu::touch_experts(&hits);
    }
    moe_tick(0, &mut since);
    Ok(())
}

/// Expert trượt của một token: (chỉ số trong `unique`, ID theo thứ tự trượt, trọng số theo ID).
type MissPlan = (Vec<usize>, Vec<u32>, Vec<f32>);

/// Bước A: đầu ra phần trượt của từng token và buffer card giữ chúng (0 khi ở host).
type ChunkMoe = (Vec<Option<Vec<f32>>>, u64);

/// Pha 2 của MoE theo lô: gom expert trượt của mọi token theo expert, lấy mỗi expert từ cache
/// RAM một lần, rồi tính phần CPU của từng token đúng như `gpu_route_rest` (cùng thứ tự cộng,
/// nên bit-identical). Chép expert mới lên card theo thứ tự token, mỗi expert nhiều nhất một lần.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chunk_cpu(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    w: &FfnWeights,
    toks: &[ChunkTok],
    dev_out: bool,
    admission: &mut Admission,
    mut cache: Option<&mut DecodeCache>,
) -> Result<ChunkMoe, ExpError> {
    if layer == 0 {
        admission.clock += toks.len() as u64;
    }
    let hidden = cfg.hidden;
    let intermediate = cfg.ffn;
    let mut since = std::time::Instant::now();
    let mut unique: Vec<ExpertKey> = Vec::new();
    let mut by_id = vec![usize::MAX; cfg.experts];
    // Mỗi token: (chỉ số trong `unique`, ID theo thứ tự trượt, trọng số theo ID).
    let mut plans: Vec<Option<MissPlan>> = Vec::with_capacity(toks.len());
    for tok in toks {
        let miss: Vec<usize> = (0..8).filter(|&i| tok.rb[16 + i] == 0).collect();
        if miss.is_empty() {
            plans.push(None);
            continue;
        }
        let mut weights = vec![0f32; cfg.experts];
        let mut at = Vec::with_capacity(miss.len());
        let mut ids = Vec::with_capacity(miss.len());
        for &i in &miss {
            let id = tok.rb[i];
            if id as usize >= cfg.experts {
                return Err(ExpError::Layout("moe_route trả ID expert lệch".into()));
            }
            weights[id as usize] = f32::from_bits(tok.rb[8 + i]);
            let k = ExpertKey {
                layer: layer as u32,
                expert: id,
            };
            let index = &mut by_id[id as usize];
            if *index == usize::MAX {
                *index = unique.len();
                unique.push(k);
            }
            let index = *index;
            at.push(index);
            ids.push(id);
        }
        plans.push(Some((at, ids, weights)));
    }
    if llmk_env::PROFILE.on() && !unique.is_empty() {
        // M5: số token dùng mỗi expert trượt của lớp (k=1, 2, 3, 4..8, >8).
        let mut users = vec![0usize; unique.len()];
        for plan in plans.iter().flatten() {
            for &index in &plan.0 {
                users[index] += 1;
            }
        }
        let mut hist = [0usize; 5];
        for &k in &users {
            hist[match k {
                0 | 1 => 0,
                2 => 1,
                3 => 2,
                4..=8 => 3,
                _ => 4,
            }] += 1;
        }
        eprintln!(
            "LLMK_PROFILE moe_hist layer={layer} experts={} k1={} k2={} k3={} k4_8={} gt8={}",
            unique.len(),
            hist[0],
            hist[1],
            hist[2],
            hist[3],
            hist[4]
        );
    }
    if unique.is_empty() {
        moe_tick(3, &mut since);
        moe_tick(4, &mut since);
        return Ok((vec![None; toks.len()], 0));
    }
    let part_lens = w.part_lens.as_slice();
    let types = w.types;
    let budget = insert_budget();
    let gpu_miss = chunk_gpu_on();
    let gbuf = if gpu_miss {
        crate::gpu::dev_alloc(toks.len() * hidden * 4)?
    } else {
        0
    };
    // M6: expert trượt RAM đọc song song trong lúc expert đã có được chép lên card.
    let out = session.with_experts_stream(&unique, |stream| {
        let mut outs = Vec::with_capacity(toks.len());
        let mut computed = 0u64;
        // Đường card cho expert trượt: chép mọi expert của lớp lên card một lần, giữ chúng tới khi
        // mọi token tính xong, rồi tính phần "trượt" của từng token trên card (cùng kernel với
        // expert trúng). Token nào có expert không lên được card thì tính trên CPU như cũ.
        // M2: hàng x của lô xếp theo expert (expert i dùng hàng seg_at[i] .. + users[i].len()),
        // để mỗi expert chạy một lần GEMM nhiều vector ngay khi vừa lên card; CPU chép expert kế
        // trong lúc card tính expert trước.
        let gemm = gpu_miss && chunk_gemm_on();
        let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); unique.len()];
        let mut row_of: Vec<Vec<usize>> = plans
            .iter()
            .map(|plan| plan.as_ref().map_or(Vec::new(), |p| vec![0; p.0.len()]))
            .collect();
        let mut seg_at = vec![0usize; unique.len()];
        let mut xs = Vec::new();
        let mut rows = 0usize;
        if gemm {
            for (t, plan) in plans.iter().enumerate() {
                if let Some((at, _, _)) = plan {
                    for (pos, &index) in at.iter().enumerate() {
                        users[index].push((t, pos));
                    }
                }
            }
            for (index, list) in users.iter().enumerate() {
                seg_at[index] = rows;
                for &(t, pos) in list {
                    xs.extend_from_slice(&toks[t].x);
                    row_of[t][pos] = rows;
                    rows += 1;
                }
            }
        }
        let gbase = if gemm && rows > 0 {
            crate::gpu::multi_begin(&xs, hidden, intermediate)
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?
        } else {
            None
        };
        let mut holds = Vec::new();
        let mut on_card = vec![false; unique.len()];
        let mut gemm_done = vec![false; unique.len()];
        // GEMM xếp trong vòng chỉ đọc expert đang giữ: copy không cần đợi chúng.
        let fenced = gbase.is_some() || (gpu_miss && crate::gpu::dense_stage() >= 7);
        // Lỗi giữa chừng cũng phải trả copy stream về chế độ đợi compute.
        struct CopyGuard(bool);
        impl Drop for CopyGuard {
            fn drop(&mut self) {
                if self.0 {
                    let _ = crate::gpu::copy_fence(false);
                }
            }
        }
        let mut guard = CopyGuard(false);
        if fenced {
            crate::gpu::copy_fence(true)
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            guard.0 = true;
        }
        let pcie_tick = std::time::Instant::now();
        if gpu_miss {
            for &index in stream.order() {
                let k = unique[index];
                let blob = stream.get(index)?;
                let hold = crate::gpu::hold_expert(crate::gpu::ExpertJob {
                    key: k,
                    blob,
                    part_lens,
                    types,
                    hidden,
                    intermediate,
                })
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                if let Some(hold) = hold {
                    holds.push(hold);
                    on_card[index] = true;
                    if let Some(base) = gbase
                        && !users[index].is_empty()
                    {
                        gemm_done[index] = crate::gpu::multi_expert(
                            base,
                            rows,
                            k,
                            seg_at[index],
                            users[index].len(),
                            hidden,
                            intermediate,
                        )
                        .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                    }
                }
            }
        }
        PCIE_US.fetch_add(pcie_tick.elapsed().as_micros() as u64, Ordering::Relaxed);
        let blobs: Vec<&[u8]> = (0..unique.len())
            .map(|i| stream.get(i))
            .collect::<Result<_, _>>()?;
        if fenced {
            crate::gpu::copy_fence(false)
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            guard.0 = false;
        }
        let mut gemm_out: Vec<Option<Vec<f32>>> = vec![None; toks.len()];
        if let Some(base) = gbase {
            let mut ys = vec![0f32; rows * hidden];
            crate::gpu::multi_finish(base, hidden, intermediate, &mut ys)
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            for (t, plan) in plans.iter().enumerate() {
                let Some((at, ids, weights)) = plan else {
                    continue;
                };
                if !at.iter().all(|&index| gemm_done[index]) {
                    continue;
                }
                let mut out = vec![0f32; hidden];
                for (pos, &id) in ids.iter().enumerate() {
                    let w = weights[id as usize];
                    let row = row_of[t][pos];
                    for (o, v) in out.iter_mut().zip(&ys[row * hidden..(row + 1) * hidden]) {
                        *o += w * *v;
                    }
                }
                gemm_out[t] = Some(out);
            }
        }
        drop(xs);
        // Bước B: expert trượt có từ `mma_min()` token trở lên chạy GEMM FP16 Tensor Core
        // trên card (`moe_mma`), cộng thẳng vào `gbuf`; đường từng token chỉ còn expert nguội.
        let xbase = toks.first().map_or(0, |tok| tok.xd);
        let mut hot = vec![false; unique.len()];
        let mut hot_jobs: Vec<(ExpertKey, Vec<u32>, Vec<f32>)> = Vec::new();
        let min = mma_min();
        let contiguous = xbase != 0
            && toks
                .iter()
                .enumerate()
                .all(|(t, tok)| tok.xd == xbase + (t * hidden * 4) as u64);
        if gpu_miss && !gemm && min > 0 && contiguous {
            let mut lists: Vec<(Vec<u32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); unique.len()];
            for (t, plan) in plans.iter().enumerate() {
                if let Some((at, ids, weights)) = plan {
                    for (pos, &index) in at.iter().enumerate() {
                        lists[index].0.push(t as u32);
                        lists[index].1.push(weights[ids[pos] as usize]);
                    }
                }
            }
            for (index, (list, wts)) in lists.into_iter().enumerate() {
                if on_card[index] && list.len() >= min {
                    hot[index] = true;
                    hot_jobs.push((unique[index], list, wts));
                }
            }
            if !hot_jobs.is_empty() {
                crate::gpu::dev_zero(gbuf, toks.len() * hidden * 4)
                    .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            }
        }
        let mut on_dev = vec![false; toks.len()];
        for (t, (tok, plan)) in toks.iter().zip(&plans).enumerate() {
            let Some((at, ids, weights)) = plan else {
                outs.push(None);
                continue;
            };
            if let Some(out) = gemm_out[t].take() {
                outs.push(Some(out));
                continue;
            }
            if gpu_miss && at.iter().all(|&index| on_card[index]) {
                // Bước B: expert nóng đã xếp vào `gbuf` qua `moe_mma`; ở đây chỉ expert nguội.
                let cold: Vec<usize> = (0..at.len()).filter(|&pos| !hot[at[pos]]).collect();
                if cold.is_empty() {
                    on_dev[t] = true;
                    outs.push(Some(Vec::new()));
                    continue;
                }
                let keys: Vec<ExpertKey> = cold.iter().map(|&pos| unique[at[pos]]).collect();
                let scales: Vec<f32> = cold.iter().map(|&pos| weights[ids[pos] as usize]).collect();
                let queued = crate::gpu::moe_routed_begin(
                    &keys,
                    &scales,
                    &tok.x,
                    tok.xd,
                    hidden,
                    intermediate,
                    None,
                )
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                if let Some(ptr) = queued {
                    crate::gpu::dev_copy(gbuf + (t * hidden * 4) as u64, ptr, hidden * 4)
                        .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
                    on_dev[t] = true;
                    outs.push(Some(Vec::new()));
                    continue;
                }
            }
            let mine: Vec<&[u8]> = at.iter().map(|&index| blobs[index]).collect();
            let mut out = vec![0f32; hidden];
            let mut fallback = Vec::new();
            let input = if tok.x.is_empty() && tok.xd != 0 {
                fallback.resize(hidden, 0.);
                crate::gpu::dev_read(tok.xd, &mut fallback)
                    .map_err(|e| SessionError::ExpertLayout(e.to_string()))?;
                &fallback
            } else {
                &tok.x
            };
            routed_batched(
                &mine,
                ids,
                weights,
                part_lens,
                types,
                hidden,
                intermediate,
                input,
                &mut out,
            )
            .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            computed += ids.len() as u64;
            outs.push(Some(out));
        }
        if !hot_jobs.is_empty() {
            let ran = crate::gpu::moe_mma(&hot_jobs, xbase, gbuf, hidden, intermediate)
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            if !ran {
                return Err(SessionError::ExpertLayout(
                    "moe_mma: expert rời card giữa lô".into(),
                ));
            }
        }
        // Bước A (`dev_out`): đầu ra trượt ở lại `gbuf` trên card cho combine theo lô, không đọc
        // về rồi chép lên lại. Caller đợi card (trong `combine_batch`) trước khi lớp kế chép
        // expert mới, nên thả `holds` ở đây vẫn an toàn.
        if !dev_out && on_dev.iter().any(|&d| d) {
            let mut all = vec![0f32; toks.len() * hidden];
            crate::gpu::moe_routed_finish(gbuf, &mut all)
                .map_err(|err| SessionError::ExpertLayout(err.to_string()))?;
            for (t, out) in outs.iter_mut().enumerate() {
                if on_dev[t] {
                    *out = Some(all[t * hidden..(t + 1) * hidden].to_vec());
                }
            }
        }
        drop(holds);
        if layer_stats() {
            let hits: usize = toks
                .iter()
                .map(|tok| (0..8).filter(|&i| tok.rb[16 + i] != 0).count())
                .sum();
            layer_add(layer, 0, hits as u64);
            layer_add(layer, 1, computed);
            layer_add(layer, 3, since.elapsed().as_micros() as u64);
        }
        moe_tick(3, &mut since);
        MOE_N[0].fetch_add(computed, std::sync::atomic::Ordering::Relaxed);
        if gpu_miss {
            moe_tick(4, &mut since);
            return Ok(outs);
        }
        let window = admit_window();
        let mut held = vec![false; unique.len()];
        let mut total = 0u64;
        for (t, plan) in plans.iter().enumerate() {
            let Some(plan) = plan else {
                continue;
            };
            let mut inserted = 0usize;
            for &index in &plan.0 {
                if held[index] {
                    continue;
                }
                let k = unique[index];
                if let Some(policy) = cache.as_deref_mut() {
                    // D5: lượt kiểm giữ chính sách G1 của decode từng token.
                    if !policy.miss_ahead(layer, k.expert, t, inserted < budget) {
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
                held[index] = true;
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
            total += inserted as u64;
        }
        MOE_N[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
        if layer_stats() {
            layer_add(layer, 2, total);
            layer_add(layer, 4, since.elapsed().as_micros() as u64);
        }
        moe_tick(4, &mut since);
        Ok(outs)
    });
    match out {
        Ok(outs) if dev_out && gbuf != 0 => Ok((outs, gbuf)),
        out => {
            if gbuf != 0 {
                crate::gpu::dev_free(gbuf);
            }
            Ok((out?, 0))
        }
    }
}

/// Bước A: `LLMK_GPU_MOE_COMB_BATCH` (mặc định bật): combine MoE vào residual của cả lô prefill
/// trong một launch, đầu ra expert trượt dùng thẳng trên card. `0` về combine từng token.
pub(crate) fn comb_batch_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_MOE_COMB_BATCH.on())
}

/// `LLMK_PREFILL_GEMM=1` (mặc định tắt): expert trượt của lô chạy GEMM nhiều vector theo expert.
/// Đo trên RTX 4060 (PCIe x8): chậm hơn 2-5% so với đường từng token vì thời gian prefill nằm ở
/// việc chép expert lên card, không ở phép nhân; giữ làm tuỳ chọn.
fn chunk_gemm_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PREFILL_GEMM.on())
}

/// Bước B: `LLMK_GPU_MOE_MMA` (mặc định bật; `0` về đường từng token của Bước A2) và
/// `LLMK_GPU_MOE_MMA_MIN` (mặc định 16, đo trên RTX 4060): expert trượt có từ ngần ấy token của lô chạy GEMM FP16
/// Tensor Core trên card. 0 là tắt.
fn mma_min() -> usize {
    use std::sync::OnceLock;
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        if !llmk_env::GPU_MOE_MMA.on() {
            return 0;
        }
        llmk_env::GPU_MOE_MMA_MIN.parse().unwrap_or(16)
    })
}

/// `LLMK_PREFILL_GPU` (mặc định bật): prefill theo lô tính expert trượt trên card.
fn chunk_gpu_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    !MISS_ON_CPU.get() && *ON.get_or_init(|| llmk_env::PREFILL_GPU.on())
}

thread_local! {
    static MISS_ON_CPU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// D5: trong phạm vi này lô tính expert trượt trên CPU như decode từng token, thay vì chép
/// mọi expert trượt lên card như prefill. Lượt kiểm chỉ có vài token nên chép không kịp hoàn vốn.
pub(crate) struct MissOnCpu(bool);

impl MissOnCpu {
    pub(crate) fn scope() -> Self {
        Self(MISS_ON_CPU.replace(true))
    }

    pub(crate) fn active() -> bool {
        MISS_ON_CPU.get()
    }
}

impl Drop for MissOnCpu {
    fn drop(&mut self) {
        MISS_ON_CPU.set(self.0);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step_dev(
    session: &mut Session,
    cfg: &ExpConfig,
    layer: usize,
    layers: &[super::weights::LayerWeights],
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

fn gate_dot(gate_vec: &[f32], x: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    for (w, v) in gate_vec.iter().zip(x) {
        dot += w * v;
    }
    sigmoid(dot)
}

#[allow(clippy::too_many_arguments)]
fn gpu_routed(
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

/// Số expert miss mỗi lớp được chép lên card: `LLMK_GPU_INSERT`, mặc định 2.
/// Đo 512 token trên RTX 4060: 1 → 14,5, 2 → 20,3, 4 → 17,9 token/s.
fn insert_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| llmk_env::GPU_INSERT.parse().unwrap_or(2))
}

/// Một ma trận trong một pha: `rows` hàng nhân `input`, ghi vào `out[out_at..out_at + rows]`.
struct Mat<'a> {
    ty: GemvDType,
    w: &'a [u8],
    rows: usize,
    cols: usize,
    input: &'a [f32],
    out_at: usize,
}

/// Byte trọng số mỗi task. Đủ lớn để chi phí lượng tử hoá activation mỗi task không đáng kể.
const TASK_BYTES: usize = 96 * 1024;

pub(crate) struct OutPtr(pub(crate) *mut f32);

// SAFETY: mỗi task ghi một đoạn hàng riêng, `run_mats` join trước khi trả.
unsafe impl Sync for OutPtr {}

impl OutPtr {
    pub(crate) fn get(&self) -> *mut f32 {
        self.0
    }
}

/// Chạy mọi ma trận của một pha trong một lần chia pool, theo khúc hàng.
/// Mỗi hàng tính đúng như `gemv` trên cả ma trận.
fn run_mats(mats: &[Mat<'_>], out: &mut [f32]) -> Result<(), GemvError> {
    let mut tasks = Vec::new();
    for (m, mat) in mats.iter().enumerate() {
        if mat.rows == 0
            || !mat.w.len().is_multiple_of(mat.rows)
            || mat.out_at + mat.rows > out.len()
        {
            return Err(GemvError::Shape);
        }
        let row_bytes = (mat.w.len() / mat.rows).max(1);
        let step = TASK_BYTES.div_ceil(row_bytes).clamp(1, mat.rows);
        let mut start = 0;
        while start < mat.rows {
            let end = (start + step).min(mat.rows);
            tasks.push((m, start, end));
            start = end;
        }
    }
    let ptr = OutPtr(out.as_mut_ptr());
    let failed = AtomicBool::new(false);
    let run = |i: usize| {
        let (m, start, end) = tasks[i];
        let mat = &mats[m];
        let row_bytes = mat.w.len() / mat.rows;
        // SAFETY: `out_at + rows <= out.len()` đã kiểm; các task không chồng hàng.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(ptr.get().add(mat.out_at + start), end - start)
        };
        let w = &mat.w[start * row_bytes..end * row_bytes];
        if gemv(mat.ty, w, end - start, mat.cols, mat.input, dst).is_err() {
            failed.store(true, Ordering::Relaxed);
        }
    };
    WorkerPool::with_current(|pool| match pool {
        Some(pool) => pool.join_n(tasks.len(), &run),
        None => (0..tasks.len()).for_each(run),
    });
    if failed.load(Ordering::Relaxed) {
        return Err(GemvError::Shape);
    }
    Ok(())
}

/// Top-k expert trên CPU: pha gate+up cho mọi expert, SwiGLU, rồi pha down.
/// Cộng theo thứ tự `picked` như `add_routed`.
#[allow(clippy::too_many_arguments)]
fn routed_batched(
    blobs: &[&[u8]],
    picked: &[u32],
    scales: &[f32],
    part_lens: &[usize],
    types: [GemvDType; 3],
    hidden: usize,
    inter: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), GemvError> {
    let k = blobs.len();
    if k != picked.len() {
        return Err(GemvError::Shape);
    }
    let ews = blobs
        .iter()
        .map(|blob| expert_weights_from_packed(blob, part_lens, hidden, inter))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| GemvError::Shape)?;
    let [gate_ty, up_ty, down_ty] = types;
    let mut gu = vec![0f32; 2 * k * inter];
    let mats: Vec<Mat<'_>> = ews
        .iter()
        .enumerate()
        .flat_map(|(e, ew)| {
            [
                Mat {
                    ty: gate_ty,
                    w: ew.gate,
                    rows: inter,
                    cols: hidden,
                    input: x,
                    out_at: 2 * e * inter,
                },
                Mat {
                    ty: up_ty,
                    w: ew.up,
                    rows: inter,
                    cols: hidden,
                    input: x,
                    out_at: (2 * e + 1) * inter,
                },
            ]
        })
        .collect();
    run_mats(&mats, &mut gu)?;
    let mut act = vec![0f32; k * inter];
    for (e, a) in act.chunks_exact_mut(inter).enumerate() {
        let gate = &gu[2 * e * inter..(2 * e + 1) * inter];
        let up = &gu[(2 * e + 1) * inter..(2 * e + 2) * inter];
        a.copy_from_slice(gate);
        llmk_cpu::silu_inplace(a);
        for (a, u) in a.iter_mut().zip(up) {
            *a *= u;
        }
    }
    let mut down = vec![0f32; k * hidden];
    let mats: Vec<Mat<'_>> = ews
        .iter()
        .enumerate()
        .map(|(e, ew)| Mat {
            ty: down_ty,
            w: ew.down,
            rows: hidden,
            cols: inter,
            input: &act[e * inter..(e + 1) * inter],
            out_at: e * hidden,
        })
        .collect();
    run_mats(&mats, &mut down)?;
    for (i, &eid) in picked.iter().enumerate() {
        let scale = scales[eid as usize];
        for (slot, value) in out.iter_mut().zip(&down[i * hidden..(i + 1) * hidden]) {
            *slot += scale * value;
        }
    }
    Ok(())
}

fn softmax(logits: &mut [f32]) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in logits.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in logits.iter_mut() {
            *v /= sum;
        }
    }
}
