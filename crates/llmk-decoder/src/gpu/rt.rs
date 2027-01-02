//! Cache VRAM: resident ghim một lần, expert theo khóa, một buffer cho gate/up/down.

use std::collections::HashMap;
use std::io::Write;

use llmk_core::{ExpertKey, Session};
use llmk_cpu::{GemvDType, GemvError};

use super::drv::ops::*;
use super::drv::{
    CUDA_OOM, ColdPair, DevKind, DevMat, Device, GdnLaunch, GroupJob, HcLaunch, MmaJob, MoeLaunch,
};
use super::pack::pack_f16;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{
    AttnJob, DeltaJob, DevForm, ExpertHold, ExpertJob, GdnJob, GpuError, HcJob, MatSpec, RESERVE,
    SharedMats, layer_part, layer_plan, owner::access, places, resident_mats, vram_layout,
};

mod arena;

use arena::{Arena, Backing};
use llmk_consts::decoder::gpu::rt::{
    DECODE_CAP_STEP, DECODE_WORK, ETAB_EXPERTS, ETAB_LAYERS, PIN_AUTO_SHARE, REGROW_BYTES,
    SSM_BUDGET, VICTIM_QUEUE,
};

mod attn_full;
mod fp4;
mod gemv;
pub(crate) use fp4::*;
mod guest;
pub(crate) use attn_full::attention_full;
pub(crate) use gemv::*;
use guest::LayerRuntime;
pub(crate) use guest::{layer_enter, layer_leave, layers_grow};
mod moe;
pub(crate) use moe::*;
mod moe_batch;
pub(crate) use moe_batch::*;
mod delta;
pub(crate) use delta::*;
mod hc;
pub(crate) use hc::*;
mod mem;
pub(crate) use mem::*;
mod insert;
use insert::*;
mod prefetch;
pub(crate) use prefetch::*;
mod ple;
pub(crate) use ple::*;
mod cache;
use cache::ExpertCache;
mod long;
mod settle;
mod share;
pub(crate) use long::{long_box, long_load, long_ready, scan_part, scan_start, scan_wait};
mod sketch;
pub(crate) use share::{card_id, give_vram, held_vram, regain_vram};
mod sole;
use sketch::SketchRuntime;
pub(crate) use sketch::{lm_plan, mix_ahead};
pub(crate) use sole::{
    cached_by_heat, forget_sole, hold_cached, keep_sole, loosen_ram, pinned_spans,
};
#[cfg(test)]
mod sketch_tests;
pub(crate) use settle::settle_decode;
mod checkpoint;
mod flow;
mod lot;
mod state;
pub(crate) use checkpoint::*;
pub(crate) use flow::*;
pub(crate) use lot::*;
#[cfg(test)]
mod tests;

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static PACK_US: AtomicU64 = AtomicU64::new(0);
static GEMV_US: AtomicU64 = AtomicU64::new(0);
static GEMV_N: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static EVICT: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);

/// `LLMK_PROFILE`: thời gian (µs) `insert_expert` tìm chỗ trên card (dùng lại slot, cấp phát,
/// đẩy expert) và thời gian gọi `upload_queued`.
static INS_ROOM_US: AtomicU64 = AtomicU64::new(0);
static INS_UP_US: AtomicU64 = AtomicU64::new(0);
static PAD_SKIP_BYTES: AtomicU64 = AtomicU64::new(0);
/// Trong `ins_room_ms`: phần `cuMemGetInfo` và phần `cuMemAlloc`.
static INS_INFO_US: AtomicU64 = AtomicU64::new(0);
static INS_ALLOC_US: AtomicU64 = AtomicU64::new(0);
/// R8i: trong `ins_room_ms`, phần `lru_victim` quét tìm nạn nhân và phần gỡ nạn nhân khỏi sổ
/// (`reuse_slot`). Đo để quyết định R8e.
static INS_SCAN_NS: AtomicU64 = AtomicU64::new(0);
static INS_DETACH_NS: AtomicU64 = AtomicU64::new(0);
/// Tổng thời gian chọn nạn nhân trong `reuse_slot`.
static INS_PICK_NS: AtomicU64 = AtomicU64::new(0);
/// R8: khối arena cấp được, lần cấp khối bị OOM, khối trả driver, expert mất theo khối trả,
/// expert không vừa ô arena.
static ARENA_ALLOC_N: AtomicU64 = AtomicU64::new(0);
static ARENA_OOM_N: AtomicU64 = AtomicU64::new(0);
static ARENA_RECLAIM_N: AtomicU64 = AtomicU64::new(0);
static ARENA_RECLAIM_KEYS: AtomicU64 = AtomicU64::new(0);
static ARENA_BYPASS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn profile_note() -> String {
    let hits = HITS.swap(0, Relaxed);
    let misses = MISSES.swap(0, Relaxed);
    let pack_us = PACK_US.swap(0, Relaxed);
    let gemv_us = GEMV_US.swap(0, Relaxed);
    let gemv_n = GEMV_N.swap(0, Relaxed);
    let fallback = FALLBACK.swap(0, Relaxed);
    let evict = EVICT.swap(0, Relaxed);
    let wait_us = WAIT_US.swap(0, Relaxed);
    // LLMK_GPU_KERNEL_PROFILE=1: thời gian GPU từng kernel của token vừa xong (đợi card).
    let mut slot = access();
    let resident = slot.as_ref().map_or(0, |rt| rt.experts.len());
    let pick = slot.as_ref().map_or(String::new(), |_| {
        format!(
            " ins_pick_ms={:.1}",
            INS_PICK_NS.swap(0, Relaxed) as f64 / 1e6
        )
    });
    let (blocks, slots, free) = slot
        .as_ref()
        .and_then(|rt| rt.arena.as_ref())
        .map_or((0, 0, 0), |a| (a.block_count(), a.capacity(), a.free()));
    let arena = format!(
        " arena_blocks={blocks} arena_slots={slots} arena_free={free} arena_alloc_n={} arena_oom_n={} arena_reclaim_n={} arena_reclaim_keys={} arena_bypass={}",
        ARENA_ALLOC_N.swap(0, Relaxed),
        ARENA_OOM_N.swap(0, Relaxed),
        ARENA_RECLAIM_N.swap(0, Relaxed),
        ARENA_RECLAIM_KEYS.swap(0, Relaxed),
        ARENA_BYPASS.swap(0, Relaxed),
    );
    let (graphs, replays) = slot.as_ref().map_or((0, 0), |rt| rt.dev.tape_stats());
    let kprof = slot
        .as_mut()
        .and_then(|rt| rt.dev.kprof_flush().ok())
        .filter(|s| !s.is_empty())
        .map(|s| format!(" {s}"))
        .unwrap_or_default();
    let copies = slot
        .as_ref()
        .map_or_else(String::new, |rt| rt.dev.copy_wait_note());
    let (sync_n, sync_us) = super::drv::sync_take();
    let [launch, htod, dtod] = super::drv::call_take();
    let (up_mb, up_full, up_ms) = super::drv::upload_take();
    let pin_up = super::drv::pin_take();
    let (hc_mma_n, hc_mma_fb) = super::drv::hc_mma_take();
    let pad_skip_mb = PAD_SKIP_BYTES.swap(0, Relaxed) as f64 / 1e6;
    let tmp_grow = super::drv::batch_tmp_take();
    format!(
        "gpu_hit={hits} gpu_miss={misses} pack_ms={:.1} gemv_n={gemv_n} gemv_ms={:.1} fallback={fallback} evict={evict} wait_ms={:.1} gpu_resident={resident} hc_graphs={graphs} hc_graph_launches={replays} sync_n={sync_n} sync_ms={:.1} launch_n={} launch_ms={:.1} htod_n={} htod_ms={:.1} htod_mb={up_mb:.2} htod_copy_ms={up_ms:.2} htod_full={up_full} pin_up={pin_up} pad_skip_mb={pad_skip_mb:.3} hc_tmp_grow_n={tmp_grow} hc_mma_n={hc_mma_n} hc_mma_fallback_n={hc_mma_fb} ins_room_ms={:.1} ins_info_ms={:.1} ins_alloc_ms={:.1} ins_scan_ms={:.1} ins_detach_ms={:.1} ins_up_ms={:.1} shared_mma_fallback_n={} dtod_n={} dtod_ms={:.1}{pick}{arena}{copies}{kprof}",
        pack_us as f64 / 1000.0,
        gemv_us as f64 / 1000.0,
        wait_us as f64 / 1000.0,
        sync_us as f64 / 1000.0,
        launch.0,
        launch.1,
        htod.0,
        htod.1,
        INS_ROOM_US.swap(0, Relaxed) as f64 / 1000.0,
        INS_INFO_US.swap(0, Relaxed) as f64 / 1000.0,
        INS_ALLOC_US.swap(0, Relaxed) as f64 / 1000.0,
        INS_SCAN_NS.swap(0, Relaxed) as f64 / 1e6,
        INS_DETACH_NS.swap(0, Relaxed) as f64 / 1e6,
        INS_UP_US.swap(0, Relaxed) as f64 / 1000.0,
        super::drv::shared_mma_fallback_take(),
        dtod.0,
        dtod.1,
    )
}

/// `HostKey::default()` (`ptr` và `len` bằng 0) là ô trống.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct HostKey {
    ptr: usize,
    len: usize,
}

impl HostKey {
    fn of(bytes: &[u8]) -> Self {
        Self {
            ptr: bytes.as_ptr() as usize,
            len: bytes.len(),
        }
    }
}

#[derive(Clone, Copy)]
struct Loc {
    key: ExpertKey,
    part: usize,
}

struct Mat {
    ptr: u64,
    rows: usize,
    cols: usize,
    kind: DevKind,
}

#[derive(Clone, Copy)]
struct Part {
    offset: usize,
    rows: usize,
    cols: usize,
    kind: u32,
}

struct Slot {
    ptr: u64,
    /// Byte đã cấp cho `ptr`; slot bị đẩy ra được dùng lại khi đủ chỗ.
    bytes: usize,
    host: [HostKey; 3],
    parts: [Part; 3],
    last: u64,
    users: u32,
    /// R8: cấp riêng hay ô trong khối arena. Quyết định cách trả bộ nhớ, không đổi LRU.
    backing: Backing,
    /// RAM không còn bản nào (`rt/sole.rs`).
    sole: bool,
}

pub(crate) struct Runtime {
    dev: Device,
    name: String,
    resident: HashMap<HostKey, Mat>,
    experts: HashMap<ExpertKey, Slot>,
    by_host: HashMap<HostKey, Loc>,
    cap: usize,
    /// Sức chứa cache card khi decode (`settle_decode`), tính lúc nạp từ VRAM trống.
    decode_cap: usize,
    /// `cap` của prefill khi `settle_decode` đã hạ nó; 0 khi chưa hạ. `reset` trả lại.
    prefill_cap: usize,
    /// VRAM đã hết chỗ một lần: từ đó expert mới luôn dùng lại slot cũ.
    full: bool,
    clock: u64,
    ssm: u64,
    ssm_bytes: usize,
    gdn_cpu: bool,
    conv: u64,
    conv_bytes: usize,
    /// Hàng nạn nhân LRU đã xếp sẵn từ một lần quét (`pick_victim`): (khoá, dấu lúc quét).
    victims: std::collections::VecDeque<(ExpertKey, u64)>,
    /// Vector f32 nhỏ (trọng số RMS của HC) ghim theo con trỏ host, chép lên một lần.
    vecs: HashMap<HostKey, u64>,
    /// L16: bảng expert trên card, `ETAB_LAYERS` × `ETAB_EXPERTS` ô 32 byte (gate, up, down, 0).
    /// 0 khi chưa cấp; cấp và dựng lại toàn bộ ở lần `moe_gpu_dev` đầu.
    etab: u64,
    /// Ô bảng đổi từ lần ghi trước (chỉ số ô, nội dung). Ghi trước `moe_route` kế, sau khi
    /// stream tính đợi copy expert.
    etab_pending: Vec<(usize, [u64; 4])>,
    /// Token tiếp sức: ô của expert vừa chép, ghi từ lớp `PUBLISH_LAYER` của token kế.
    etab_late: Vec<(usize, [u64; 4])>,
    /// Bước 2: `dev_alloc` đã gỡ expert để lấy chỗ cho activation prefill; `dev_free` kế
    /// mở lại sức chứa (`full = false`) để cache card lớn lại khi decode.
    shrunk: bool,
    /// D5: mỗi hàng giữ S và conv của mọi lớp. Đường replay chỉ dùng ô đầu.
    ckpt: Vec<[u64; 2]>,
    /// Vùng RAM của một bản lưu vừa dùng xong, cho `turn_save` kế: cấp mới 66 MB tốn cả chục ms.
    spare: Vec<Vec<u8>>,
    /// R8: khối VRAM chứa expert. `None` khi cỡ catalog khác slot: cấp từng expert như R7.
    arena: Option<Arena>,
    /// R8: chép expert lỗi và đợi card cũng lỗi. Ô đích có thể còn DMA dở nên không cấp lại;
    /// runtime từ chối chèn expert và reset từ đây.
    broken: bool,
    /// R8: slot cấp riêng bị cách ly như trên, trả ở `Drop`.
    lost: Vec<u64>,
    /// Vùng tạm đã xong việc giữa lô prefill, trả ở `prefetch_release` cuối lô.
    later: Vec<u64>,
    /// Bản phác của LM head, `None` khi không dựng.
    sketch: Option<super::drv::Sketch>,
    /// Chỗ của từng lớp khi model FFN thường có thể lớn hơn card.
    layers: guest::Layers,
    ahead: sketch::LmAhead,
    /// Đang nhường VRAM cho ứng dụng khác (`rt/share.rs`).
    lent: Option<share::Lent>,
}

impl Runtime {
    /// Runtime chưa ghim gì, chưa có chỗ cho expert.
    pub(super) fn bare(dev: Device, name: String) -> Self {
        Self {
            dev,
            name,
            resident: HashMap::new(),
            experts: HashMap::new(),
            by_host: HashMap::new(),
            victims: std::collections::VecDeque::new(),
            cap: 0,
            decode_cap: 0,
            prefill_cap: 0,
            full: false,
            clock: 0,
            ssm: 0,
            ssm_bytes: 0,
            gdn_cpu: false,
            conv: 0,
            conv_bytes: 0,
            vecs: HashMap::new(),
            etab: 0,
            etab_pending: Vec::new(),
            etab_late: Vec::new(),
            shrunk: false,
            ckpt: Vec::new(),
            spare: Vec::new(),
            arena: None,
            broken: false,
            lost: Vec::new(),
            later: Vec::new(),
            sketch: None,
            layers: Default::default(),
            ahead: Default::default(),
            lent: None,
        }
    }
}

pub(super) fn open(session: &Session) -> Result<Runtime, GpuError> {
    let layout = vram_layout(session.index()).map_err(GpuError::msg)?;
    let dev = Device::open()?;
    let (free, _) = dev.mem_info()?;
    let budget = free.saturating_sub(RESERVE);
    let split = layer_plan(session.index()).map_err(GpuError::msg)?;
    let whole = layout.pinned <= budget;
    let whole = whole && split.as_ref().is_none_or(|plan| plan.whole(free));
    let home = split.as_ref().map_or([0; 2], |plan| match whole {
        true => [plan.layers.len(); 2],
        false => plan.home(free).unwrap_or([0; 2]),
    });
    if !whole && home == [0; 2] {
        return Err(GpuError::msg(llmk_env::text!(
            "VRAM còn {free} byte, phần resident cần {} cộng {} byte đệm",
            "VRAM has {free} bytes left, the resident part needs {} plus {} buffer bytes",
            layout.pinned,
            RESERVE
        )));
    }
    let name = dev.name()?;
    let mut mats = resident_mats(session.index()).map_err(GpuError::msg)?;
    let mut rt = Runtime::bare(dev, name);
    let mut pinned = layout.pinned;
    if let Some(plan) = &split {
        match guest::Layers::new(session, &mats, plan.layers.len(), home) {
            Ok(layers) => rt.layers = layers,
            // Card chứa cả model thì không chia lớp được cũng không sao.
            Err(_) if whole => {}
            Err(err) => return Err(err),
        }
        if !whole {
            pinned = plan.bytes(home);
            llmk_env::say!(
                "llmk: card giữ attention của {}/{all} lớp và FFN của {}/{all} lớp; phần còn lại tính trên CPU lúc viết, và lần lượt lên card lúc đọc prompt",
                "llmk: the card holds attention for {}/{all} layers and FFN for {}/{all} layers; the rest is computed on the CPU while writing, and goes to the card in turns while reading the prompt",
                home[0],
                home[1],
                all = plan.layers.len()
            );
        }
    }
    mats.retain(|mat| on_card(&mat.name, home, split.is_some()));
    rt.pin(session, &mats)?;
    rt.open_sketch(session, (layout.slot, layout.count))?;
    let (free, _) = rt.dev.mem_info()?;
    rt.cap = usize::try_from(
        free.saturating_sub(RESERVE)
            .saturating_sub(SSM_BUDGET)
            .checked_div(layout.slot)
            .unwrap_or(0),
    )
    .unwrap_or(0);
    // Chỉ giới hạn từ trên. Dùng khi cần lặp A/B với cùng sức chứa cache
    // trên máy có ứng dụng khác cũng đang cấp phát VRAM.
    if let Some(cap) = llmk_env::GPU_EXPERT_CAP.parse::<usize>().filter(|&v| v > 0) {
        rt.cap = rt.cap.min(cap);
    }
    let work = free
        .saturating_sub(RESERVE)
        .saturating_sub(SSM_BUDGET)
        .saturating_sub(DECODE_WORK);
    let slots = usize::try_from(work.checked_div(layout.slot).unwrap_or(0)).unwrap_or(0);
    rt.decode_cap = rt.cap.min(slots / DECODE_CAP_STEP * DECODE_CAP_STEP);
    // R8: ô arena cỡ `layout.slot` làm tròn 256. Catalog (nguồn blob chép lên card) tính cỡ
    // theo cách khác (gồm cả lớp nextn); khác `layout.slot` thì tắt arena, cấp từng expert như R7.
    let catalog = session.catalog().ok().map(|c| c.per_expert_bytes as u64);
    if catalog.is_some_and(|c| c != layout.slot) {
        llmk_env::say!(
            "llmk: tắt arena expert: blob catalog {:?} byte khác slot GPU {} byte",
            "llmk: expert arena off: catalog blob of {:?} bytes differs from the GPU slot of {} bytes",
            catalog,
            layout.slot
        );
    }
    rt.arena = usize::try_from(layout.slot)
        .ok()
        .filter(|&slot| slot > 0)
        .filter(|_| catalog.is_none_or(|c| c == layout.slot))
        .and_then(|slot| slot.checked_next_multiple_of(256))
        .map(Arena::new);
    llmk_env::say!(
        "llmk: GPU {}, ghim {:.2} GiB, {} slot expert (Q4/Q6 giữ byte lượng tử)",
        "llmk: GPU {}, pinned {:.2} GiB, {} expert slots (Q4/Q6 kept as quantized bytes)",
        rt.name,
        pinned as f64 / (1u64 << 30) as f64,
        rt.cap
    );
    if rt.dev.mem.fixed != 0 {
        llmk_env::say!(
            "llmk: LLMK_DETERMINISTIC: ngân sách VRAM {} MiB, {} slot expert khi decode",
            "llmk: LLMK_DETERMINISTIC: VRAM budget {} MiB, {} expert slots during decode",
            rt.dev.mem.limit >> 20,
            rt.decode_cap
        );
    }
    let _ = std::io::stderr().flush();
    // Card đã có mọi ma trận resident: trả RAM của bản host.
    session.release_residents(|name| on_card(name, home, split.is_some()));
    Ok(rt)
}

/// Tensor `name` nằm sẵn trên card khi attention, FFN của `home` lớp đầu ở đó. `split`: model chia lớp được.
fn on_card(name: &str, home: [usize; 2], split: bool) -> bool {
    let here = |layer: u32| (layer as usize) < home[layer_part(name)];
    !split || llmk_core::block_layer(name).is_none_or(here)
}

/// Tên card của runtime đang gắn.
pub(crate) fn card_name() -> Option<String> {
    access().as_ref().map(|rt| rt.name.clone())
}

pub(crate) fn gpu_is_on() -> bool {
    access().as_ref().is_some()
}

fn gpu_on() -> bool {
    gpu_is_on()
}

pub(crate) fn lookup_shared(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    intermediate: usize,
    hidden: usize,
) -> Option<SharedMats> {
    let slot = access();
    let rt = slot.as_ref()?;
    let gate = rt.resident_mat(gate, intermediate, hidden)?;
    let up = rt.resident_mat(up, intermediate, hidden)?;
    let down = rt.resident_mat(down, hidden, intermediate)?;
    Some((gate, up, down))
}

/// Đọc bảng expert trên card và so với bảng `experts` của host.
pub(crate) fn etab_check() -> Result<usize, String> {
    let mut slot = access();
    let rt = slot
        .as_mut()
        .ok_or(llmk_env::tr!("card chưa mở", "card is not open"))?;
    rt.etab_check()
}

/// R8i: `Err` khi runtime đang gắn đã hỏng (xem `Runtime::ensure_healthy`). Không có runtime
/// (đường CPU) thì `Ok`.
pub(crate) fn healthy() -> Result<(), String> {
    access()
        .as_ref()
        .map_or(Ok(()), |rt| rt.ensure_healthy().map_err(|e| e.msg))
}

/// Expert `key` đang nằm trên card.
pub(crate) fn expert_cached(key: ExpertKey) -> bool {
    access()
        .as_ref()
        .is_some_and(|rt| rt.experts.contains_key(&key))
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.dev.drain();
        let ptrs: Vec<u64> = self
            .resident
            .values()
            .map(|mat| mat.ptr)
            .chain(
                self.experts
                    .values()
                    .filter(|slot| slot.backing == Backing::Own)
                    .map(|slot| slot.ptr),
            )
            .chain(self.arena.iter().flat_map(Arena::bases))
            .chain(self.lost.iter().chain(&self.later).copied())
            .chain(self.vecs.values().copied())
            .chain(std::iter::once(self.ssm))
            .chain([self.conv, self.etab])
            .chain(self.ckpt.iter().flatten().copied())
            .collect();
        for ptr in ptrs {
            // Ma trận xếp chung một khối có địa chỉ nằm giữa khối: chỉ địa chỉ gốc mới trả được.
            if self.dev.mem.size_of(ptr) > 0 {
                self.dev.free_ptr(ptr);
            }
        }
    }
}
