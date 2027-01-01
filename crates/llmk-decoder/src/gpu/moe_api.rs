//! Lối vào MoE của GPU: shared expert, chọn expert, nhiều expert, expert lạnh, nhóm theo lô.

use super::*;

pub(crate) fn lookup_shared(
    gate: &[u8],
    up: &[u8],
    down: &[u8],
    intermediate: usize,
    hidden: usize,
) -> Option<SharedMats> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::lookup_shared(gate, up, down, intermediate, hidden)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (gate, up, down, intermediate, hidden);
        None
    }
}

/// Số slot expert tối đa trên card (0 khi card tắt).
pub(crate) fn expert_slots() -> usize {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::expert_slots()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

/// So bảng expert trên card với bảng host. `Ok(số ô có expert)`.
pub(crate) fn etab_check() -> Result<usize, String> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::etab_check()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Err(llmk_env::tr!("card tắt", "card is off").into())
    }
}

/// R8i: runtime GPU đang gắn chưa hỏng. Gọi ở đầu mỗi lượt suy luận của decoder.
pub(crate) fn healthy() -> Result<(), String> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::healthy()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Ok(())
    }
}

/// Đầu decode: chốt sức chứa cache card và chỉ giữ `n` expert cuối của `keep`; trả `n`.
/// `total`: số expert routed của model. Xem `rt::settle_decode`.
pub(crate) fn settle_decode(keep: &[ExpertKey], total: usize) -> Result<usize, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::settle_decode(keep, total)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = total;
        Ok(keep.len())
    }
}

pub(crate) fn expert_cached(key: ExpertKey) -> bool {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::expert_cached(key)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = key;
        false
    }
}

/// PREFILL_1000 mục 2: expert nguội của một token trong lô prefill.
pub(crate) struct ColdTok {
    pub keys: Vec<ExpertKey>,
    pub scales: Vec<f32>,
    /// `mixed` của token trên card (căn 16 byte).
    pub x_dev: u64,
    /// Nơi ghi tổng có trọng số (`hidden` f32 trên card).
    pub dst: u64,
}

/// Expert nguội của nhiều token, xếp một lần. `false`: chưa xếp gì. Xem `rt::moe_cold`.
pub(crate) fn moe_cold(
    toks: &[ColdTok],
    hidden: usize,
    intermediate: usize,
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_cold(toks, hidden, intermediate)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (toks, hidden, intermediate);
        Ok(false)
    }
}

/// Xếp MoE trên card, không đợi; `Some(con trỏ y)` khi đã xếp. Xem `rt::moe_routed_begin`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_routed_begin(
    keys: &[ExpertKey],
    weights: &[f32],
    x: &[f32],
    x_dev: u64,
    hidden: usize,
    intermediate: usize,
    shared: Option<(SharedMats, f32)>,
) -> Result<Option<u64>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_routed_begin(keys, weights, x, x_dev, hidden, intermediate, shared)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (keys, weights, x, x_dev, hidden, intermediate, shared);
        Ok(None)
    }
}

/// L16: MoE chọn expert trên card. Xem `rt::moe_gpu_dev`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gpu_dev(
    router: &[u8],
    layer: usize,
    x_dev: u64,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    types: [llmk_cpu::GemvDType; 3],
    inject: &mut [f32],
    mixed: &mut [f32],
) -> Result<Option<(u64, [u32; 25])>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_gpu_dev(
            router, layer, x_dev, hidden, shared, sgate, types, inject, mixed,
        )
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (
            router, layer, x_dev, hidden, shared, sgate, types, inject, mixed,
        );
        Ok(None)
    }
}

/// Bước A2: router + shared expert của cả lô prefill trên card. Xem `rt::moe_route_batch`. `inject`
/// (vùng trên card, đích) là gain HC, đọc về cùng lần với kết quả router.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_route_batch(
    router: &[u8],
    x: u64,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    ys: u64,
    rbs: &mut [[u32; 25]],
    inject: (u64, &mut [f32]),
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_route_batch(router, x, hidden, shared, sgate, ys, rbs, inject)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (router, x, hidden, shared, sgate, ys, rbs, inject);
        Ok(false)
    }
}

/// FFN thường của cả lô trên card. Xem `rt::ffn_lot`.
pub(crate) fn ffn_lot(mats: SharedMats, x: u64, y: u64, n: usize) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::ffn_lot(mats, x, y, n)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (mats, x, y, n);
        Ok(false)
    }
}

/// Router của cả lô trên card, model 128/8 không có shared. Xem `rt::moe_route_plain`.
pub(crate) fn moe_route_plain(
    router: &[u8],
    x: u64,
    hidden: usize,
    ys: u64,
    rbs: &mut [[u32; 25]],
    inject: (u64, &mut [f32]),
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_route_plain(router, x, hidden, ys, rbs, inject)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (router, x, hidden, ys, rbs, inject);
        Ok(false)
    }
}

/// L16: cập nhật LRU cho expert trúng do card chọn.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_gpu_many(
    router: &[u8],
    layer: usize,
    hidden: usize,
    shared: SharedMats,
    sgate: &[f32],
    types: [GemvDType; 3],
    bufs: (u64, u64, u64),
    n: usize,
    inj: (u64, usize),
    early: &mut [f32],
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_gpu_many(
            router, layer, hidden, shared, sgate, types, bufs, n, inj, early,
        )
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (
            router, layer, hidden, shared, sgate, types, bufs, n, inj, early,
        );
        Ok(false)
    }
}

pub(crate) fn touch_experts(keys: &[ExpertKey]) {
    #[cfg(any(windows, target_os = "linux"))]
    rt::touch_experts(keys);
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = keys;
}

pub(crate) fn expert_room(count: usize, bytes: usize) -> bool {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::expert_room(count, bytes)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (count, bytes);
        false
    }
}

/// PF48: chép trước các expert `srcs` vào vùng VRAM riêng. Trả số expert đã giao.
pub(crate) fn prefetch_kick(srcs: &[(ExpertKey, &[u8])]) -> Result<usize, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::prefetch_kick(srcs).map_err(|err| GemvError::Device(err.msg))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = srcs;
        Ok(0)
    }
}

/// PF48: đợi luồng chép trước xếp xong; lệnh chép expert xếp sau đợi DMA của nó.
pub(crate) fn prefetch_join() -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::prefetch_join().map_err(|err| GemvError::Device(err.msg))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Ok(())
    }
}

/// PF48: trả vùng chép trước khi hết lô prefill.
pub(crate) fn prefetch_release() -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::prefetch_release().map_err(|err| GemvError::Device(err.msg))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Ok(())
    }
}

/// Số expert cỡ `bytes` cache card còn nhận mà không đẩy expert nào.
pub(crate) fn expert_free_slots(bytes: usize) -> usize {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::expert_free_slots(bytes)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = bytes;
        0
    }
}

/// Nạp sẵn một expert vào ô trống; byte đi qua `direct` nếu chưa nằm trong vùng chép trước.
pub(crate) fn prewarm_expert<'a>(
    job: &ExpertJob<'a>,
    direct: &mut Vec<(u64, &'a [u8])>,
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::prewarm_expert(job, direct).map_err(|err| GemvError::Device(err.msg))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (job, direct);
        Ok(false)
    }
}

/// Giao expert nạp thẳng của `layer` cho luồng chép phụ.
pub(crate) fn prewarm_kick(layer: usize, direct: &[(u64, &[u8])]) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::prewarm_kick(layer, direct).map_err(|err| GemvError::Device(err.msg))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (layer, direct);
        Ok(())
    }
}

/// Cache card đã giữ `least` expert thì thôi lớn thêm: phần VRAM trống là của vùng tạm sắp cấp cho lô.
pub(crate) fn cap_experts(least: usize) {
    #[cfg(any(windows, target_os = "linux"))]
    rt::cap_experts(least);
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = least;
}

/// Số expert đang nằm trong cache card.
pub(crate) fn experts_held() -> usize {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::experts_held()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

/// Kernel xếp sau đợi DMA của các expert nạp thẳng cho `layer`.
pub(crate) fn prewarm_layer(layer: usize) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::prewarm_layer(layer).map_err(|err| GemvError::Device(err.msg))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = layer;
        Ok(())
    }
}

/// Đợi mọi lệnh chép expert đã xếp xong.
pub(crate) fn copy_wait() -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::copy_wait().map_err(|err| GemvError::Device(err.msg))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Ok(())
    }
}

pub(crate) fn restamp_experts(keys: &[ExpertKey]) {
    #[cfg(any(windows, target_os = "linux"))]
    rt::restamp_experts(keys);
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = keys;
}

pub(crate) fn moe_routed_finish(src: u64, y: &mut [f32]) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_routed_finish(src, y)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (src, y);
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

/// M3: kết quả router hoãn cho prefill theo lô (`rt::route_slots_read`).
pub(crate) fn route_slot_bytes() -> usize {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::route_slot_bytes()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    0
}

pub(crate) fn set_route_defer(ptr: u64) {
    #[cfg(any(windows, target_os = "linux"))]
    rt::set_route_defer(ptr);
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = ptr;
}

pub(crate) fn route_slots_read(
    base: u64,
    rbs: &mut [[u32; 25]],
    inject: &mut [f32],
    mixed: &mut [f32],
) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::route_slots_read(base, rbs, inject, mixed)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (base, rbs, inject, mixed);
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

/// M3: copy expert chỉ đợi kernel đã xếp tới lúc gọi (`rt::copy_fence`).
pub(crate) fn copy_fence(freeze: bool) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::copy_fence(freeze)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = freeze;
        Ok(())
    }
}

/// R11: chỗ metadata nhóm expert nóng của một lớp (đầu `batch_tmp`). Xem `rt::moe_group_begin`.
/// `entries` cặp (token, trọng số) đã chép; lúc chép đã kiểm mọi token nằm trong lô.
#[derive(Clone, Copy)]
pub(crate) struct MoeGroup {
    pub base: u64,
    pub off_wts: usize,
    pub entries: usize,
}

/// R11: xem `rt::moe_group_begin`.
pub(crate) fn moe_group_begin(
    ids: &[u32],
    wts: &[f32],
    tokens: usize,
    hidden: usize,
    inter: usize,
) -> Result<Option<MoeGroup>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_group_begin(ids, wts, tokens, hidden, inter)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (ids, wts, tokens, hidden, inter);
        Ok(None)
    }
}

/// R11: xem `rt::moe_group_run`.
pub(crate) fn moe_group_run(
    space: MoeGroup,
    jobs: &[(ExpertKey, usize, usize)],
    x: u64,
    out: u64,
    hidden: usize,
    inter: usize,
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_group_run(space, jobs, x, out, hidden, inter)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (space, jobs, x, out, hidden, inter);
        Ok(false)
    }
}

/// R11: xem `rt::mma_reserve`.
pub(crate) fn mma_reserve(m: usize, hidden: usize, inter: usize) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::mma_reserve(m, hidden, inter)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (m, hidden, inter);
        Ok(())
    }
}

/// Bước B: xem `rt::moe_mma`.
pub(crate) fn moe_mma(
    jobs: &[(ExpertKey, Vec<u32>, Vec<f32>)],
    x: u64,
    out: u64,
    hidden: usize,
    inter: usize,
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::moe_mma(jobs, x, out, hidden, inter)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (jobs, x, out, hidden, inter);
        Ok(false)
    }
}

pub(super) fn release_expert(key: ExpertKey) {
    #[cfg(any(windows, target_os = "linux"))]
    rt::release_expert(key);
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = key;
}
