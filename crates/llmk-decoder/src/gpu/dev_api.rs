//! Lối vào bộ nhớ device, HC, GEMV và DeltaNet decode của GPU.

use super::*;

pub(crate) fn try_delta(job: &mut DeltaJob<'_>) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_delta(job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = job;
        Ok(false)
    }
}

pub(crate) fn try_gdn(job: &mut GdnJob<'_>) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_gdn(job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = job;
        Ok(false)
    }
}

/// Nhiều GEMV resident cùng một `x` trong một lần đợi card. `false` khi có ma trận không
/// nằm trên card; khi đó caller tự tính từng ma trận.
pub(crate) fn try_gemv_many(
    weights: &[(&[u8], usize)],
    x: &[f32],
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_gemv_many(weights, x, ys)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (weights, x, ys);
        Ok(false)
    }
}

pub(crate) fn res_write(data: &[f32]) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::res_write(data)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = data;
        Ok(false)
    }
}

/// Prefill theo lô: buffer device, đổi residual đang dùng, chép device → device.
pub(crate) fn dev_alloc(bytes: usize) -> Result<u64, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::dev_alloc(bytes)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = bytes;
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

/// Bước B: xem `rt::dev_zero`.
pub(crate) fn dev_zero(ptr: u64, bytes: usize) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::dev_zero(ptr, bytes)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (ptr, bytes);
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

/// Xem `rt::prefill_reserve`.
pub(crate) fn prefill_reserve(bytes: u64, positions: usize, batch: usize) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::prefill_reserve(bytes, positions, batch)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (bytes, positions, batch);
        Ok(())
    }
}

pub(crate) fn dev_free(ptr: u64) {
    #[cfg(any(windows, target_os = "linux"))]
    rt::dev_free(ptr);
    #[cfg(not(any(windows, target_os = "linux")))]
    let _ = ptr;
}

/// Tên card của runtime đang gắn, `None` khi chạy CPU.
pub(crate) fn card_name() -> Option<String> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::card_name()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    None
}

/// Mã card theo Windows và tổng VRAM, `None` khi chạy CPU hoặc không phải Windows.
pub(crate) fn card_id() -> Option<([u8; 8], u64)> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::card_id()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    None
}

/// Byte llmk đang giữ trên card.
pub(crate) fn held_vram() -> u64 {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::held_vram()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    0
}

/// Xem `rt::give_vram`: (byte đã nhường, các expert bị gỡ).
pub(crate) fn give_vram(bytes: u64) -> Result<(u64, Vec<ExpertKey>), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::give_vram(bytes)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = bytes;
        Ok((0, Vec::new()))
    }
}

/// Xem `rt::regain_vram`: `true` khi đã lấy lại đủ.
pub(crate) fn regain_vram(bytes: u64) -> bool {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::regain_vram(bytes)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = bytes;
        true
    }
}

/// D5: xem `rt::seq_save`.
pub(crate) fn seq_save(rows: usize, kv: &mut Vec<usize>) -> Result<Option<bool>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::seq_save(rows, kv)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    Ok(None)
}

pub(crate) fn seq_slot(t: usize, layer: usize, slots: usize) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::seq_slot(t, layer, slots)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (t, layer, slots);
        Ok(())
    }
}

/// Nơi trạng thái cộng dồn của chuỗi đang ở lúc lưu mốc.
#[derive(Clone)]
pub(crate) enum TurnHome {
    /// Trên card, kèm bản chép về RAM.
    Card(std::sync::Arc<Vec<Vec<u8>>>),
    Host,
}

/// Xem `rt::turn_save`.
pub(crate) fn turn_save(kv: &mut Vec<usize>) -> Result<(TurnHome, bool), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::turn_save(kv)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = kv;
        Ok((TurnHome::Host, false))
    }
}

/// Xem `rt::turn_restore`.
pub(crate) fn turn_restore(
    home: &TurnHome,
    kv: &[usize],
    gdn_cpu: bool,
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::turn_restore(home, kv, gdn_cpu)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (kv, gdn_cpu);
        Ok(matches!(home, TurnHome::Host))
    }
}

/// Xem `rt::turn_free`.
pub(crate) fn turn_free(home: TurnHome) {
    #[cfg(any(windows, target_os = "linux"))]
    rt::turn_free(home);
    #[cfg(not(any(windows, target_os = "linux")))]
    drop(home);
}

/// Chuỗi trong decoder vừa bị thay: K/V trên card không còn là của nó, lần dùng kế chép lại từ RAM.
pub(crate) fn forget_kv() {
    #[cfg(any(windows, target_os = "linux"))]
    rt::forget_kv();
}

/// D5: xem `rt::seq_restore`.
pub(crate) fn seq_restore(row: usize, kv: &[usize]) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::seq_restore(row, kv)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (row, kv);
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

/// R8: xem `rt::batch_tmp_release`.
pub(crate) fn batch_tmp_release() -> Result<(), String> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::batch_tmp_release()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Ok(())
    }
}

/// D3: xem `rt::dev_settle`.
pub(crate) fn dev_settle() {
    #[cfg(any(windows, target_os = "linux"))]
    rt::dev_settle();
}

/// D3: bộ nhớ GPU do llmk giữ, tính bằng byte. `live` là tổng đang cấp, `peak` là đỉnh từ lần
/// đọc trước. `other` gồm vùng tạm của prefill; ngoài prefill nó phải bằng 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemory {
    pub free: u64,
    pub total: u64,
    pub live: u64,
    pub peak: u64,
    pub allocs: u64,
    pub frees: u64,
    pub weights: u64,
    pub experts: u64,
    pub sequence: u64,
    pub scratch: u64,
    pub other: u64,
    pub pinned_host: u64,
    pub slots: usize,
    pub cap: usize,
    pub graphs: usize,
    /// R8: số lần cấp VRAM đang giữ cho cache expert (khối arena và slot cấp riêng).
    pub expert_allocs: u64,
    /// R8: số slot vật lý của cache expert, kể cả ô arena chưa gắn expert.
    pub expert_capacity: usize,
    /// R8: byte của ô arena chưa gắn expert; đã nằm trong `experts`.
    pub expert_unused: u64,
    /// Số vị trí K/V đang cấp trên card, lấy lớp lớn nhất.
    pub kv_cap: usize,
    /// Byte K/V trên card của một vị trí, cộng mọi lớp đã cấp.
    pub kv_row: u64,
}

pub(crate) fn mem_stats() -> Option<GpuMemory> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::mem_stats()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    None
}

pub(super) fn mem_report_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| llmk_env::GPU_MEM.on())
}

/// D3: `LLMK_GPU_MEM=1` in một dòng `LLMK_GPU_MEM` ở mỗi mốc pha. Đọc xong thì `peak` tính lại
/// từ mức đang giữ, nên mỗi dòng báo đỉnh của riêng pha vừa qua.
pub(crate) fn mem_report(phase: &str) {
    if !mem_report_on() {
        return;
    }
    let Some(m) = mem_stats() else {
        return;
    };
    let mib = |v: u64| v as f64 / (1u64 << 20) as f64;
    let host = llmk_core::memory_status().ok();
    eprintln!(
        "LLMK_GPU_MEM phase={phase} vram_free={:.0} live={:.1} peak={:.1} weights={:.1} experts={:.1} seq={:.1} scratch={:.1} other={:.1} pinned_host={:.1} slots={}/{} expert_cap={} expert_allocs={} expert_unused={:.1} allocs={} frees={} graphs={} rss={:.0} ram_avail={:.0} kv_cap={} kv_row={}",
        mib(m.free),
        mib(m.live),
        mib(m.peak),
        mib(m.weights),
        mib(m.experts),
        mib(m.sequence),
        mib(m.scratch),
        mib(m.other),
        mib(m.pinned_host),
        m.slots,
        m.cap,
        m.expert_capacity,
        m.expert_allocs,
        mib(m.expert_unused),
        m.allocs,
        m.frees,
        m.graphs,
        host.map_or(0., |h| mib(h.rss_bytes)),
        host.map_or(0., |h| mib(h.available_bytes)),
        m.kv_cap,
        m.kv_row,
    );
}

pub(crate) fn res_swap(ptr: u64, cap: usize) -> Result<(u64, usize), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::res_swap(ptr, cap)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (ptr, cap);
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

pub(crate) fn hc_inject_ptr() -> u64 {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::hc_inject_ptr()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

pub(crate) fn dev_read(src: u64, out: &mut [f32]) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::dev_read(src, out)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (src, out);
        Err(GemvError::Device(
            llmk_env::tr!("không có GPU", "no GPU").into(),
        ))
    }
}

/// Ghi `data` vào vùng device `dst` rồi đợi xong (vùng lớn đi qua buffer ghim).
pub(crate) fn dev_write(dst: u64, data: &[f32]) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::dev_write(dst, data)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (dst, data);
        Err(GemvError::Device(
            llmk_env::tr!("không có GPU", "no GPU").into(),
        ))
    }
}

pub(crate) fn dev_copy(dst: u64, src: u64, bytes: usize) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::dev_copy(dst, src, bytes)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (dst, src, bytes);
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

pub(crate) fn res_read(out: &mut [f32]) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::res_read(out)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = out;
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

pub(crate) fn hc_res(job: &HcResJob<'_>) -> Result<Option<u64>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::hc_res(job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = job;
        Ok(None)
    }
}

/// Bước 8: `HC_MIX` theo lô: residual token `t` ở `res[t]`; `out = (x, x_stride, inj,
/// inj_stride)` (con trỏ device, bước theo f32). `mma`: HC up và `rank` hàng đầu của
/// HC down chạy FP16 MMA hi+lo thay cho FP32. `false` khi không chạy được trên card.
pub(crate) fn hc_batch(
    job: &HcResJob<'_>,
    res: &[u64],
    out: (u64, usize, u64, usize),
    mma: bool,
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::hc_batch(job, res, out, mma)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (job, res, out, mma);
        Ok(false)
    }
}

/// Bước 9: GEMV resident cho `m` vector đã ở card (`x = (base, stride, m)`, bước theo f32),
/// `ys[i]` là `[m, rows_i]`; một lần đợi card. `false` khi ma trận không ở card.
pub(crate) fn try_gemv_rows_dev(
    weights: &[(&[u8], usize)],
    cols: usize,
    x: (u64, usize, usize),
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_gemv_rows_dev(weights, cols, x, ys)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (weights, cols, x, ys);
        Ok(false)
    }
}

pub(crate) fn mix_read(inject: &mut [f32], mixed: Option<&mut [f32]>) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::mix_read(inject, mixed)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (inject, mixed);
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

pub(crate) fn combine(
    src: u64,
    host: Option<&[f32]>,
    extra: Option<&[f32]>,
    gains: &[f32],
    hidden: usize,
) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::combine(src, host, extra, gains, hidden)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (src, host, extra, gains, hidden);
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

/// Bước A: combine của cả lô prefill (xem `rt::combine_batch`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn combine_batch(
    res: &[u64],
    src: u64,
    extra: u64,
    flags: &[u32],
    host: &[(usize, &[f32])],
    gains: &[f32],
    hidden: usize,
) -> Result<(), GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::combine_batch(res, src, extra, flags, host, gains, hidden)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (res, src, extra, flags, host, gains, hidden);
        Err(GemvError::Device(
            llmk_env::tr!("GPU cần Windows", "GPU needs Windows").into(),
        ))
    }
}

pub(crate) fn try_gemv_many_dev(
    weights: &[(&[u8], usize)],
    x_dev: u64,
    cols: usize,
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_gemv_many_dev(weights, x_dev, cols, ys)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (weights, x_dev, cols, ys);
        Ok(false)
    }
}

pub(crate) fn try_gemm_host(
    weights: &[(&[u8], usize)],
    cols: usize,
    xs: &[f32],
    ys: &mut [&mut [f32]],
) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_gemm_host(weights, cols, xs, ys)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (weights, cols, xs, ys);
        Ok(false)
    }
}

pub(crate) fn gemv_enqueue(
    weight: &[u8],
    rows: usize,
    x: &[f32],
) -> Result<Option<u64>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::gemv_enqueue(weight, rows, x)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = (weight, rows, x);
        Ok(None)
    }
}

pub(crate) fn try_attn_dev(job: AttnJob<'_>) -> Result<Option<u64>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_attn_dev(job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = job;
        Ok(None)
    }
}

pub(crate) fn try_delta_dev(job: &mut DeltaJob<'_>) -> Result<Option<u64>, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_delta_dev(job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = job;
        Ok(None)
    }
}

pub(crate) fn try_hc(job: &mut HcJob<'_>) -> Result<bool, GemvError> {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::try_hc(job)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = job;
        Ok(false)
    }
}

pub(crate) fn profile_note() -> String {
    #[cfg(any(windows, target_os = "linux"))]
    {
        rt::profile_note()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    String::new()
}

#[cfg(all(test, any(windows, target_os = "linux")))]
pub(crate) use rt::sequence_bits;
