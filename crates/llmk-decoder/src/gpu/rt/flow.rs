//! Decode chạy liền qua runtime: chọn chế độ, DeltaNet, MoE và combine không đợi host.

use super::super::AttnRelayJob;
use super::super::FlowMode;
use super::super::drv::{AttnRelay, FlowDelta, FlowOut, RelayPort};
use super::*;

impl Runtime {
    /// Cấp chỗ KV cho vị trí thứ `need` của `slots` lớp attention. Thiếu VRAM thì đẩy expert
    /// ngay ở đây, trước khi chọn chế độ token: đẩy giữa token làm MoE chạy liền trượt expert.
    /// Không còn gì để đẩy thì để attention báo lỗi như thường.
    fn kv_ahead(&mut self, (slots, need, kv_dim): (usize, usize, usize)) -> Result<(), GpuError> {
        let home = self.layers.kv_slots(slots);
        super::attn_full::kv_step_set(self, home, kv_dim);
        let short = |rt: &Self| {
            let home = rt.layers.kv_slots(slots);
            (0..home)
                .any(|slot| rt.dev.attn_kv_full(slot, need))
                .then_some(home)
        };
        // Model FFN thường không có expert để đẩy, và Windows không báo thiếu VRAM: hỏi trước rồi trả bớt trọng số.
        while self.layers.home[0] > 0
            && let Some(home) = short(self)
        {
            let missing = super::super::drv::kv_missing(&self.dev, home, need, kv_dim);
            if self.dev.mem_info()?.0 >= missing + RESERVE || !self.drop_part()? {
                break;
            }
        }
        // Có cache expert: cũng vì Windows không báo thiếu VRAM, đẩy expert trước khi nới, như `prefill_reserve`.
        if !self.experts.is_empty()
            && self.dev.mem.fixed == 0
            && let Some(home) = short(self)
        {
            let missing = super::super::drv::kv_missing(&self.dev, home, need, kv_dim);
            self.make_free(missing.saturating_add(RESERVE))?;
        }
        for slot in 0..self.layers.kv_slots(slots) {
            while self.dev.attn_kv_full(slot, need) {
                match self.dev.attn_kv_reserve(slot, need, kv_dim, true) {
                    Ok(()) => break,
                    Err(err) if err.code == CUDA_OOM => {
                        if !self.evict_vram()? {
                            return Ok(());
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        Ok(())
    }

    /// q, k, v, khoá indexer; đầu ra; query indexer. `None` khi có ma trận không ở card.
    pub(super) fn relay_mats(
        &self,
        job: &AttnRelayJob<'_>,
    ) -> Option<([DevMat; 4], DevMat, Option<DevMat>)> {
        let mut mats = [DevMat {
            ptr: 0,
            rows: 0,
            cols: job.hidden,
            kind: DevKind::F32,
        }; 4];
        for (mat, &(weight, rows)) in mats.iter_mut().zip(&job.proj) {
            if rows > 0 {
                *mat = self.resident_mat(weight, rows, job.hidden)?;
            }
        }
        let out = self.resident_mat(job.out, job.hidden, 4096)?;
        let pick = match job.pick {
            Some(weight) => Some(self.resident_mat(weight, 512, job.hidden)?),
            None => None,
        };
        Some((mats, out, pick))
    }

    /// K/V trên card của slot theo kịp host và còn chỗ cho `n` token mới. `flow_begin` đã chừa chỗ;
    /// chỉ còn cấp ở đây khi K/V trên card chưa có gì.
    pub(super) fn relay_kv(&mut self, job: &AttnRelayJob<'_>, n: usize) -> Result<(), GpuError> {
        let need = job.k_cache.len() / 512 + n;
        while let Err(err) = self.dev.attn_kv_reserve(job.slot, need, 512, true) {
            if err.code != CUDA_OOM || !self.evict_vram()? {
                return Err(err);
            }
        }
        self.dev
            .attn_kv_sync(job.slot, job.k_cache, job.v_cache, 512)
    }

    fn attn_relay(&mut self, job: &AttnRelayJob<'_>) -> Result<Option<u64>, GpuError> {
        let Some((mats, out, pick)) = self.relay_mats(job) else {
            return Ok(None);
        };
        let q_norm = self.pinned_vec(job.q_norm)?;
        let k_norm = self.pinned_vec(job.k_norm)?;
        match job.put {
            Some(put) => self.dev.long_enter(job.slot, put)?,
            None => self.relay_kv(job, 1)?,
        }
        let y = self.dev.attn_relay(&AttnRelay {
            mats,
            out,
            pick,
            x: job.x_dev,
            q_norm,
            k_norm,
            table: job.table,
            slot: job.slot,
            eps: job.eps,
        });
        if job.put.is_some() {
            self.dev.long_leave(job.slot);
        }
        y.map(Some)
    }

    /// Chế độ của token kế, sau khi KV đã đủ chỗ cho nó.
    pub(super) fn flow_mode(
        &mut self,
        level: Option<u8>,
        total: usize,
        kv: (usize, usize, usize),
    ) -> Result<FlowMode, GpuError> {
        if level != Some(0) {
            self.kv_ahead(kv)?;
        }
        let full = total > 0 && self.experts.len() >= total;
        Ok(FlowMode::pick(level, full))
    }
}

/// Đầu token. `total` là số expert của model, `kv_floats` là tổng f32 K/V mới của mọi lớp
/// attention, `kv` là (số lớp attention, số vị trí kể cả token này, `kv_dim`). Xem
/// `FlowMode::pick`.
pub(crate) fn flow_begin(
    layers: usize,
    total: usize,
    kv_floats: usize,
    kv: (usize, usize, usize),
) -> Result<FlowMode, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(FlowMode::default());
    };
    let mode = rt
        .flow_mode(llmk_env::GPU_FLOW.parse(), total, kv)
        .map_err(|err| GemvError::Device(err.msg))?;
    if !mode.block {
        return Ok(mode);
    }
    match rt.dev.flow_open(layers, kv_floats * 4) {
        Ok(()) => Ok(mode),
        Err(err) if err.code == CUDA_OOM => Ok(FlowMode::default()),
        Err(err) => Err(GemvError::Device(err.msg)),
    }
}

/// DeltaNet của một token, cổng tính trên card. `None` khi card không nhận lớp này.
pub(crate) fn flow_delta(job: &DeltaJob<'_>) -> Result<Option<u64>, GemvError> {
    let err = |e: GpuError| GemvError::Device(e.msg);
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let Some((qkv, beta, proj)) = delta_mats(rt, job).filter(|_| job.stable) else {
        return Ok(None);
    };
    rt.dev.silu_gate = job.silu;
    if !rt.ensure_ssm(job.slots, job.n_v, job.d).map_err(err)? {
        return Ok(None);
    }
    let hist = rt
        .ensure_conv(job.slots, job.slot, job.conv_k, job.channels)
        .map_err(err)?;
    let stride = job.n_v * job.d * job.d * 4;
    let off = job.slot * stride;
    if job.slot >= job.slots || off + stride > rt.ssm_bytes {
        return Err(GemvError::Device(
            llmk_env::tr!(
                "state DeltaNet lệch slot",
                "DeltaNet state does not match slot"
            )
            .into(),
        ));
    }
    let state = rt.ssm + off as u64;
    let mut pin = |v: &[f32]| rt.pinned_vec(f32_slice_bytes(v)).map_err(err);
    let (conv, norm, dt, a) = (
        pin(job.conv)?,
        pin(job.norm)?,
        pin(job.dt)?,
        pin(job.ssm_a)?,
    );
    let started = std::time::Instant::now();
    let y = rt
        .dev
        .flow_delta(&FlowDelta {
            qkv,
            beta,
            proj,
            x: job.x_dev,
            hist,
            conv,
            state,
            norm,
            dt,
            a,
            channels: job.channels,
            k: job.conv_k,
            n_qk: job.n_qk,
            n_v: job.n_v,
            d: job.d,
            eps: job.eps,
        })
        .map_err(err)?;
    GEMV_US.fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    GEMV_N.fetch_add(3, Relaxed);
    Ok(Some(y))
}

/// Combine của khối `src` với gain tính trên card.
/// `extra`: vector cố định của model cộng thêm vào `src`, ghim trên card ở lần đầu.
pub(crate) fn flow_combine(
    src: u64,
    extra: Option<&[f32]>,
    hidden: usize,
) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa token", "GPU was shut down mid-token").into(),
        ));
    };
    let extra = super::state::norm_vec(rt, extra.map_or(&[], f32_slice_bytes));
    extra
        .and_then(|extra| rt.dev.flow_combine(src, extra, hidden))
        .map_err(|err| GemvError::Device(err.msg))
}

/// Bật tiếp sức cho token vừa `flow_begin`. `None` khi card không nhận (thiếu RAM ghim).
pub(crate) fn relay_begin(layers: usize) -> Option<RelayPort> {
    let mut slot = access();
    slot.as_mut()?.dev.relay_open(layers).ok()
}

pub(crate) fn attn_relay(job: &AttnRelayJob<'_>) -> Result<Option<u64>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    rt.attn_relay(job).map_err(|err| GemvError::Device(err.msg))
}

/// Hết phần xếp lệnh và ghi sổ của token tiếp sức.
pub(crate) fn relay_end() {
    if let Some(rt) = access().as_ref() {
        rt.dev.relay_close();
    }
}

/// Đặt hàng router của lần `moe_gpu_dev` kế; `None` trả về đường thường.
pub(crate) fn flow_route(layer: Option<usize>) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa token", "GPU was shut down mid-token").into(),
        ));
    };
    rt.dev
        .flow_route(layer)
        .map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn flow_push() -> Result<(), GemvError> {
    let slot = access();
    let Some(rt) = slot.as_ref() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa token", "GPU was shut down mid-token").into(),
        ));
    };
    rt.dev.flow_push().map_err(|err| GemvError::Device(err.msg))
}

pub(crate) fn flow_close() -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa token", "GPU was shut down mid-token").into(),
        ));
    };
    rt.dev
        .flow_close()
        .map_err(|err| GemvError::Device(err.msg))
}

/// Sau lần đợi cuối token.
pub(crate) fn flow_take() -> FlowOut {
    access()
        .as_mut()
        .map_or_else(Default::default, |rt| rt.dev.flow_take())
}

/// Card đang giữ ít nhất `total` expert.
pub(crate) fn card_holds(total: usize) -> bool {
    access()
        .as_ref()
        .is_some_and(|rt| total > 0 && rt.experts.len() >= total)
}

/// Card đủ chỗ giữ cả `total` expert, lúc đọc lẫn lúc viết.
fn fits(rt: &Runtime, total: usize) -> bool {
    total > 0 && !rt.broken && rt.cap >= total && rt.decode_cap >= total
}

/// Xem `fits`.
pub(crate) fn card_fits(total: usize) -> bool {
    access().as_ref().is_some_and(|rt| fits(rt, total))
}

/// Số expert còn thiếu để card giữ đủ `total`, khi sức chứa decode đủ cho tất cả; không thì 0.
pub(crate) fn card_missing(total: usize) -> usize {
    access()
        .as_ref()
        .filter(|rt| fits(rt, total))
        .map_or(0, |rt| total.saturating_sub(rt.experts.len()))
}
