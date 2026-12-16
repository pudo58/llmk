use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::state::ExpState;
use super::weights::{BlockWeights, HcWeights, Weights};
use llmk_consts::qwen4::exp::forward::DELTA_PRE_MAX;
pub use llmk_consts::qwen4::exp::forward::PREFILL_WARM_DEFAULT;

mod chunk;
mod prefill;
use chunk::{ChunkRun, Pass1};
mod chunk_ffn;
mod chunk_layer;
mod ple_stream;

pub struct ExpModel {
    cfg: ExpConfig,
    weights: Weights,
    /// Lớp và đầu ra của model không HC (`qwen35moe`); khi có thì `weights` trống.
    plain: Option<super::plain::PlainWeights>,
    ple_table: Option<llmk_core::GatherPlan>,
    plan: super::plan::ExecutionPlan,
}

pub(crate) struct ExpSequence {
    state: ExpState,
    admission: super::ffn::Admission,
    /// Bước 1: expert (lớp, ID) router chọn trong `LLMK_PREFILL_WARM` token cuối của lô prefill
    /// gần nhất, xếp từ nguội tới nóng, cắt còn số slot card. `prefill_warm` dùng rồi xoá.
    warm_keys: Vec<llmk_core::ExpertKey>,
    /// Mọi expert trong cửa sổ, nguội tới nóng: làm nóng cache RAM trước (`LLMK_PREFILL_WARM_RAM`).
    warm_all: Vec<llmk_core::ExpertKey>,
    decode_cache: Option<super::decode_cache::DecodeCache>,
}

/// D5: điểm phục hồi trước lượt kiểm và đầu ra HC cuối của từng vị trí trong lượt.
pub(crate) type Verified = (SeqMark, Vec<Vec<f32>>);

/// D5: điểm phục hồi của một chuỗi, lấy ngay trước lượt kiểm nhiều token.
pub(crate) struct SeqMark {
    state: super::state::StateMark,
    /// Số vị trí KV trên card của từng slot attention.
    dev_kv: Vec<usize>,
}

pub fn prefill_warm_window() -> usize {
    use std::sync::OnceLock;
    static W: OnceLock<usize> = OnceLock::new();
    *W.get_or_init(|| {
        llmk_env::PREFILL_WARM
            .parse::<usize>()
            .unwrap_or(PREFILL_WARM_DEFAULT)
    })
}

impl BlockWeights {
    /// Cùng phép tính cho CPU và trường hợp GPU từ chối trước khi cập nhật trạng thái.
    fn host_step(
        &self,
        session: &Session,
        cfg: &ExpConfig,
        state: &mut ExpState,
        layer: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, ExpError> {
        match self {
            Self::Delta(w) => super::deltanet::step(session, cfg, state, layer, w, x),
            Self::Attn(w) => super::attn::step(session, cfg, state, layer, w, x),
        }
    }
}

impl ExpModel {
    pub fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    pub fn load(session: &Session, gpu: bool) -> Result<Self, ExpError> {
        let cfg = ExpConfig::load(session.index()).map_err(ExpError::Layout)?;
        // Đường card chỉ có cho HC; model không HC chạy lớp trên host.
        let plan = super::plan::ExecutionPlan::load(&cfg, gpu && !cfg.plain());
        let (weights, plain) = if cfg.plain() {
            let plain = super::plain::PlainWeights::load(session, &cfg, &plan)?;
            (Weights::empty(), Some(plain))
        } else {
            (Weights::load(session, &cfg, &plan)?, None)
        };
        if llmk_env::PLAN.on() {
            plan.report(&weights);
        }
        let ple_table = weights
            .layers
            .iter()
            .any(|l| l.ple.is_some())
            .then(|| session.gather_plan(&cfg.ple.table))
            .transpose()?;
        Ok(Self {
            cfg,
            weights,
            plain,
            plan,
            ple_table,
        })
    }

    pub(crate) fn sequence(&self) -> ExpSequence {
        ExpSequence {
            state: ExpState::new(&self.cfg),
            warm_keys: Vec::new(),
            warm_all: Vec::new(),
            decode_cache: None,
            admission: Default::default(),
        }
    }

    pub(crate) fn gather_ple(
        &self,
        seq: &ExpSequence,
        session: &mut Session,
        token: u32,
    ) -> Result<Option<Vec<f32>>, ExpError> {
        if let Some(table) = self.ple_table {
            return super::ple::gather(session, table, &self.cfg, &seq.state.tokens, token)
                .map(Some);
        }
        Ok(None)
    }

    pub(crate) fn step_prepared(
        &self,
        seq: &mut ExpSequence,
        session: &mut Session,
        embed: &[f32],
        token: u32,
        prepared: Option<Vec<f32>>,
    ) -> Result<Vec<f32>, ExpError> {
        if embed.len() != self.cfg.hidden {
            return Err(ExpError::Layout("embedding không khớp hidden".into()));
        }
        let cfg = &self.cfg;
        let ple = match prepared {
            Some(v) => Some(v),
            None => self.gather_ple(seq, session, token)?,
        };
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        for s in 0..hc {
            seq.state.residual[s * hidden..(s + 1) * hidden].copy_from_slice(embed);
        }
        if let Some(plain) = &self.plain {
            let out = plain.step(session, cfg, &mut seq.state)?;
            seq.state.tokens.push(token);
            return Ok(out);
        }
        if crate::gpu::gpu_on()
            && let Some(out) = self.step_dev(seq, session, token, ple.as_deref())?
        {
            return Ok(out);
        }
        let cfg = &self.cfg;
        let profile = profile_enabled();
        let mut ple_t = std::time::Duration::ZERO;
        let mut hc_t = std::time::Duration::ZERO;
        let mut linear_t = std::time::Duration::ZERO;
        let mut attn_t = std::time::Duration::ZERO;
        let mut moe_t = std::time::Duration::ZERO;
        for (layer, lw) in self.weights.layers.iter().enumerate() {
            if let Some(pw) = &lw.ple {
                let ple = ple
                    .as_deref()
                    .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                let tick = profile.then(std::time::Instant::now);
                super::ple::apply(session, cfg, &mut seq.state, pw, ple)?;
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
            }
            let tick = profile.then(std::time::Instant::now);
            let attn = super::hc::mix(
                session,
                &seq.state.residual,
                &lw.hc_attn,
                hc,
                hidden,
                cfg.rank,
                true,
                cfg.eps,
            )?;
            if let Some(tick) = tick {
                hc_t += tick.elapsed();
            }
            let tick = profile.then(std::time::Instant::now);
            let block = lw
                .block
                .host_step(session, cfg, &mut seq.state, layer, &attn.mixed)?;
            if let Some(tick) = tick {
                if cfg.recurrent[layer] {
                    linear_t += tick.elapsed();
                } else {
                    attn_t += tick.elapsed();
                }
            }
            super::hc::combine(&mut seq.state.residual, &block, &attn.inject, hc, hidden);
            let tick = profile.then(std::time::Instant::now);
            let ffn = super::hc::mix(
                session,
                &seq.state.residual,
                &lw.hc_ffn,
                hc,
                hidden,
                cfg.rank,
                true,
                cfg.eps,
            )?;
            if let Some(tick) = tick {
                hc_t += tick.elapsed();
            }
            let tick = profile.then(std::time::Instant::now);
            let moe = super::ffn::step(session, cfg, layer, &lw.ffn, &ffn.mixed)?;
            if let Some(tick) = tick {
                moe_t += tick.elapsed();
            }
            super::hc::combine(&mut seq.state.residual, &moe, &ffn.inject, hc, hidden);
        }
        seq.state.tokens.push(token);
        let tick = profile.then(std::time::Instant::now);
        let head = super::hc::mix(
            session,
            &seq.state.residual,
            self.weights.head()?,
            hc,
            hidden,
            cfg.rank,
            false,
            cfg.eps,
        )?;
        if let Some(tick) = tick {
            hc_t += tick.elapsed();
            let ple_gather = super::ple::gather_take();
            eprintln!(
                "LLMK_PROFILE ple_ms={:.1} ple_gather_ms={:.2} ple_rows={} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {}",
                ple_t.as_secs_f64() * 1000.0,
                ple_gather.0,
                ple_gather.1,
                hc_t.as_secs_f64() * 1000.0,
                linear_t.as_secs_f64() * 1000.0,
                attn_t.as_secs_f64() * 1000.0,
                moe_t.as_secs_f64() * 1000.0,
                crate::gpu::profile_note(),
                super::ffn::moe_note(),
                session.expert_cache_mut().take_stats().note(),
            );
        }
        Ok(head.mixed)
    }
}

fn warm_order(
    &(k, (count, last)): &(llmk_core::ExpertKey, (u32, usize)),
) -> (u32, usize, u32, u32) {
    (count, last, k.layer, k.expert)
}

/// Chỉ điều chỉnh LRU khi warm cuối lô sẽ ghi lại đủ `cap` khoá. Giữ
/// `per_layer` ô cho lớp tiếp theo. Cùng quy tắc phá hoà với warm cuối lô.
fn warm_candidates(
    heat: &std::collections::HashMap<llmk_core::ExpertKey, (u32, usize)>,
    cap: usize,
    per_layer: usize,
) -> Vec<llmk_core::ExpertKey> {
    if heat.len() < cap || cap <= per_layer {
        return Vec::new();
    }
    let mut ranked: Vec<_> = heat.iter().map(|(&k, &score)| (k, score)).collect();
    let skip = ranked.len() - (cap - per_layer);
    ranked.select_nth_unstable_by_key(skip, warm_order);
    ranked[skip..].iter().map(|&(k, _)| k).collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChunkPurpose {
    Prefill,
    BeforeWarm,
    Decode,
}

/// R8a: lấy và bỏ mọi bộ đếm profile dồn từ trước prefill (mở GPU, nạp trọng số resident,
/// lượt `serve` trước). Gọi trong `Owner::install` để phần GPU thấy runtime.
pub(crate) fn profile_drain(session: &mut Session) -> String {
    let ple = super::ple::gather_take();
    let ov = super::ffn::take_overlap_ms();
    let pcie = super::ffn::take_pcie_ms();
    let core = super::attn::take_core_ms();
    // R8i: lượt trước dừng giữa chừng có thể để lại số đếm thiếu expert.
    let short = super::ffn::take_overlap_short();
    format!(
        "{} {} {} {} ple_gather_ms={:.1} pcie_upload_ms={:.1} ov_ms={:.1} ov_short_n={} ov_short_layers={} attn_idx_ms={:.1} attn_cpu_ms={:.1} {}",
        crate::gpu::profile_note(),
        super::ffn::moe_note(),
        super::attn::attn_note(),
        session.expert_cache_mut().take_stats().note(),
        ple.0,
        pcie,
        ov.iter().sum::<f64>(),
        short[0],
        short[1],
        core.0,
        core.1,
        super::ffn::group_note(),
    )
}

/// D3: vùng device tạm của một lô prefill. Khi bỏ, kể cả trên đường lỗi, đợi stream (combine
/// đang treo và copy expert) rồi mới trả bộ nhớ, để không lệnh đã xếp nào đọc vùng đã giải phóng.
#[derive(Default)]
struct DevBufs(Vec<u64>);

impl DevBufs {
    fn alloc(&mut self, bytes: usize) -> Result<u64, ExpError> {
        let ptr = crate::gpu::dev_alloc(bytes)?;
        self.0.push(ptr);
        Ok(ptr)
    }

    /// Lối ra thành công của lô: trả vùng tạm HC/combine và báo lỗi nếu có (R11 review C2).
    /// Phần còn lại trả trong `Drop`; `Drop` vẫn là đường dọn khi đã có lỗi gốc.
    fn finish(self) -> Result<(), ExpError> {
        crate::gpu::batch_tmp_release().map_err(ExpError::Layout)
    }
}

impl Drop for DevBufs {
    fn drop(&mut self) {
        // R8: vùng tạm HC/combine sống suốt lô, trả ở đây cùng các vùng khác của lô (sau
        // `finish` thì đã trả, lần gọi này không làm gì).
        let _ = crate::gpu::batch_tmp_release();
        if self.0.is_empty() {
            return;
        }
        crate::gpu::dev_settle();
        for ptr in self.0.drain(..) {
            crate::gpu::dev_free(ptr);
        }
    }
}

/// Đầu vùng residual của lô khi slot `t` nằm đúng ở `slots[0] + t·bytes` và mỗi slot chứa
/// đúng `width` f32 (arena D3, `bytes` chia hết cho 256). `None`: đọc và ghi từng token.
fn packed_base(slots: &[u64], bytes: usize, width: usize) -> Option<u64> {
    let first = *slots.first()?;
    if width.checked_mul(4)? != bytes {
        return None;
    }
    let at = |t: usize| {
        (t as u64)
            .checked_mul(bytes as u64)
            .and_then(|off| first.checked_add(off))
    };
    slots
        .iter()
        .enumerate()
        .all(|(t, &ptr)| at(t) == Some(ptr))
        .then_some(first)
}

/// Job HC trên card với trọng số `w`.
fn hc_job<'a>(
    session: &'a Session,
    cfg: &ExpConfig,
    w: &HcWeights,
    with_inject: bool,
) -> crate::gpu::HcResJob<'a> {
    crate::gpu::HcResJob {
        norm_raw: session.resident(w.norm),
        down: w.down.bytes(session),
        up: w.up.bytes(session),
        hc: cfg.hc,
        hidden: cfg.hidden,
        rank: cfg.rank,
        with_inject,
        eps: cfg.eps,
    }
}

/// Xếp `HC_MIX` với trọng số `w` lên card, không đợi. `Some(con trỏ mixed)` khi đã xếp.
fn hc_dev(
    session: &Session,
    cfg: &ExpConfig,
    w: &HcWeights,
    with_inject: bool,
) -> Result<Option<u64>, ExpError> {
    Ok(crate::gpu::hc_res(&crate::gpu::HcResJob {
        norm_raw: session.resident(w.norm),
        down: w.down.bytes(session),
        up: w.up.bytes(session),
        hc: cfg.hc,
        hidden: cfg.hidden,
        rank: cfg.rank,
        with_inject,
        eps: cfg.eps,
    })?)
}

/// `gain[s] = 2·sigmoid(inject[s])`, đúng như `hc::combine` trên CPU.
fn gains_of(inject: &[f32], gains: &mut [f32]) {
    for (gain, inj) in gains.iter_mut().zip(inject) {
        *gain = 2.0 * super::math::sigmoid(*inj);
    }
}

fn profile_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| llmk_env::PROFILE.on())
}

#[cfg(test)]
mod tests;
