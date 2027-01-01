//! Một token decode với residual HC nằm trên card.

use super::super::ffn::{self, DevFfn};
use super::super::ple::{self, PleToken};
use super::super::weights::LayerWeights;
use super::chunk_run::since;
use super::flow::FlowToken;
use super::*;
use std::time::{Duration, Instant};

/// Vùng dùng lại qua các lớp và thời gian từng phần (`LLMK_PROFILE`).
struct Step {
    inject: Vec<f32>,
    gains: Vec<f32>,
    profile: bool,
    ple: Duration,
    hc: Duration,
    linear: Duration,
    attn: Duration,
    moe: Duration,
}

/// L1: residual HC nằm trên card suốt token. HC mix và phép cộng residual chạy trên card; host chỉ
/// đợi card ở lần đọc mà phần CPU thật sự cần (`ba` của DeltaNet, q/k/v của attention, logits
/// router + `x` cho expert trượt, PLE, đầu ra). `None` khi HC lớp đầu không chạy được trên card:
/// chưa đổi trạng thái nào, caller dùng đường host.
pub(super) fn run(
    model: &ExpModel,
    seq: &mut ExpSequence,
    session: &mut Session,
    token: u32,
    ple: Option<&PleToken>,
) -> Result<Option<Vec<f32>>, ExpError> {
    let start = Instant::now();
    if model.cfg.dense() {
        crate::gpu::layers_grow(session)?;
    }
    if !crate::gpu::res_write(&seq.state.residual)? {
        return Ok(None);
    }
    let hc = model.cfg.hc;
    let mut step = Step {
        inject: vec![0f32; hc],
        gains: vec![0f32; hc],
        profile: profile_enabled(),
        ple: Duration::ZERO,
        hc: Duration::ZERO,
        linear: Duration::ZERO,
        attn: Duration::ZERO,
        moe: Duration::ZERO,
    };
    if let Some(cache) = seq.decode_cache.as_mut() {
        cache.begin_token();
    }
    let mut flow = model.flow_begin(&seq.state, 1)?;
    if flow.mode.relay {
        let tick = step.tick();
        if model.relay_ready(session)
            && let Some(mixed) = model.step_relay(&mut flow, seq, session, ple)?
        {
            seq.state.tokens.push(token);
            if let Some(tick) = tick {
                eprintln!(
                    "LLMK_PROFILE relay_ms={:.1} {} {}",
                    tick.elapsed().as_secs_f64() * 1000.0,
                    crate::gpu::profile_note(),
                    ffn::moe_note(),
                );
            }
            return Ok(Some(mixed));
        }
        flow.mode.relay = false;
        flow.mode.moe = flow.mode.full;
    }
    for (layer, lw) in model.weights.layers.iter().enumerate() {
        step.ple(model, seq, session, lw, ple)?;
        let tick = step.tick();
        let Some(x_dev) = hc_dev(session, &model.cfg, &lw.hc_attn, true)? else {
            if layer == 0 {
                return Ok(None);
            }
            return Err(ExpError::Layout(llmk_env::text!(
                "HC lớp {layer} rời card",
                "HC layer {layer} left the card"
            )));
        };
        step.hc += since(tick);
        step.block(model, seq, session, &flow, layer, x_dev)?;
        step.ffn(model, seq, session, &mut flow, layer)?;
    }
    seq.state.tokens.push(token);
    let tick = step.tick();
    hc_dev(session, &model.cfg, &model.weights.head, false)?.ok_or_else(|| {
        ExpError::Layout(llmk_env::tr!("HC đầu ra rời card", "output HC left the card").into())
    })?;
    let mut mixed = vec![0f32; model.cfg.hidden];
    if flow.mode.block {
        crate::gpu::flow_close()?;
    }
    crate::gpu::mix_ahead(&mut mixed)?;
    if flow.mode.block {
        model.flow_finish(&flow, &mut seq.state)?;
    }
    step.hc += since(tick);
    step.report(session, seq);
    model.relay_wait(start.elapsed());
    Ok(Some(mixed))
}

impl Step {
    fn tick(&self) -> Option<Instant> {
        self.profile.then(Instant::now)
    }

    /// Cổng từ `inject`, rồi cộng đầu ra khối vào residual: `y` trên card (thêm `extra`) hoặc `host`.
    fn combine(
        &mut self,
        y: u64,
        host: Option<&[f32]>,
        extra: Option<&[f32]>,
        hidden: usize,
    ) -> Result<(), ExpError> {
        gains_of(&self.inject, &mut self.gains);
        crate::gpu::combine(y, host, extra, &self.gains, hidden)?;
        Ok(())
    }

    fn ple(
        &mut self,
        model: &ExpModel,
        seq: &mut ExpSequence,
        session: &mut Session,
        lw: &LayerWeights,
        token: Option<&PleToken>,
    ) -> Result<(), ExpError> {
        let Some(pw) = &lw.ple else {
            return Ok(());
        };
        let row = token
            .ok_or_else(|| ExpError::Layout(llmk_env::tr!("thiếu PLE", "missing PLE").into()))?
            .get(session, &model.cfg)?;
        let tick = self.tick();
        crate::gpu::res_read(&mut seq.state.residual)?;
        ple::apply(session, &model.cfg, &mut seq.state, pw, row)?;
        crate::gpu::res_write(&seq.state.residual)?;
        self.ple += since(tick);
        Ok(())
    }

    /// DeltaNet hoặc attention, `x_dev` là đầu ra HC trước khối.
    fn block(
        &mut self,
        model: &ExpModel,
        seq: &mut ExpSequence,
        session: &mut Session,
        flow: &FlowToken,
        layer: usize,
        x_dev: u64,
    ) -> Result<(), ExpError> {
        let cfg = &model.cfg;
        let tick = self.tick();
        let state = &mut seq.state;
        let bias = model.weights.layers[layer].block.out_bias();
        match model.block_dev(flow, session, state, layer, x_dev, &mut self.inject)? {
            Some((y, true)) => crate::gpu::flow_combine(y, bias, cfg.hidden)?,
            Some((y, false)) => self.combine(y, None, bias, cfg.hidden)?,
            None => {
                let mut x = vec![0f32; cfg.hidden];
                crate::gpu::mix_read(&mut self.inject, Some(&mut x))?;
                let block = &model.weights.layers[layer].block;
                let out = block.host_step(session, cfg, state, layer, &x)?;
                self.combine(0, Some(&out), None, cfg.hidden)?;
            }
        }
        if cfg.recurrent[layer] {
            self.linear += since(tick);
        } else {
            self.attn += since(tick);
        }
        Ok(())
    }

    /// HC trước FFN, router, shared và expert.
    fn ffn(
        &mut self,
        model: &ExpModel,
        seq: &mut ExpSequence,
        session: &mut Session,
        flow: &mut FlowToken,
        layer: usize,
    ) -> Result<(), ExpError> {
        let (cfg, layers) = (&model.cfg, &model.weights.layers);
        let lw = &layers[layer];
        let tick = self.tick();
        let x_dev = hc_dev(session, cfg, &lw.hc_ffn, true)?.ok_or_else(|| {
            ExpError::Layout(llmk_env::text!(
                "HC ffn lớp {layer} rời card",
                "HC ffn layer {layer} left the card"
            ))
        })?;
        self.hc += since(tick);
        let tick = self.tick();
        if !model.ffn_flow(flow, session, layer, x_dev)? {
            let (cache, admission) = (seq.decode_cache.as_mut(), &mut seq.admission);
            let inject = &mut self.inject;
            match ffn::step_dev(session, cfg, layer, layers, x_dev, inject, cache, admission)? {
                DevFfn::Queued { y, cpu } => {
                    self.combine(y, None, cpu.as_deref(), cfg.hidden)?;
                }
                DevFfn::Host { x } => {
                    let moe = ffn::step(session, cfg, layer, &lw.ffn, &x)?;
                    self.combine(0, Some(&moe), None, cfg.hidden)?;
                }
            }
        }
        self.moe += since(tick);
        Ok(())
    }

    fn report(&self, session: &mut Session, seq: &ExpSequence) {
        if !self.profile {
            return;
        }
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let gather = ple::gather_take();
        eprintln!(
            "LLMK_PROFILE ple_ms={:.1} ple_gather_ms={:.2} ple_rows={} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {} {} g1_mode={}",
            ms(self.ple),
            gather.0,
            gather.1,
            ms(self.hc),
            ms(self.linear),
            ms(self.attn),
            ms(self.moe),
            crate::gpu::profile_note(),
            ffn::moe_note(),
            super::super::attn::attn_note(),
            session.expert_cache_mut().take_stats().note(),
            u8::from(seq.decode_cache.is_some()),
        );
    }
}
