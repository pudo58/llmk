use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::state::ExpState;
use super::weights::{BlockWeights, HcWeights, Weights};

pub struct ExpModel {
    cfg: ExpConfig,
    state: ExpState,
    /// Trọng số theo lớp cho đường GPU, tra tên ở token đầu (L5).
    weights: Option<Weights>,
}

impl ExpModel {
    pub fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    pub fn load(index: &llmk_core::GgufIndex) -> Result<Self, ExpError> {
        let cfg = ExpConfig::load(index).map_err(ExpError::Layout)?;
        let state = ExpState::new(&cfg);
        Ok(Self {
            cfg,
            state,
            weights: None,
        })
    }

    pub fn step(
        &mut self,
        session: &mut Session,
        embed: &[f32],
        token: u32,
    ) -> Result<Vec<f32>, ExpError> {
        if embed.len() != self.cfg.hidden {
            return Err(ExpError::Layout("embedding không khớp hidden".into()));
        }
        let cfg = &self.cfg;
        let pos_tokens = self.state.tokens.clone();
        let ple = if cfg.ple_layers.iter().any(|layer| *layer < cfg.n_layers) {
            Some(super::ple::gather(session, cfg, &pos_tokens, token)?)
        } else {
            None
        };
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        for s in 0..hc {
            self.state.residual[s * hidden..(s + 1) * hidden].copy_from_slice(embed);
        }
        if crate::gpu::gpu_on()
            && let Some(out) = self.step_dev(session, token, ple.as_deref())?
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
        for layer in 0..cfg.n_layers {
            if cfg.ple_layers.contains(&layer) {
                let ple = ple
                    .as_deref()
                    .ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                let tick = profile.then(std::time::Instant::now);
                super::ple::apply(session, cfg, &mut self.state, layer, ple)?;
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
            }
            let tick = profile.then(std::time::Instant::now);
            let attn = super::hc::mix(
                session,
                &self.state.residual,
                &format!("blk.{layer}.hc_attn_norm.weight"),
                &format!("blk.{layer}.hc_attn_down_inject.weight"),
                &format!("blk.{layer}.hc_attn_up.weight"),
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
            let block = if cfg.recurrent[layer] {
                super::deltanet::step(session, cfg, &mut self.state, layer, &attn.mixed)?
            } else {
                super::attn::step(session, cfg, &mut self.state, layer, &attn.mixed)?
            };
            if let Some(tick) = tick {
                if cfg.recurrent[layer] {
                    linear_t += tick.elapsed();
                } else {
                    attn_t += tick.elapsed();
                }
            }
            super::hc::combine(&mut self.state.residual, &block, &attn.inject, hc, hidden);
            let tick = profile.then(std::time::Instant::now);
            let ffn = super::hc::mix(
                session,
                &self.state.residual,
                &format!("blk.{layer}.hc_ffn_norm.weight"),
                &format!("blk.{layer}.hc_ffn_down_inject.weight"),
                &format!("blk.{layer}.hc_ffn_up.weight"),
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
            let moe = super::ffn::step(session, cfg, layer, &ffn.mixed)?;
            if let Some(tick) = tick {
                moe_t += tick.elapsed();
            }
            super::hc::combine(&mut self.state.residual, &moe, &ffn.inject, hc, hidden);
        }
        self.state.tokens.push(token);
        let tick = profile.then(std::time::Instant::now);
        let head = super::hc::mix(
            session,
            &self.state.residual,
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
            hc,
            hidden,
            cfg.rank,
            false,
            cfg.eps,
        )?;
        if let Some(tick) = tick {
            hc_t += tick.elapsed();
            eprintln!(
                "LLMK_PROFILE ple_ms={:.1} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {}",
                ple_t.as_secs_f64() * 1000.0,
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

impl ExpModel {
    /// L1: residual HC nằm trên card suốt token. HC mix và phép cộng residual chạy trên
    /// card; host chỉ đợi card ở lần đọc mà phần CPU thật sự cần (`ba` của DeltaNet, q/k/v
    /// của attention, logits router + `x` cho expert trượt, PLE, đầu ra). `None` khi HC
    /// lớp đầu không chạy được trên card: chưa đổi trạng thái nào, caller dùng đường host.
    fn step_dev(
        &mut self,
        session: &mut Session,
        token: u32,
        ple: Option<&[f32]>,
    ) -> Result<Option<Vec<f32>>, ExpError> {
        if self.weights.is_none() {
            // L5: tra tên tensor một lần. Model thiếu tensor nào thì để đường host lo.
            match Weights::load(session, &self.cfg) {
                Ok(weights) => self.weights = Some(weights),
                Err(_) => return Ok(None),
            }
        }
        let Some(weights) = self.weights.as_ref() else {
            return Ok(None);
        };
        let cfg = &self.cfg;
        let hidden = cfg.hidden;
        let hc = cfg.hc;
        if !crate::gpu::res_write(&self.state.residual)? {
            return Ok(None);
        }
        let profile = profile_enabled();
        let mut ple_t = std::time::Duration::ZERO;
        let mut hc_t = std::time::Duration::ZERO;
        let mut linear_t = std::time::Duration::ZERO;
        let mut attn_t = std::time::Duration::ZERO;
        let mut moe_t = std::time::Duration::ZERO;
        let mut inject = vec![0f32; hc];
        let mut gains = vec![0f32; hc];
        for layer in 0..cfg.n_layers {
            if cfg.ple_layers.contains(&layer) {
                let ple = ple.ok_or_else(|| ExpError::Layout("thiếu PLE".into()))?;
                let tick = profile.then(std::time::Instant::now);
                crate::gpu::res_read(&mut self.state.residual)?;
                super::ple::apply(session, cfg, &mut self.state, layer, ple)?;
                crate::gpu::res_write(&self.state.residual)?;
                if let Some(tick) = tick {
                    ple_t += tick.elapsed();
                }
            }
            let tick = profile.then(std::time::Instant::now);
            let lw = &weights.layers[layer];
            let Some(x_dev) = hc_dev(session, cfg, &lw.hc_attn, true)? else {
                if layer == 0 {
                    return Ok(None);
                }
                return Err(ExpError::Layout(format!("HC lớp {layer} rời card")));
            };
            if let Some(tick) = tick {
                hc_t += tick.elapsed();
            }
            let tick = profile.then(std::time::Instant::now);
            let queued = match &lw.block {
                BlockWeights::Delta(w) => super::deltanet::step_dev(
                    session,
                    cfg,
                    &self.state,
                    layer,
                    w,
                    x_dev,
                    &mut inject,
                )?,
                BlockWeights::Attn(w) => super::attn::step_dev(
                    session,
                    cfg,
                    &mut self.state,
                    layer,
                    w,
                    x_dev,
                    &mut inject,
                )?,
            };
            match queued {
                Some(y) => {
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(y, None, None, &gains, hidden)?;
                }
                None => {
                    let mut x = vec![0f32; hidden];
                    crate::gpu::mix_read(&mut inject, Some(&mut x))?;
                    let block = if cfg.recurrent[layer] {
                        super::deltanet::step(session, cfg, &mut self.state, layer, &x)?
                    } else {
                        super::attn::step(session, cfg, &mut self.state, layer, &x)?
                    };
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(0, Some(&block), None, &gains, hidden)?;
                }
            }
            if let Some(tick) = tick {
                if cfg.recurrent[layer] {
                    linear_t += tick.elapsed();
                } else {
                    attn_t += tick.elapsed();
                }
            }
            let tick = profile.then(std::time::Instant::now);
            let x_dev = hc_dev(session, cfg, &lw.hc_ffn, true)?
                .ok_or_else(|| ExpError::Layout(format!("HC ffn lớp {layer} rời card")))?;
            if let Some(tick) = tick {
                hc_t += tick.elapsed();
            }
            let tick = profile.then(std::time::Instant::now);
            match super::ffn::step_dev(session, cfg, layer, &lw.ffn, x_dev, &mut inject)? {
                super::ffn::DevFfn::Queued { y, cpu } => {
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(y, None, cpu.as_deref(), &gains, hidden)?;
                }
                super::ffn::DevFfn::Host { x } => {
                    let moe = super::ffn::step(session, cfg, layer, &x)?;
                    gains_of(&inject, &mut gains);
                    crate::gpu::combine(0, Some(&moe), None, &gains, hidden)?;
                }
            }
            if let Some(tick) = tick {
                moe_t += tick.elapsed();
            }
        }
        self.state.tokens.push(token);
        let tick = profile.then(std::time::Instant::now);
        hc_dev(session, cfg, &weights.head, false)?
            .ok_or_else(|| ExpError::Layout("HC đầu ra rời card".into()))?;
        let mut mixed = vec![0f32; hidden];
        crate::gpu::mix_read(&mut [], Some(&mut mixed))?;
        if let Some(tick) = tick {
            hc_t += tick.elapsed();
            eprintln!(
                "LLMK_PROFILE ple_ms={:.1} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {} {} {} {}",
                ple_t.as_secs_f64() * 1000.0,
                hc_t.as_secs_f64() * 1000.0,
                linear_t.as_secs_f64() * 1000.0,
                attn_t.as_secs_f64() * 1000.0,
                moe_t.as_secs_f64() * 1000.0,
                crate::gpu::profile_note(),
                super::ffn::moe_note(),
                super::attn::attn_note(),
                session.expert_cache_mut().take_stats().note(),
            );
        }
        Ok(Some(mixed))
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
        down: session.resident(w.down),
        up: session.resident(w.up),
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
    *ON.get_or_init(|| std::env::var_os("LLMK_PROFILE").is_some())
}
