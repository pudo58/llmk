use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::state::ExpState;

pub struct ExpModel {
    cfg: ExpConfig,
    state: ExpState,
}

impl ExpModel {
    pub fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    pub fn load(index: &llmk_core::GgufIndex) -> Result<Self, ExpError> {
        let cfg = ExpConfig::load(index).map_err(ExpError::Layout)?;
        let state = ExpState::new(&cfg);
        Ok(Self { cfg, state })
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
                "LLMK_PROFILE ple_ms={:.1} hc_ms={:.1} linear_ms={:.1} attn_ms={:.1} moe_ms={:.1} {}",
                ple_t.as_secs_f64() * 1000.0,
                hc_t.as_secs_f64() * 1000.0,
                linear_t.as_secs_f64() * 1000.0,
                attn_t.as_secs_f64() * 1000.0,
                moe_t.as_secs_f64() * 1000.0,
                crate::gpu::profile_note(),
            );
        }
        Ok(head.mixed)
    }
}

fn profile_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LLMK_PROFILE").is_some())
}
