//! `LLMK_MTP_PROBE=1`: đo thử lớp MTP (`blk.{n}.nextn`) của qwen4exp trên CPU.
//!
//! Ở bước t (token x[t]), mỗi phương án nối dựng residual HC cho lớp MTP từ trạng thái
//! cuối lớp chính của bước trước H[t−1] và embedding x[t], chạy lớp MTP với KV riêng, rồi
//! đoán token kế. Dòng `mtp_probe` in greedy của model chính cùng bước để chấm tỉ lệ trùng.
//! Chỉ dùng để chọn ngữ nghĩa nối và đo tỉ lệ đúng; không đổi đầu ra của model chính.

use llmk_core::Session;

use super::ExpError;
use super::config::ExpConfig;
use super::forward::{ExpModel, ExpSequence};
use super::hc;
use super::state::ExpState;
use super::tensor::{Matrix, f32_named};
use super::weights::{HcWeights, LayerWeights, load_block, load_ffn};
use crate::norm::rms_norm;

/// Cách dựng residual lớp MTP từ H (4 luồng) và E = enorm(emb).
#[derive(Clone, Copy)]
enum Join {
    /// RMS từng luồng với lát `hnorm` của luồng, đầu vào eh_proj là [E; N_s].
    Stream,
    /// Một RMS trên cả 4 luồng, [E; N_s].
    Whole,
}

struct Variant {
    name: &'static str,
    join: Join,
    state: ExpState,
}

pub(crate) struct MtpProbe {
    cfg: ExpConfig,
    layer_ix: usize,
    layer: LayerWeights,
    eh: Matrix,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    head: HcWeights,
    lm: Matrix,
    prev: Option<Vec<f32>>,
    variants: Vec<Variant>,
}

fn hc_named(session: &Session, prefix: &str) -> Result<HcWeights, ExpError> {
    let norm = format!("{prefix}_norm.weight");
    let down = if session
        .index()
        .tensors
        .iter()
        .any(|t| t.name == format!("{prefix}_down_inject.weight"))
    {
        format!("{prefix}_down_inject.weight")
    } else {
        format!("{prefix}_down.weight")
    };
    Ok(HcWeights {
        norm: session.resident_id(&norm)?,
        norm_f32: f32_named(session, &norm)?,
        mix: Some([
            Matrix::load(session, &down)?,
            Matrix::load(session, &format!("{prefix}_up.weight"))?,
        ]),
    })
}

fn argmax(x: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

impl MtpProbe {
    fn open(model: &ExpModel, session: &Session) -> Result<Self, ExpError> {
        let index = session.index();
        let layer_ix = model.cfg.n_layers;
        let bad = |what: &str| ExpError::Layout(format!("MTP probe: {what}"));
        let recurrent = index
            .meta_bools("qwen4exp.attention.recurrent_layers")
            .and_then(|v| v.get(layer_ix).copied())
            .ok_or_else(|| bad("thiếu recurrent_layers"))?;
        let compress = index
            .meta_i32s("qwen4exp.attention.compress_ratios")
            .and_then(|v| v.get(layer_ix).copied())
            .ok_or_else(|| bad("thiếu compress_ratios"))?;
        let mut cfg = model.cfg.clone();
        cfg.n_layers = layer_ix + 1;
        cfg.recurrent.push(recurrent);
        cfg.compress.push(compress);
        let name = |rest: &str| format!("blk.{layer_ix}.{rest}");
        let layer = LayerWeights {
            ple: None,
            hc_attn: hc_named(session, &name("hc_attn"))?,
            block: load_block(session, &cfg, &model.plan, layer_ix)?,
            hc_ffn: hc_named(session, &name("hc_ffn"))?,
            ffn: load_ffn(session, &model.plan, layer_ix)?,
        };
        let joins = [("A", Join::Stream), ("C", Join::Whole)];
        let variants = joins
            .iter()
            .map(|&(name, join)| Variant {
                name,
                join,
                state: ExpState::new(&cfg),
            })
            .collect();
        eprintln!(
            "llmk: MTP probe lớp {layer_ix} recurrent={recurrent} compress={compress}, {} phương án",
            joins.len()
        );
        Ok(Self {
            eh: Matrix::load(session, &name("nextn.eh_proj.weight"))?,
            enorm: f32_named(session, &name("nextn.enorm.weight"))?,
            hnorm: f32_named(session, &name("nextn.hnorm.weight"))?,
            head: hc_named(session, &name("nextn.hc_head"))?,
            lm: Matrix::load(session, "output.weight")?,
            cfg,
            layer_ix,
            layer,
            prev: None,
            variants,
        })
    }

    fn greedy(&self, session: &Session, mixed: &[f32]) -> Result<u32, ExpError> {
        let mut logits = vec![0f32; self.cfg.vocab];
        self.lm.gemv(session, mixed, &mut logits)?;
        Ok(argmax(&logits))
    }

    /// Residual HC đầu lớp MTP theo phương án `join`.
    fn join(
        &self,
        session: &Session,
        join: Join,
        h: &[f32],
        e: &[f32],
    ) -> Result<Vec<f32>, ExpError> {
        let (hc, hidden, eps) = (self.cfg.hc, self.cfg.hidden, self.cfg.eps);
        let mut n = vec![0f32; hc * hidden];
        match join {
            Join::Stream => {
                for s in 0..hc {
                    let r = s * hidden..(s + 1) * hidden;
                    rms_norm(&h[r.clone()], &self.hnorm[r.clone()], eps, &mut n[r])?;
                }
            }
            Join::Whole => rms_norm(h, &self.hnorm, eps, &mut n)?,
        }
        let mut out = vec![0f32; hc * hidden];
        let mut x = vec![0f32; 2 * hidden];
        for s in 0..hc {
            let ns = &n[s * hidden..(s + 1) * hidden];
            x[..hidden].copy_from_slice(e);
            x[hidden..].copy_from_slice(ns);
            self.eh
                .gemv(session, &x, &mut out[s * hidden..(s + 1) * hidden])?;
        }
        Ok(out)
    }

    /// Chạy lớp MTP của một phương án trên residual `r`, trả token đoán.
    fn run(
        &mut self,
        session: &mut Session,
        v: usize,
        r: Vec<f32>,
        token: u32,
    ) -> Result<u32, ExpError> {
        let cfg = &self.cfg;
        let (hc, hidden, rank, eps) = (cfg.hc, cfg.hidden, cfg.rank, cfg.eps);
        let state = &mut self.variants[v].state;
        state.residual.copy_from_slice(&r);
        let attn = hc::mix(
            session,
            &state.residual,
            &self.layer.hc_attn,
            hc,
            hidden,
            rank,
            true,
            eps,
        )?;
        let block = self
            .layer
            .block
            .host_step(session, cfg, state, self.layer_ix, &attn.mixed)?;
        hc::combine(&mut state.residual, &block, &attn.inject, hc, hidden);
        let ffn = hc::mix(
            session,
            &state.residual,
            &self.layer.hc_ffn,
            hc,
            hidden,
            rank,
            true,
            eps,
        )?;
        let moe = super::ffn::step(session, cfg, self.layer_ix, &self.layer.ffn, &ffn.mixed)?;
        hc::combine(&mut state.residual, &moe, &ffn.inject, hc, hidden);
        state.tokens.push(token);
        let out = hc::mix(
            session,
            &state.residual,
            &self.head,
            hc,
            hidden,
            rank,
            false,
            eps,
        )?;
        self.greedy(session, &out.mixed)
    }
}

/// Gọi cuối bước CPU, khi `seq.state.residual` là H[t] và `mixed` là đầu ra HC chính.
pub(super) fn observe(
    model: &ExpModel,
    seq: &mut ExpSequence,
    session: &mut Session,
    embed: &[f32],
    token: u32,
    mixed: &[f32],
) -> Result<(), ExpError> {
    if seq.mtp.is_none() {
        seq.mtp = Some(Box::new(MtpProbe::open(model, session)?));
    }
    let h = seq.state.residual.clone();
    let probe = seq.mtp.as_mut().expect("vừa tạo");
    let Some(prev) = probe.prev.replace(h) else {
        return Ok(());
    };
    let main = probe.greedy(session, mixed)?;
    let mut e = vec![0f32; probe.cfg.hidden];
    rms_norm(embed, &probe.enorm, probe.cfg.eps, &mut e)?;
    let mut line = format!("mtp_probe pos={} main={main}", seq.state.tokens.len());
    for v in 0..probe.variants.len() {
        let r = probe.join(session, probe.variants[v].join, &prev, &e)?;
        let guess = probe.run(session, v, r, token)?;
        line.push_str(&format!(" {}={guess}", probe.variants[v].name));
    }
    eprintln!("{line}");
    Ok(())
}
