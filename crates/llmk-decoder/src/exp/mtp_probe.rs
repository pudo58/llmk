//! `LLMK_MTP_PROBE=1`: đo thử lớp MTP (`blk.{n}.nextn`) của qwen4exp trên CPU.
//!
//! Ở bước t (token x[t]), mỗi phương án nối dựng residual HC cho lớp MTP từ trạng thái
//! cuối lớp chính của bước trước H[t−1] và embedding x[t], chạy lớp MTP với KV riêng, rồi
//! đoán token kế. Dòng `mtp_probe` in greedy của model chính cùng bước để chấm tỉ lệ trùng.
//! Dòng `mtp_chain` ghi chuỗi A và biên logit, t đếm từ 0 (pos = t + 1).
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

#[cfg(test)]
mod tests;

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
    depth: usize,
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

struct Guess {
    id: u32,
    margin: f32,
}

/// Giữ ID đầu khi hoà như probe cũ. Hai ID đồng hạng cho biên bằng 0.
fn top_two(x: &[f32]) -> Guess {
    let mut best = 0usize;
    let mut second = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate().skip(1) {
        if v > x[best] {
            second = x[best];
            best = i;
        } else if v > second {
            second = v;
        }
    }
    Guess {
        id: best as u32,
        margin: x[best] - second,
    }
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
        let depth = llmk_env::MTP_PROBE_DEPTH
            .parse::<usize>()
            .unwrap_or(1)
            .clamp(1, 3);
        if depth > 1 && recurrent {
            return Err(bad("rewind trên CPU chỉ hỗ trợ lớp MTP attention"));
        }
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
        // Chưa có H[-1]. Dùng 0 để hàng KV đầu chỉ phụ thuộc embedding x[0].
        let prev = llmk_env::MTP_PROBE_KV0
            .on()
            .then(|| vec![0.0; cfg.hc * cfg.hidden]);
        Ok(Self {
            eh: Matrix::load(session, &name("nextn.eh_proj.weight"))?,
            enorm: f32_named(session, &name("nextn.enorm.weight"))?,
            hnorm: f32_named(session, &name("nextn.hnorm.weight"))?,
            head: hc_named(session, &name("nextn.hc_head"))?,
            lm: Matrix::load(session, "output.weight")?,
            cfg,
            layer_ix,
            layer,
            depth,
            prev,
            variants,
        })
    }

    fn greedy(&self, session: &Session, mixed: &[f32]) -> Result<Guess, ExpError> {
        let mut logits = vec![0f32; self.cfg.vocab];
        self.lm.gemv(session, mixed, &mut logits)?;
        Ok(top_two(&logits))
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

    /// Sau FFN, hc_head chỉ đọc residual nên còn đủ bốn luồng cho lần nối kế.
    fn run(
        &mut self,
        session: &mut Session,
        v: usize,
        r: Vec<f32>,
        token: u32,
    ) -> Result<Guess, ExpError> {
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

    /// Chỉ giữ KV đến x[t], kể cả khi đọc embedding hoặc chạy bước tạm gặp lỗi.
    fn extend(
        &mut self,
        session: &mut Session,
        v: usize,
        chain: &mut Vec<Guess>,
    ) -> Result<(), ExpError> {
        let mark = self.variants[v].state.mark();
        let result = (|| {
            let mut embed = vec![0.0; self.cfg.hidden];
            let mut e = vec![0.0; self.cfg.hidden];
            let table = session.gather_plan("token_embd.weight")?;
            while chain.len() < self.depth {
                let token = chain.last().expect("đã đoán bước 1").id;
                crate::embedding::gather_bound(session, table, token, self.cfg.hidden, &mut embed)
                    .map_err(|err| ExpError::Layout(format!("MTP probe: {err}")))?;
                rms_norm(&embed, &self.enorm, self.cfg.eps, &mut e)?;
                let h = &self.variants[v].state.residual;
                let r = self.join(session, Join::Stream, h, &e)?;
                chain.push(self.run(session, v, r, token)?);
            }
            Ok(())
        })();
        // run ghi đè residual từ đầu. H chính cho bước kế nằm riêng trong prev.
        self.variants[v]
            .state
            .rewind(&mark, self.cfg.n_kv * self.cfg.head_dim);
        result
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
    let pos = seq.state.tokens.len();
    let mut e = vec![0f32; probe.cfg.hidden];
    rms_norm(embed, &probe.enorm, probe.cfg.eps, &mut e)?;
    // KV0 chỉ căn mốc nén, không chấm dự đoán từ H giả.
    if pos == 1 {
        for v in 0..probe.variants.len() {
            let r = probe.join(session, probe.variants[v].join, &prev, &e)?;
            probe.run(session, v, r, token)?;
        }
        return Ok(());
    }
    let main = probe.greedy(session, mixed)?.id;
    let mut line = format!("mtp_probe pos={pos} main={main}");
    let mut chain = Vec::with_capacity(probe.depth);
    for v in 0..probe.variants.len() {
        let join = probe.variants[v].join;
        let r = probe.join(session, join, &prev, &e)?;
        let guess = probe.run(session, v, r, token)?;
        line.push_str(&format!(" {}={}", probe.variants[v].name, guess.id));
        if matches!(join, Join::Stream) {
            chain.push(guess);
            if probe.depth > 1 {
                probe.extend(session, v, &mut chain)?;
            }
        }
    }
    eprintln!("{line}");
    let mut line = format!("mtp_chain t={}", pos - 1);
    for (i, guess) in chain.iter().enumerate() {
        line.push_str(&format!(" y{}={}", i + 1, guess.id));
    }
    for (i, guess) in chain.iter().enumerate() {
        line.push_str(&format!(" m{}={}", i + 1, guess.margin));
    }
    eprintln!("{line}");
    Ok(())
}
