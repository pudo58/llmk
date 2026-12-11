//! Greedy decode: embed → (nhóm lớp)×N → LM head (mốc 7).

use std::path::Path;
use std::sync::Arc;

use llmk_core::{GgmlType, Session, SessionError};
use llmk_cpu::{GemvDType, GemvError, WorkerPool, gemv};

use crate::block_group::{
    BlockGroupError, BlockGroupState, block_group_step, merged_hidden_from_branches,
};
use crate::block_group::MoeSessionBind;
use crate::block_group_load::{block_group_enabled, block_group_moe_enabled, BlockGroupHeap};
use crate::stack_map::{
    global_ngram_block, moe_geom_from_index, moe_router_dtype, ngram_tensor_for_block,
};
use crate::embedding::{EmbedError, gather_embedding_f32};
use crate::model::{ModelError, QwenStackConfig, stack_config_from_index};
use crate::moe::ggml_gemv_dtype;
use crate::norm::{NormError, rms_norm};

#[derive(Debug)]
pub enum DecoderError {
    Session(SessionError),
    Model(ModelError),
    Embed(EmbedError),
    BlockGroup(BlockGroupError),
    Norm(NormError),
    Gemv(GemvError),
    Layout(String),
}

impl std::fmt::Display for DecoderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Session(err) => write!(f, "decode: {err}"),
            Self::Model(err) => write!(f, "decode: {err}"),
            Self::Embed(err) => write!(f, "{err}"),
            Self::BlockGroup(err) => write!(f, "{err}"),
            Self::Norm(err) => write!(f, "decode: {err}"),
            Self::Gemv(err) => write!(f, "decode: {err}"),
            Self::Layout(msg) => write!(f, "decode: {msg}"),
        }
    }
}

impl std::error::Error for DecoderError {}

impl From<SessionError> for DecoderError {
    fn from(err: SessionError) -> Self {
        Self::Session(err)
    }
}

impl From<ModelError> for DecoderError {
    fn from(err: ModelError) -> Self {
        Self::Model(err)
    }
}

impl From<EmbedError> for DecoderError {
    fn from(err: EmbedError) -> Self {
        Self::Embed(err)
    }
}

impl From<BlockGroupError> for DecoderError {
    fn from(err: BlockGroupError) -> Self {
        Self::BlockGroup(err)
    }
}

impl From<NormError> for DecoderError {
    fn from(err: NormError) -> Self {
        Self::Norm(err)
    }
}

impl From<GemvError> for DecoderError {
    fn from(err: GemvError) -> Self {
        Self::Gemv(err)
    }
}

/// Runner một nhóm lớp; tham số nằm trong `BlockGroupHeap`.
pub struct BlockGroupRunner {
    heaps: Vec<BlockGroupHeap>,
    pub state: BlockGroupState,
    pub num_groups: u32,
    pub ngram_name: Option<String>,
    moe_bind: Option<MoeSessionBind>,
    moe_ty: Option<llmk_cpu::GemvDType>,
    moe_logits: Vec<f32>,
    moe_scratch: Vec<f32>,
}

impl BlockGroupRunner {
    pub fn from_heaps(
        heaps: Vec<BlockGroupHeap>,
        num_groups: u32,
        ngram_name: Option<String>,
        moe_geom: Option<crate::moe::MoeGeom>,
        moe_ty: Option<llmk_cpu::GemvDType>,
    ) -> Self {
        let hidden = heaps
            .first()
            .map(|h| h.hidden)
            .unwrap_or(1);
        let qsa_capacity = heaps.first().map(|h| h.qsa_capacity).unwrap_or(8);
        let logit_len = moe_geom.map(|g| g.num_experts).unwrap_or(1);
        Self {
            state: BlockGroupState::new(hidden, qsa_capacity),
            heaps,
            num_groups,
            ngram_name,
            moe_bind: moe_geom.map(|geom| MoeSessionBind {
                geom,
                ty: moe_ty.unwrap_or(llmk_cpu::GemvDType::F32),
                group_index: 0,
            }),
            moe_ty,
            moe_logits: vec![0f32; logit_len],
            moe_scratch: vec![0f32; hidden],
        }
    }

    fn heap_at(&self, group: u32) -> &BlockGroupHeap {
        self.heaps
            .get(group as usize)
            .or_else(|| self.heaps.first())
            .expect("runner phải có ít nhất một heap")
    }
}

pub struct GreedyDecoder {
    session: Session,
    cfg: QwenStackConfig,
    output_ty: GemvDType,
    output_rows: usize,
    output_cols: usize,
    norm_weight: Option<Vec<f32>>,
    tokens_seen: u32,
    group: Option<BlockGroupRunner>,
    pool: Arc<WorkerPool>,
}

impl GreedyDecoder {
    pub fn open(path: &Path, ram_bytes: u64, state_bytes: u64) -> Result<Self, DecoderError> {
        let session = Session::open(path, ram_bytes, state_bytes)?;
        let cfg = stack_config_from_index(session.index())?;
        let output = session
            .index()
            .tensors
            .iter()
            .find(|t| t.name == cfg.output_tensor)
            .ok_or_else(|| DecoderError::Layout("output.weight mất khỏi index".into()))?;
        let output_ty = ggml_gemv_dtype(output.ty)
            .ok_or_else(|| DecoderError::Layout(format!("LM head dtype {:?} chưa GEMV", output.ty)))?;
        let (output_rows, output_cols) = lm_head_dims(&cfg, output.dims.as_slice())?;
        validate_output_bytes(output.ty, output.nbytes, output_rows, output_cols)?;

        let norm_weight = session
            .index()
            .tensors
            .iter()
            .find(|t| t.name.contains("norm") && t.class == llmk_core::TensorClass::Resident)
            .map(|t| read_f32_tensor(&session, &t.name))
            .transpose()?
            .filter(|w| w.len() == cfg.hidden);

        let mut dec = Self {
            session,
            cfg,
            output_ty,
            output_rows,
            output_cols,
            norm_weight,
            tokens_seen: 0,
            group: None,
            pool: Arc::new(WorkerPool::new(
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1),
            )),
        };
        if block_group_enabled(dec.session.index()) {
            let heap0 = BlockGroupHeap::load(&dec.session, 0)?;
            let loops = if dec.cfg.num_groups > 0 {
                dec.cfg.num_groups
            } else {
                1
            };
            let mut heaps = Vec::with_capacity(loops as usize);
            for g in 0..loops {
                heaps.push(BlockGroupHeap::load_or_fallback(&dec.session, g, &heap0)?);
            }
            let ngram = dec.cfg.ngram_tensor.clone().or_else(|| {
                let blk = global_ngram_block(dec.session.index());
                let name = ngram_tensor_for_block(blk);
                if dec
                    .session
                    .index()
                    .tensors
                    .iter()
                    .any(|t| t.name == name)
                {
                    Some(name)
                } else {
                    None
                }
            });
            let moe_geom = if block_group_moe_enabled(dec.session.index()) {
                moe_geom_from_index(dec.session.index(), dec.cfg.hidden)
            } else {
                None
            };
            let moe_ty = moe_router_dtype(dec.session.index());
            dec.group = Some(BlockGroupRunner::from_heaps(
                heaps,
                loops,
                ngram,
                moe_geom,
                moe_ty,
            ));
        }
        Ok(dec)
    }

    pub fn attach_block_group(&mut self, runner: BlockGroupRunner) {
        self.group = Some(runner);
    }

    pub fn config(&self) -> &QwenStackConfig {
        &self.cfg
    }

    pub fn tokens_seen(&self) -> u32 {
        self.tokens_seen
    }

    pub fn has_block_group(&self) -> bool {
        self.group.is_some()
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    /// Prompt (`generate == false`) hoặc greedy một token (`generate == true`).
    pub fn step_token(
        &mut self,
        token_id: u32,
        generate: bool,
    ) -> Result<Option<u32>, DecoderError> {
        let pool = Arc::clone(&self.pool);
        pool.install(|| {
            if generate {
                Ok(Some(self.generate_next(token_id)?))
            } else {
                self.prefill(token_id)?;
                Ok(None)
            }
        })
    }

    pub fn prefill(&mut self, token_id: u32) -> Result<(), DecoderError> {
        let _ = self.forward_hidden(token_id)?;
        Ok(())
    }

    pub fn generate_next(&mut self, token_id: u32) -> Result<u32, DecoderError> {
        let hidden = self.forward_hidden(token_id)?;
        let logits = self.lm_head(&hidden)?;
        Ok(argmax_greedy(&logits))
    }

    fn forward_hidden(&mut self, token_id: u32) -> Result<Vec<f32>, DecoderError> {
        if token_id as usize >= self.cfg.vocab {
            return Err(DecoderError::Layout(format!(
                "token {token_id} vượt vocab {}",
                self.cfg.vocab
            )));
        }
        let mut embed = vec![0f32; self.cfg.hidden];
        gather_embedding_f32(
            &mut self.session,
            &self.cfg.embed_tensor,
            token_id,
            self.cfg.hidden,
            &mut embed,
        )?;

        let hidden = if let Some(group) = &mut self.group {
            run_group_stack(&mut self.session, group, &self.cfg, token_id, &embed)?
        } else {
            embed
        };
        self.tokens_seen += 1;
        Ok(hidden)
    }

    fn lm_head(&self, hidden: &[f32]) -> Result<Vec<f32>, DecoderError> {
        let weight = self
            .session
            .resident_tensor(&self.cfg.output_tensor)
            .map_err(DecoderError::from)?;
        let mut normed = hidden.to_vec();
        if let Some(w) = &self.norm_weight {
            let mut tmp = vec![0f32; hidden.len()];
            rms_norm(hidden, w, 1e-6, &mut tmp)?;
            normed = tmp;
        }
        let mut logits = vec![0f32; self.output_rows];
        gemv(
            self.output_ty,
            weight,
            self.output_rows,
            self.output_cols,
            &normed,
            &mut logits,
        )?;
        Ok(logits)
    }
}

fn run_group_stack(
    session: &mut Session,
    group: &mut BlockGroupRunner,
    cfg: &QwenStackConfig,
    token_id: u32,
    embed: &[f32],
) -> Result<Vec<f32>, DecoderError> {
    let ngram = group
        .ngram_name
        .as_deref()
        .or(cfg.ngram_tensor.as_deref());
    let loops = group.num_groups.max(1);
    let mut h = embed.to_vec();
    let use_moe = group.moe_bind.is_some()
        && group.moe_ty.is_some()
        && block_group_moe_enabled(session.index());
    for g in 0..loops {
        let reset = g == 0;
        if reset {
            crate::block_group::block_group_reset_from_embedding(&mut group.state, embed);
        }
        let heap = group.heap_at(g).clone();
        let dn = heap.deltanet_params();
        let params = heap.params_with(&dn);
        let moe_session = if use_moe {
            group.moe_bind.map(|mut bind| {
                bind.group_index = g;
                bind.ty = group.moe_ty.unwrap_or(bind.ty);
                bind
            })
        } else {
            None
        };
        let _trace = block_group_step(
            &params,
            &mut group.state,
            Some(session),
            ngram,
            token_id,
            if reset { embed } else { &h },
            &mut group.moe_logits,
            &mut group.moe_scratch,
            reset,
            moe_session,
        )?;
        h = merged_hidden_from_branches(&group.state);
    }
    Ok(h)
}

pub fn argmax_greedy(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            a.partial_cmp(b)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn lm_head_dims(cfg: &QwenStackConfig, dims: &[u64]) -> Result<(usize, usize), DecoderError> {
    if dims.len() >= 2 {
        let rows = usize::try_from(dims[0]).map_err(|_| DecoderError::Layout("lm rows".into()))?;
        let cols = usize::try_from(dims[1]).map_err(|_| DecoderError::Layout("lm cols".into()))?;
        if cols == cfg.hidden {
            return Ok((rows, cols));
        }
    }
    if dims.len() == 1 {
        let n = usize::try_from(dims[0]).map_err(|_| DecoderError::Layout("lm vec".into()))?;
        if n == cfg.vocab * cfg.hidden {
            return Ok((cfg.vocab, cfg.hidden));
        }
    }
    Err(DecoderError::Layout(
        "output.weight không khớp [vocab, hidden]".into(),
    ))
}

fn validate_output_bytes(
    ty: GgmlType,
    nbytes: u64,
    rows: usize,
    cols: usize,
) -> Result<(), DecoderError> {
    let need = lm_weight_bytes(ty, rows, cols)?;
    if nbytes != need as u64 {
        return Err(DecoderError::Layout(format!(
            "output.weight nbytes {nbytes} != {need}"
        )));
    }
    Ok(())
}

fn lm_weight_bytes(ty: GgmlType, rows: usize, cols: usize) -> Result<usize, DecoderError> {
    match ty {
        GgmlType::F32 => Ok(rows * cols * 4),
        GgmlType::BF16 => Ok(rows * cols * 2),
        GgmlType::Q8_0 => Ok(rows * (cols / 32 * 34).max(34)),
        GgmlType::Q5_0 if cols.is_multiple_of(32) => Ok(rows * (cols / 32 * 22)),
        GgmlType::Q4K if cols.is_multiple_of(256) => Ok(rows * (cols / 256 * 144)),
        // `output.weight` của file Q4_K_M thường là Q6_K.
        GgmlType::Q6K if cols.is_multiple_of(256) => Ok(rows * (cols / 256 * 210)),
        _ => Err(DecoderError::Layout(format!("{ty:?} chưa hỗ trợ LM head"))),
    }
}

fn read_f32_tensor(session: &Session, name: &str) -> Result<Vec<f32>, DecoderError> {
    let bytes = session.resident_tensor(name)?;
    if !bytes.len().is_multiple_of(4) {
        return Err(DecoderError::Layout(format!("{name} không phải F32")));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_picks_largest_logit() {
        assert_eq!(argmax_greedy(&[0.1, 0.9, 0.2]), 1);
    }
}