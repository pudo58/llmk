//! Một nhóm lớp Qwen4 thu nhỏ: 3×(DeltaNet+FFN) + 1×(QSA+FFN), residual 4 nhánh.

use llmk_cpu::GemvDType;

use crate::checksum::f32_checksum;
use crate::deltanet::{DeltaNetError, DeltaNetParams, DeltaNetState, deltanet_step};

use crate::moe::{ExpertWeights, MoeError, MoeGeom, moe_layer, moe_layer_session};
use crate::stack_map::{BlkMoeNames, block_index};
use crate::ngram::{self, NgramError};
use crate::qsa::{QsaCache, QsaError, QsaParams, qsa_step};
use crate::residual4::{Residual4Error, branch_mix};

const DELTANET_LAYERS: usize = 3;
const SUBLAYERS: usize = DELTANET_LAYERS + 1;

#[derive(Debug)]
pub enum BlockGroupError {
    Shape,
    DeltaNet(DeltaNetError),
    Qsa(QsaError),
    Ngram(NgramError),
    Residual4(Residual4Error),
    Moe(MoeError),
}

impl std::fmt::Display for BlockGroupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape => f.write_str("block_group: kích thước không khớp"),
            Self::DeltaNet(err) => write!(f, "block_group: {err}"),
            Self::Qsa(err) => write!(f, "block_group: {err}"),
            Self::Ngram(err) => write!(f, "block_group: {err}"),
            Self::Residual4(err) => write!(f, "block_group: {err}"),
            Self::Moe(err) => write!(f, "block_group: {err}"),
        }
    }
}

impl std::error::Error for BlockGroupError {}

pub struct MoeStub<'a> {
    pub geom: MoeGeom,
    pub router: &'a [u8],
    pub routed: &'a [ExpertWeights<'a>],
    pub shared: ExpertWeights<'a>,
}

/// Tham số cố định trong RAM / fixture (resident MoE cho nhóm thu nhỏ).
pub struct BlockGroupParams<'a> {
    pub hidden: usize,
    pub ngram_layer: usize,
    pub ngram_table_rows: u32,
    pub ngram_row_dim: usize,
    pub ngram_kernel: [f32; 3],
    pub ngram_branch_gates: [f32; 4],
    pub mix_gates: &'a [[f32; 4]; SUBLAYERS],
    pub scatter_gates: &'a [[f32; 4]; SUBLAYERS],
    /// Ba lớp DeltaNet dùng chung bộ trọng số (toy/CI); sau này mở rộng theo lớp.
    pub deltanet: &'a DeltaNetParams<'a>,
    pub qsa: QsaParams,
    pub qsa_capacity: usize,
    pub moe: Option<MoeStub<'a>>,
}

#[derive(Clone, Debug)]
pub struct BlockGroupState {
    pub branches: [Vec<f32>; 4],
    pub deltanet: [DeltaNetState; DELTANET_LAYERS],
    pub qsa: QsaCache,
    pub pos: usize,
    pub prev: [u32; 2],
}

impl BlockGroupState {
    pub fn new(hidden: usize, qsa_capacity: usize) -> Self {
        let branch = vec![0f32; hidden];
        Self {
            branches: [branch.clone(), branch.clone(), branch.clone(), branch],
            deltanet: std::array::from_fn(|_| DeltaNetState::new(hidden)),
            qsa: QsaCache::new(hidden, qsa_capacity),
            pos: 0,
            prev: [0, 0],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockGroupTrace {
    pub hidden_checksum: u64,
    pub deltanet_checksums: [u64; DELTANET_LAYERS],
    pub qsa_selected: Vec<u32>,
}

pub fn block_group_reset_from_embedding(state: &mut BlockGroupState, embed: &[f32]) {
    for branch in &mut state.branches {
        branch.copy_from_slice(embed);
    }
}

fn branch_refs_read(state: &BlockGroupState) -> [&[f32]; 4] {
    [
        &state.branches[0],
        &state.branches[1],
        &state.branches[2],
        &state.branches[3],
    ]
}

fn branch_scatter_state(
    state: &mut BlockGroupState,
    gates: &[f32; 4],
    delta: &[f32],
) -> Result<(), Residual4Error> {
    let hidden = delta.len();
    for (gate, branch) in gates.iter().zip(&mut state.branches) {
        if branch.len() != hidden {
            return Err(Residual4Error::Shape);
        }
        for i in 0..hidden {
            branch[i] += gate * delta[i];
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct MoeSessionBind {
    pub geom: MoeGeom,
    pub ty: GemvDType,
    pub group_index: u32,
}

#[allow(clippy::too_many_arguments)]
fn apply_moe_session(
    session: &mut llmk_core::Session,
    bind: MoeSessionBind,
    sublayer: usize,
    hidden: usize,
    x: &[f32],
    scratch_logits: &mut [f32],
    scratch_hidden: &mut [f32],
    out: &mut [f32],
) -> Result<(), MoeError> {
    let layer = block_index(bind.group_index, sublayer as u32);
    let names = BlkMoeNames::layer(layer);
    moe_layer_session(
        session,
        layer,
        bind.ty,
        bind.geom,
        names.resident(),
        x,
        out,
        scratch_logits,
        scratch_hidden,
    )?;
    if out.len() != hidden {
        return Err(MoeError::Shape);
    }
    Ok(())
}

fn apply_moe_stub(
    stub: &MoeStub<'_>,
    hidden: usize,
    x: &[f32],
    scratch_logits: &mut [f32],
    scratch_hidden: &mut [f32],
    out: &mut [f32],
) -> Result<(), MoeError> {
    let geom = stub.geom;
    moe_layer(
        GemvDType::F32,
        stub.router,
        stub.routed,
        stub.shared,
        geom.num_experts,
        geom.top_k,
        hidden,
        x,
        out,
        scratch_logits,
        scratch_hidden,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_sublayer(
    params: &BlockGroupParams<'_>,
    state: &mut BlockGroupState,
    sublayer: usize,
    kind: SublayerKind,
    mixed: &mut [f32],
    sub_out: &mut [f32],
    moe_logits: &mut [f32],
    moe_scratch: &mut [f32],
    session: &mut Option<&mut llmk_core::Session>,
    moe_session: Option<MoeSessionBind>,
) -> Result<(), BlockGroupError> {
    let mix = &params.mix_gates[sublayer];
    let scatter = &params.scatter_gates[sublayer];
    branch_mix(mix, branch_refs_read(state), mixed).map_err(BlockGroupError::Residual4)?;

    match kind {
        SublayerKind::DeltaNet(idx) => {
            deltanet_step(
                params.deltanet,
                &mut state.deltanet[idx],
                mixed,
                sub_out,
            )
            .map_err(BlockGroupError::DeltaNet)?;
        }
        SublayerKind::Qsa => {
            qsa_step(
                &params.qsa,
                &mut state.qsa,
                mixed,
                mixed,
                mixed,
                sub_out,
            )
            .map_err(BlockGroupError::Qsa)?;
        }
    }

    if let (Some(sess), Some(bind)) = (session.as_mut(), moe_session) {
        let mut moe_out = vec![0f32; params.hidden];
        apply_moe_session(
            sess,
            bind,
            sublayer,
            params.hidden,
            sub_out,
            moe_logits,
            moe_scratch,
            &mut moe_out,
        )
        .map_err(BlockGroupError::Moe)?;
        sub_out.copy_from_slice(&moe_out);
    } else if let Some(stub) = params.moe.as_ref() {
        let mut moe_out = vec![0f32; params.hidden];
        apply_moe_stub(
            stub,
            params.hidden,
            sub_out,
            moe_logits,
            moe_scratch,
            &mut moe_out,
        )
        .map_err(BlockGroupError::Moe)?;
        sub_out.copy_from_slice(&moe_out);
    }

    branch_scatter_state(state, scatter, sub_out).map_err(BlockGroupError::Residual4)?;
    Ok(())
}

enum SublayerKind {
    DeltaNet(usize),
    Qsa,
}

pub fn merged_hidden_from_branches(state: &BlockGroupState) -> Vec<f32> {
    let h = state.branches[0].len();
    let mut sum = vec![0f32; h];
    for branch in &state.branches {
        for i in 0..h {
            sum[i] += branch[i];
        }
    }
    sum
}

fn merged_hidden_checksum(state: &BlockGroupState) -> u64 {
    f32_checksum(&merged_hidden_from_branches(state))
}

/// Teacher-forced một token: `embed` đã gather; `session` chỉ cho ngram (nếu tới lớp ngram).
#[allow(clippy::too_many_arguments)]
pub fn block_group_step(
    params: &BlockGroupParams<'_>,
    state: &mut BlockGroupState,
    mut session: Option<&mut llmk_core::Session>,
    ngram_tensor: Option<&str>,
    token_id: u32,
    embed: &[f32],
    moe_logits: &mut [f32],
    moe_scratch: &mut [f32],
    reset_branches: bool,
    moe_session: Option<MoeSessionBind>,
) -> Result<BlockGroupTrace, BlockGroupError> {
    if embed.len() != params.hidden {
        return Err(BlockGroupError::Shape);
    }
    if reset_branches {
        block_group_reset_from_embedding(state, embed);
    }

    if state.pos == params.ngram_layer
        && let (Some(sess), Some(name)) = (session.as_mut(), ngram_tensor)
    {
        let idx = ngram::ngram_row_indices(
            token_id,
            state.prev[0],
            state.prev[1],
            params.ngram_table_rows,
        );
        let nbytes = crate::ngram::NGRAM_ROWS * params.ngram_row_dim * 4;
        let mut raw = vec![0u8; nbytes];
        sess
            .gather_tensor_rows(name, &idx, &mut raw)
            .map_err(|e| BlockGroupError::Ngram(NgramError::from(e)))?;
        let chunks = raw.as_chunks::<4>();
        let gathered: Vec<f32> = chunks.0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let delta = ngram::ngram_conv16(
            &gathered,
            params.ngram_row_dim,
            params.hidden,
            &params.ngram_kernel,
        );
        branch_scatter_state(state, &params.ngram_branch_gates, &delta)
            .map_err(BlockGroupError::Residual4)?;
    }

    let mut mixed = vec![0f32; params.hidden];
    let mut sub_out = vec![0f32; params.hidden];
    for i in 0..DELTANET_LAYERS {
        run_sublayer(
            params,
            state,
            i,
            SublayerKind::DeltaNet(i),
            &mut mixed,
            &mut sub_out,
            moe_logits,
            moe_scratch,
            &mut session,
            moe_session,
        )?;
    }
    run_sublayer(
        params,
        state,
        DELTANET_LAYERS,
        SublayerKind::Qsa,
        &mut mixed,
        &mut sub_out,
        moe_logits,
        moe_scratch,
        &mut session,
        moe_session,
    )?;

    let trace = BlockGroupTrace {
        hidden_checksum: merged_hidden_checksum(state),
        deltanet_checksums: std::array::from_fn(|i| f32_checksum(&state.deltanet[i].s)),
        qsa_selected: state.qsa.last_selected.clone(),
    };

    state.prev[1] = state.prev[0];
    state.prev[0] = token_id;
    state.pos += 1;
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deltanet::DeltaNetParams;

    fn tiny_identity_params(h: usize) -> ([f32; 16], [f32; 4]) {
        let mut m = [0f32; 16];
        for i in 0..h {
            m[i * h + i] = 1.0;
        }
        (m, [1.0; 4])
    }

    #[test]
    fn block_group_runs_two_tokens_deterministically() {
        let h = 4;
        let (mat, norm_w) = tiny_identity_params(h);
        let dn = DeltaNetParams {
            w_z: &mat,
            w_s: &mat,
            w_u: &mat,
            w_o: &mat,
            norm_weight: &norm_w,
            hidden: h,
        };
        let mix = [[0.25; 4]; SUBLAYERS];
        let scatter = [[0.25; 4]; SUBLAYERS];
        let params = BlockGroupParams {
            hidden: h,
            ngram_layer: usize::MAX,
            ngram_table_rows: 64,
            ngram_row_dim: h,
            ngram_kernel: [0.5, 1.0, 0.5],
            ngram_branch_gates: [0.1; 4],
            mix_gates: &mix,
            scatter_gates: &scatter,
            deltanet: &dn,
            qsa: QsaParams { top_k: 2, hidden: h },
            qsa_capacity: 8,
            moe: None,
        };
        let mut state = BlockGroupState::new(h, params.qsa_capacity);
        let embed = [1.0, 0.0, 0.0, 0.0];
        let mut logits = [0f32; 4];
        let mut scratch = [0f32; 4];
        let t1 = block_group_step(
            &params,
            &mut state,
            None,
            None,
            1,
            &embed,
            &mut logits,
            &mut scratch,
            true,
            None,
        )
        .unwrap();
        let t2 = block_group_step(
            &params,
            &mut state,
            None,
            None,
            2,
            &[0.0, 1.0, 0.0, 0.0],
            &mut logits,
            &mut scratch,
            true,
            None,
        )
        .unwrap();
        assert_ne!(t1.hidden_checksum, t2.hidden_checksum);
    }
}