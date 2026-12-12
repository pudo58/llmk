//! Trạng thái phiên Qwen4: bọc `Session` + nhóm lớp (mốc 6).

use crate::block_group::{BlockGroupError, block_group_step};
use crate::block_group::{BlockGroupParams, BlockGroupState, BlockGroupTrace};
use llmk_core::Session;

#[derive(Debug)]
pub enum QwenStateError {
    BlockGroup(BlockGroupError),
}

impl std::fmt::Display for QwenStateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BlockGroup(err) => write!(f, "qwen_state: {err}"),
        }
    }
}

impl std::error::Error for QwenStateError {}

impl From<BlockGroupError> for QwenStateError {
    fn from(err: BlockGroupError) -> Self {
        Self::BlockGroup(err)
    }
}

/// Buffer activation và trạng thái recurrent; `Session` giữ GGUF + cache.
pub struct QwenSession<'a> {
    pub core: Session,
    pub group: BlockGroupState,
    pub params: &'a BlockGroupParams<'a>,
    pub ngram_tensor: Option<&'a str>,
    moe_logits: Vec<f32>,
    moe_scratch: Vec<f32>,
}

impl<'a> QwenSession<'a> {
    pub fn open(
        core: Session,
        params: &'a BlockGroupParams<'a>,
        ngram_tensor: Option<&'a str>,
    ) -> Self {
        let hidden = params.hidden;
        let experts = params.moe.as_ref().map(|m| m.geom.num_experts).unwrap_or(1);
        Self {
            core,
            group: BlockGroupState::new(hidden, params.qsa_capacity),
            params,
            ngram_tensor,
            moe_logits: vec![0f32; experts],
            moe_scratch: vec![0f32; hidden],
        }
    }

    pub fn step_teacher_token(
        &mut self,
        token_id: u32,
        embed: &[f32],
    ) -> Result<BlockGroupTrace, QwenStateError> {
        let trace = block_group_step(
            self.params,
            &mut self.group,
            Some(&mut self.core),
            self.ngram_tensor,
            token_id,
            embed,
            &mut self.moe_logits,
            &mut self.moe_scratch,
            true,
            None,
        )?;
        Ok(trace)
    }
}
