//! Graph decode Qwen4. Mỗi khối (DeltaNet, QSA, MoE, n-gram) sẽ là một file riêng từ mốc 6.

mod block_group;
mod block_group_load;
mod checksum;
mod decode;
mod decoder;
mod forward_session;
mod deltanet;
mod model;
mod stack_map;
mod toy_gguf;
mod embedding;
mod moe;
mod ngram;
mod norm;
mod qsa;
mod qwen_state;
mod residual4;

pub use block_group::{
    BlockGroupError, BlockGroupParams, BlockGroupState, BlockGroupTrace, MoeSessionBind, MoeStub,
    block_group_step,
};
pub use block_group_load::{
    BlockGroupHeap, block_group_enabled, block_group_moe_enabled, meta_pairs_block_group,
};
pub use toy_gguf::{ToyGgufSpec, write_toy_decode_gguf};
pub use checksum::f32_checksum;
pub use decode::{DecodeError, DecodeRequest, decode};
pub use decoder::{
    BlockGroupRunner, DecoderError, GreedyDecoder, argmax_greedy,
};
pub use forward_session::QwenForwardSession;
pub use model::{ModelError, QwenStackConfig, stack_config_from_index};
pub use stack_map::{
    BlkMoeNames, block_index, first_block_in_group, global_ngram_block, group_has_blk_moe,
    moe_geom_from_index, model_has_moe_stack, ngram_tensor_for_block,
};
pub use deltanet::{DeltaNetError, DeltaNetParams, DeltaNetState, deltanet_step};
pub use embedding::{EmbedError, gather_embedding_f32};
pub use moe::{
    ExpertWeights, MoeError, MoeGeom, MoeResidentNames, expert_weights_from_packed,
    ggml_gemv_dtype, moe_layer, moe_layer_f32, moe_layer_session, top_k_indices,
};
pub use ngram::{NgramError, NGRAM_ROWS, ngram_conv16, ngram_inject, ngram_row_indices};
pub use norm::{NormError, rms_norm};
pub use qsa::{QsaCache, QsaError, QsaParams, qsa_step};
pub use qwen_state::{QwenSession, QwenStateError};
pub use residual4::{Residual4Error, branch_mix, branch_scatter, residual4_add};
