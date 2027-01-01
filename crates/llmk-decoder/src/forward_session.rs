//! Forward greedy Qwen4: API `step_token` thay cho `Session::step_token` ở `llmk-core`.

use std::path::Path;

use llmk_core::Session;

use crate::decode::DecodeError;
use crate::decoder::{DecoderError, GreedyDecoder};

/// Phiên decode đầy đủ (embed → nhóm lớp → LM head), dùng cho `run` và tích hợp tùy chỉnh.
pub struct QwenForwardSession {
    decoder: GreedyDecoder,
    ctx_limit: usize,
}

impl QwenForwardSession {
    pub fn open(
        path: &Path,
        ram_bytes: u64,
        state_bytes: u64,
        ctx: u32,
    ) -> Result<Self, DecodeError> {
        let ctx_limit = usize::try_from(ctx).unwrap_or(usize::MAX);
        let decoder = GreedyDecoder::open(path, ram_bytes, state_bytes)?;
        Ok(Self { decoder, ctx_limit })
    }

    pub fn from_decoder(decoder: GreedyDecoder, ctx: u32) -> Self {
        Self {
            decoder,
            ctx_limit: usize::try_from(ctx).unwrap_or(usize::MAX),
        }
    }

    pub fn decoder(&self) -> &GreedyDecoder {
        &self.decoder
    }

    pub fn decoder_mut(&mut self) -> &mut GreedyDecoder {
        &mut self.decoder
    }

    pub fn session(&self) -> &Session {
        self.decoder.session()
    }

    pub fn session_mut(&mut self) -> &mut Session {
        self.decoder.session_mut()
    }

    pub fn tokens_seen(&self) -> u32 {
        self.decoder.tokens_seen()
    }

    pub fn ctx_remaining(&self) -> usize {
        self.ctx_limit
            .saturating_sub(self.decoder.tokens_seen() as usize)
    }

    /// Teacher-force một token prompt (không sinh id mới).
    pub fn feed_prompt(&mut self, token_id: u32) -> Result<(), DecodeError> {
        if self.decoder.tokens_seen() as usize >= self.ctx_limit {
            return Err(DecodeError::Decoder(DecoderError::Layout(
                llmk_env::tr!("đã đạt giới hạn ctx", "ctx limit reached").into(),
            )));
        }
        self.decoder.prefill(token_id)?;
        Ok(())
    }

    /// Một bước autoregressive greedy; trả token id tiếp theo.
    pub fn generate_one(&mut self, last_token_id: u32) -> Result<u32, DecodeError> {
        if self.decoder.tokens_seen() as usize >= self.ctx_limit {
            return Err(DecodeError::Decoder(DecoderError::Layout(
                llmk_env::tr!("đã đạt giới hạn ctx", "ctx limit reached").into(),
            )));
        }
        Ok(self.decoder.generate_next(last_token_id)?)
    }

    /// API tương đương `Session::step_token` đã định: `autoregressive = false` cho prompt,
    /// `true` để sinh thêm một token greedy.
    pub fn step_token(
        &mut self,
        token_id: u32,
        autoregressive: bool,
    ) -> Result<Option<u32>, DecodeError> {
        if autoregressive {
            Ok(Some(self.generate_one(token_id)?))
        } else {
            self.feed_prompt(token_id)?;
            Ok(None)
        }
    }
}
