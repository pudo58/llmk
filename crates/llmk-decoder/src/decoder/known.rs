//! Nạp token đã biết trước (vài token nối tiếp hội thoại, đoạn khuôn bắt buộc) theo lô tiếp sức.

use super::*;
use llmk_consts::decoder::decode::{FEW_LOT, FEW_LOT_MIN};

pub(crate) trait ReadKnown {
    /// Nạp `tokens` nối tiếp chuỗi trong một lô tiếp sức, không tính LM head. Trùng bit với nạp từng
    /// token khi expert trên card không đổi. `false`: model hoặc card không có đường này, chưa đổi gì,
    /// caller nạp từng token.
    fn read_lot(&mut self, tokens: &[u32]) -> Result<bool, DecoderError>;

    /// Nạp `tokens` nối tiếp chuỗi, không tính LM head: từng lô `FEW_LOT` token, phần ngắn hơn
    /// `FEW_LOT_MIN` hoặc lô không chạy được thì từng token.
    fn read_known(&mut self, tokens: &[u32]) -> Result<(), DecoderError>;
}

impl ReadKnown for GreedyDecoder {
    fn read_lot(&mut self, tokens: &[u32]) -> Result<bool, DecoderError> {
        let vocab = self.model.cfg.vocab;
        if tokens.len() < 2
            || self.model.exp.is_none()
            || self.runtime.gpu.is_none()
            || tokens.iter().any(|&token| token as usize >= vocab)
        {
            // Token sai để đường từng token báo lỗi.
            return Ok(false);
        }
        self.run_token(|model, seq| {
            let (Some(exp), Some(state)) = (&model.exp, &mut seq.exp) else {
                return Ok(false);
            };
            let embeds =
                gather_bound_many(&mut model.session, model.embed, tokens, model.cfg.hidden)?;
            let ran = exp
                .read_lot(state, &mut model.session, &embeds, tokens)
                .map_err(|err| DecoderError::Layout(err.to_string()))?;
            if ran {
                seq.tokens_seen += tokens.len() as u32;
            }
            Ok(ran)
        })
    }

    fn read_known(&mut self, tokens: &[u32]) -> Result<(), DecoderError> {
        let mut lots = true;
        let mut rest = tokens;
        while let Some(&first) = rest.first() {
            let lot = FEW_LOT.min(rest.len());
            if lots && lot >= FEW_LOT_MIN {
                lots = self.read_lot(&rest[..lot])?;
                if lots {
                    rest = &rest[lot..];
                    continue;
                }
            }
            self.step_token(first, false)?;
            rest = &rest[1..];
        }
        Ok(())
    }
}
