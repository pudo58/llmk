use super::*;

mod bpe;
#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Mặc định coi mọi tên là văn bản thường.
    pub special: SpecialPolicy,
    /// Báo lỗi khi vượt giới hạn. None cho phép mọi độ dài.
    pub max_ids: Option<usize>,
}

impl Tokenizer {
    /// Mã hoá nguyên văn, không chuẩn hoá và không thêm BOS hay EOS.
    pub fn encode(&self, text: &str, options: EncodeOptions) -> Result<Vec<u32>, TokError> {
        let mut ids = Vec::new();
        let mut emit = |id| {
            if let Some(limit) = options.max_ids
                && ids.len() >= limit
            {
                return Err(TokError::TooManyIds { limit });
            }
            ids.try_reserve(1)?;
            ids.push(id);
            Ok(())
        };

        let mut bpe = bpe::Bpe::default();
        let mut rest = text;
        while !rest.is_empty() {
            let found = special::find(self, rest, options.special);
            let end = found.map_or(rest.len(), |(pos, _)| pos);
            for part in self.profile.pre.split(&rest[..end]) {
                let bytes = part.as_bytes();
                if let &[byte] = bytes {
                    emit(self.byte_id(byte))?;
                } else if self.profile.pre.whole_first()
                    && bytes.len() <= self.max_piece_len
                    && let Some(id) = self.whole(bytes)
                {
                    emit(id)?;
                } else {
                    bpe.run(self, bytes, &mut emit)?;
                }
            }
            let Some((pos, id)) = found else {
                break;
            };
            emit(id)?;
            rest = &rest[pos + self.bytes(id).len()..];
        }
        Ok(ids)
    }
}
