//! Bảng tokenizer GPT-2 và SentencePiece trên CPU. Mỗi mảnh là byte gốc, có thể cắt giữa ký tự UTF-8.

use llmk_consts::tok::*;
use llmk_core::GgufIndex;
use std::path::Path;

mod chat;
mod decode;
mod encode;
mod error;
mod load;
mod script;
mod special;
mod split;
pub use chat::{
    CallArg, CallShape, ChatMessage, ChatOptions, Effort, Role, Thinking, ThinkingBoundary,
    ToolCall, Turn, TurnFormat, TurnMarks, escape_json, iso_today,
};
pub use decode::{DecodeOptions, StreamDecoder, Utf8Policy};
pub use encode::EncodeOptions;
pub use error::TokError;
pub use script::scripts;
pub use special::SpecialPolicy;

#[cfg(test)]
mod real_tests;
#[cfg(test)]
mod tests;

/// Cách chọn ID sau khi tách đoạn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pre {
    /// `qwen4`: tra nguyên đoạn trong vocab trước, không có mới ghép.
    WholeFirst,
    /// `qwen35`: luôn ghép.
    MergeOnly,
    /// `qwen2` (Qwen3): luôn ghép, và dấu tổ hợp không thuộc đoạn chữ.
    MergeNoMarks,
    /// `llama-bpe` (Llama 3): tra nguyên đoạn trước, dấu tổ hợp không thuộc đoạn chữ, và tối đa ba chữ số
    /// một đoạn.
    Llama3,
    /// `gpt-4o` (gpt-oss): tra nguyên đoạn trước, luật tách riêng (`split/o200k.rs`).
    O200k,
    /// SentencePiece (Llama 2, Mistral): không tách đoạn, ghép theo điểm của mảnh.
    Spm,
}

impl Pre {
    fn split(self, text: &str) -> split::Splits<'_> {
        let marks = !matches!(self, Self::MergeNoMarks | Self::Llama3);
        split::split(text, marks)
            .digits(if self == Self::Llama3 { 3 } else { 1 })
            .cased(self == Self::O200k)
    }

    fn whole_first(self) -> bool {
        matches!(self, Self::WholeFirst | Self::Llama3 | Self::O200k)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub pre: Pre,
    /// Cờ trong GGUF, chưa áp dụng chuẩn hoá.
    pub nfc: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayPolicy {
    Keep,
    HideSpecial,
}

#[derive(Debug)]
struct Merge {
    pair: (u32, u32),
    rank: u32,
    out: u32,
}

#[derive(Debug)]
pub struct Tokenizer {
    profile: Profile,
    chat_kind: Option<chat::ChatKind>,
    eos: u32,
    bos: Option<u32>,
    // EOS và các token control tên trong END_NAMES.
    ends: Vec<u32>,
    pieces: Vec<u8>,
    // offsets có thêm phần tử cuối bằng độ dài pieces.
    offsets: Vec<u32>,
    types: Vec<u8>,
    byte_id: [u32; BYTE_COUNT],
    // Chỉ chứa ID thường, sắp theo byte của mảnh.
    whole: Vec<u32>,
    max_piece_len: usize,
    // Chỉ có ở SentencePiece: hạng điểm của từng ID (0 là cao nhất), và thêm dấu cách ở đầu đoạn hay không.
    ranks: Vec<u32>,
    space_first: bool,
    // Nhóm theo byte đầu, tên dài đứng trước.
    specials: [Vec<u32>; BYTE_COUNT],
    merges: Vec<Merge>,
}

/// Chỉ giữ hai mảng chuỗi cần cho vocab và merge khi mở GGUF.
pub fn open(path: impl AsRef<Path>) -> Result<Tokenizer, TokError> {
    let index = llmk_core::open_with_strings(path.as_ref(), &[TOKENS, MERGES])?;
    Tokenizer::from_index(&index)
}

/// Chữ mà token đầu của câu trả lời mang thừa: dấu cách đầu đoạn của SentencePiece.
pub fn answer_lead(tok: &Tokenizer) -> &'static str {
    if tok.space_first { " " } else { "" }
}

/// Token mở đầu mọi prompt thô (Llama, Mistral). Mẫu chat tự đặt token này.
pub fn bos_id(tok: &Tokenizer) -> Option<u32> {
    tok.bos
}

impl Tokenizer {
    /// Index phải giữ cả tokens và merges. Có thể thả index ngay sau khi dựng.
    pub fn from_index(index: &GgufIndex) -> Result<Self, TokError> {
        load::build(index)
    }

    pub fn profile(&self) -> Profile {
        self.profile
    }

    pub fn eos_id(&self) -> u32 {
        self.eos
    }

    /// ID làm phần sinh dừng: EOS của GGUF hoặc token control tên trong `END_NAMES`.
    pub fn is_end(&self, id: u32) -> bool {
        self.ends.contains(&id)
    }

    pub fn vocab_len(&self) -> usize {
        self.types.len()
    }

    pub fn byte_id(&self, byte: u8) -> u32 {
        self.byte_id[byte as usize]
    }

    pub fn token_type(&self, id: u32) -> Result<u8, TokError> {
        self.types
            .get(id as usize)
            .copied()
            .ok_or(TokError::InvalidId(id))
    }

    pub fn piece(&self, id: u32) -> Result<&[u8], TokError> {
        self.token_type(id)?;
        Ok(self.bytes(id))
    }

    /// Chỉ dùng với ID đã kiểm hoặc lấy từ bảng nội bộ.
    fn bytes(&self, id: u32) -> &[u8] {
        let i = id as usize;
        &self.pieces[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    /// Tra mảnh thường cho cả hai profile, kể cả mảnh không có merge tạo ra.
    pub fn whole(&self, bytes: &[u8]) -> Option<u32> {
        self.whole
            .binary_search_by(|&id| self.bytes(id).cmp(bytes))
            .ok()
            .map(|i| self.whole[i])
    }

    /// Rank là vị trí trong GGUF trước khi sắp theo cặp.
    pub fn merge(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let i = self
            .merges
            .binary_search_by_key(&(left, right), |m| m.pair)
            .ok()?;
        let m = &self.merges[i];
        Some((m.rank, m.out))
    }

    /// Ghép byte theo thứ tự ID. EOS cũng tuân theo chính sách hiển thị.
    pub fn decode_bytes(&self, ids: &[u32], display: DisplayPolicy) -> Result<Vec<u8>, TokError> {
        let mut out = Vec::new();
        for &id in ids {
            let kind = self.token_type(id)?;
            if matches!(kind, NORMAL | BYTE) || display == DisplayPolicy::Keep {
                let bytes = self.bytes(id);
                out.try_reserve(bytes.len())?;
                out.extend_from_slice(bytes);
            }
        }
        Ok(out)
    }
}
