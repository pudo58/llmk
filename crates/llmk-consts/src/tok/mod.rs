//! Khoá GGUF, bảng ký hiệu và lớp Unicode của tokenizer.

pub mod chat;
pub mod unicode;

pub const MODEL: &str = "tokenizer.ggml.model";
pub const PRE: &str = "tokenizer.ggml.pre";
pub const NFC: &str = "tokenizer.ggml.normalizer.nfc";
pub const EOS: &str = "tokenizer.ggml.eos_token_id";
pub const BOS: &str = "tokenizer.ggml.bos_token_id";
pub const ADD_BOS: &str = "tokenizer.ggml.add_bos_token";
pub const ADD_EOS: &str = "tokenizer.ggml.add_eos_token";
pub const TOKENS: &str = "tokenizer.ggml.tokens";
pub const TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
pub const MERGES: &str = "tokenizer.ggml.merges";
pub const SCORES: &str = "tokenizer.ggml.scores";
pub const SPACE_FIRST: &str = "tokenizer.ggml.add_space_prefix";

/// SentencePiece viết dấu cách bằng ký tự này.
pub const SPM_SPACE: char = '\u{2581}';

/// Token control làm phần sinh dừng, cùng với EOS của GGUF. Qwen đóng một lượt bằng thẻ đầu
/// và đặt thẻ sau giữa hai tài liệu.
pub const END_NAMES: [&[u8]; 7] = [
    b"<|im_end|>",
    b"<|endoftext|>",
    b"<|eot_id|>",
    b"<|eom_id|>",
    b"<|end_of_text|>",
    b"<|return|>",
    b"<|call|>",
];

pub const NORMAL: u8 = 1;
pub const UNKNOWN: u8 = 2;
pub const CONTROL: u8 = 3;
pub const USER_DEFINED: u8 = 4;
pub const UNUSED: u8 = 5;
/// Một byte thô viết `<0xNN>` (SentencePiece).
pub const BYTE: u8 = 6;

pub const BYTE_COUNT: usize = 256;

/// 68 byte ngoài ba dải trực tiếp dùng các ký hiệu từ U+0100 đến U+0143.
pub const GPT2_BYTE: [Option<u8>; BYTE_COUNT + 68] = {
    let mut table = [None; BYTE_COUNT + 68];
    let mut next = BYTE_COUNT;
    let mut byte = 0;
    while byte < BYTE_COUNT {
        let symbol = match byte {
            33..=126 | 161..=172 | 174..=255 => byte,
            _ => {
                next += 1;
                next - 1
            }
        };
        table[symbol] = Some(byte as u8);
        byte += 1;
    }
    table
};

/// Nhóm chữ viết ngoài bảng Latinh, mỗi nhóm một bit. Chữ Hy Lạp không tính vì hay dùng trong công thức.
pub mod script {
    /// Chữ Hán, kèm dấu câu toàn chiều rộng của tiếng Trung và tiếng Nhật.
    pub const HAN: u8 = 1;
    pub const KANA: u8 = 1 << 1;
    pub const HANGUL: u8 = 1 << 2;
    pub const CYRILLIC: u8 = 1 << 3;
    pub const ARABIC: u8 = 1 << 4;
    pub const HEBREW: u8 = 1 << 5;
    /// Các chữ Ấn Độ, từ Devanagari tới Sinhala.
    pub const INDIC: u8 = 1 << 6;
    /// Thái và Lào.
    pub const THAI: u8 = 1 << 7;
}
