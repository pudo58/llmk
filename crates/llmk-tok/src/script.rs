//! Nhóm chữ viết của văn bản và của từng token.

use llmk_consts::tok::script::*;

use super::Tokenizer;

fn of_char(c: char) -> u8 {
    match u32::from(c) {
        0x0400..=0x052F => CYRILLIC,
        0x0590..=0x05FF => HEBREW,
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFE => {
            ARABIC
        }
        0x0900..=0x0DFF => INDIC,
        0x0E00..=0x0EFF => THAI,
        0x1100..=0x11FF | 0x3130..=0x318F | 0xAC00..=0xD7AF => HANGUL,
        0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF61..=0xFF9F => KANA,
        0x3000..=0x303F
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xF900..=0xFAFF
        | 0xFF00..=0xFF60
        | 0x20000..=0x3FFFF => HAN,
        _ => 0,
    }
}

/// Ký tự bị cắt giữa chừng, đoán theo byte đầu. Byte nối tiếp không cho biết gì: token mang byte đầu
/// đã được xét trước nó.
fn of_lead(byte: u8) -> u8 {
    match byte {
        0xD0..=0xD3 => CYRILLIC,
        0xD8..=0xDB => ARABIC,
        0xE0 => INDIC,
        0xE3 => KANA,
        0xE4..=0xE9 => HAN,
        0xEA..=0xED => HANGUL,
        _ => 0,
    }
}

fn of_bytes(bytes: &[u8]) -> u8 {
    bytes.utf8_chunks().fold(0, |all, chunk| {
        let whole = chunk.valid().chars().fold(0, |all, c| all | of_char(c));
        all | whole | chunk.invalid().first().map_or(0, |&b| of_lead(b))
    })
}

/// Các nhóm chữ có trong `text`, theo bit của `llmk_consts::tok::script`.
pub fn scripts(text: &str) -> u8 {
    of_bytes(text.as_bytes())
}

impl Tokenizer {
    /// `scripts` của từng token trong từ vựng.
    pub fn token_scripts(&self) -> Vec<u8> {
        (0..self.vocab_len() as u32)
            .map(|id| of_bytes(self.bytes(id)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripts_of_mixed_text() {
        assert_eq!(scripts("Mưa đá, naïve, αβ ≤ 26°C — “ổn” 🌧️ … ½"), 0);
        assert_eq!(scripts("mây积雨"), HAN);
        assert_eq!(scripts("vậy，"), HAN);
        assert_eq!(scripts("日本のかな"), HAN | KANA);
        assert_eq!(scripts("한국 и ไทย"), HANGUL | CYRILLIC | THAI);
        assert_eq!(scripts("עברית عربي हिन्दी"), HEBREW | ARABIC | INDIC);
    }

    #[test]
    fn cut_characters_go_by_their_first_byte() {
        let han = "积".as_bytes();
        assert_eq!(of_bytes(&han[..1]), HAN);
        assert_eq!(of_bytes(&han[..2]), HAN);
        assert_eq!(of_bytes(&han[1..]), 0);
        // Chữ Việt, dấu câu và biểu tượng bị cắt thì không thuộc nhóm nào.
        for text in ["ạ", "“", "🌧"] {
            assert_eq!(of_bytes(&text.as_bytes()[..2]), 0, "{text}");
        }
        assert_eq!(of_bytes(&"д".as_bytes()[..1]), CYRILLIC);
    }
}
