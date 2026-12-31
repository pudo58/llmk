//! Bộ đọc model: hình dạng model mà core cần trước khi tính RAM và VRAM.
//!
//! Mỗi kiến trúc khai báo tiền tố metadata và có lớp MTP cuối hay không. Core, `gpu::layout`,
//! decoder và `ExpConfig` đọc số lớp, số lớp MoE, số expert, top-k và tên kiến trúc từ đây.
//! Stack cũ (`model.rs`, `stack_map.rs` của llmk-decoder) vẫn dò riêng khoá `llama`/`qwen4`.

use crate::gguf::GgufIndex;

/// Kiến trúc GGUF llmk biết đọc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Llama,
    Qwen4,
    Qwen4Exp,
    Qwen35Moe,
    Qwen3Moe,
    Qwen3,
    Qwen2,
    GptOss,
}

impl Arch {
    /// Thứ tự dò tiền tố metadata, như các tra cứu cũ.
    fn all() -> [Arch; 8] {
        [
            Arch::Llama,
            Arch::Qwen4,
            Arch::Qwen4Exp,
            Arch::Qwen35Moe,
            Arch::Qwen3Moe,
            Arch::Qwen3,
            Arch::Qwen2,
            Arch::GptOss,
        ]
    }

    /// Tên trong `general.architecture`, cũng là tiền tố metadata.
    pub fn name(self) -> &'static str {
        match self {
            Arch::Llama => "llama",
            Arch::Qwen4 => "qwen4",
            Arch::Qwen4Exp => "qwen4exp",
            Arch::Qwen35Moe => "qwen35moe",
            Arch::Qwen3Moe => "qwen3moe",
            Arch::Qwen3 => "qwen3",
            Arch::Qwen2 => "qwen2",
            Arch::GptOss => "gpt-oss",
        }
    }

    pub fn from_name(name: &str) -> Option<Arch> {
        Self::all().into_iter().find(|arch| arch.name() == name)
    }

    /// `nextn_predict_layers` lớp cuối là MTP, không chạy khi sinh.
    pub fn has_mtp(self) -> bool {
        matches!(self, Arch::Qwen4Exp | Arch::Qwen35Moe)
    }

    /// Chạy bằng forward `exp` của llmk-decoder.
    pub fn runs_exp(self) -> bool {
        self != Arch::Qwen4
    }

    /// Model FFN thường, không có expert.
    pub fn dense(self) -> bool {
        matches!(self, Arch::Llama | Arch::Qwen3 | Arch::Qwen2)
    }
}

/// Hình dạng model đọc từ metadata, trước khi phân loại tensor và lập kế hoạch bộ nhớ.
///
/// Giữ đúng quy tắc tra cứu trước đây: mỗi trường dò độc lập qua các tiền tố theo thứ tự
/// `Arch::all`, kể cả khi file ghi tên kiến trúc; `nextn_predict_layers` chỉ dò ở kiến trúc có
/// MTP. Lớp MTP đầu tiên tính riêng từ một tiền tố có MTP (xem `first_mtp`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelSpec {
    /// `general.architecture` nguyên văn, kể cả tên llmk chưa biết.
    pub name: Option<String>,
    /// Kiến trúc theo `name`; `None` khi thiếu tên hoặc tên lạ.
    pub arch: Option<Arch>,
    pub blocks: Option<u64>,
    /// Số lớp MTP cuối trừ khỏi số lớp MoE; 0 khi không có.
    pub nextn: u64,
    pub experts: Option<u64>,
    pub top_k: Option<u64>,
    /// Lớp MTP đầu tiên, xem `first_mtp`.
    mtp_from: Option<u32>,
}

impl ModelSpec {
    pub fn read(index: &GgufIndex) -> Self {
        let name = index.meta_str("general.architecture").map(str::to_owned);
        let arch = name.as_deref().and_then(Arch::from_name);
        let key = |arch: Arch, field: &str| index.meta_u64(&format!("{}.{field}", arch.name()));
        let any = |field: &str| Arch::all().into_iter().find_map(|arch| key(arch, field));
        let mtp_archs = || Arch::all().into_iter().filter(|arch| arch.has_mtp());
        let nextn = mtp_archs()
            .find_map(|arch| key(arch, "nextn_predict_layers"))
            .unwrap_or(0);
        // MTP: tiền tố có MTP đầu tiên có `block_count`, `nextn_predict_layers` cùng tiền tố.
        let mtp_from = mtp_archs()
            .find_map(|arch| key(arch, "block_count").map(|blocks| (arch, blocks)))
            .and_then(|(arch, blocks)| {
                let nextn = key(arch, "nextn_predict_layers")?;
                (nextn != 0 && nextn < blocks)
                    .then(|| u32::try_from(blocks - nextn).unwrap_or(u32::MAX))
            });
        Self {
            name,
            arch,
            blocks: any("block_count"),
            nextn,
            experts: any("expert_count"),
            top_k: any("expert_used_count"),
            mtp_from,
        }
    }

    /// Số lớp MoE chạy khi sinh: `block_count` trừ lớp MTP. `None` khi không còn lớp nào.
    pub fn moe_layers(&self) -> Option<u64> {
        self.blocks?.checked_sub(self.nextn).filter(|n| *n > 0)
    }

    /// Lớp MTP đầu tiên: tensor từ lớp này trở đi là MTP. Lấy tiền tố có MTP đầu tiên có
    /// `block_count` (`qwen4exp` rồi `qwen35moe`) và `nextn_predict_layers` của chính tiền tố đó;
    /// `None` khi nextn thiếu hoặc ngoài khoảng `0 < nextn < block_count`.
    pub fn first_mtp(&self) -> Option<u32> {
        self.mtp_from
    }
}

#[cfg(test)]
mod tests;
