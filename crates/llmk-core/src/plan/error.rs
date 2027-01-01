use std::fmt;

#[derive(Debug)]
pub enum PlanError {
    Bytes(String),
    ExpertCount,
    Overflow,
    /// Phần luôn phải nằm trong RAM lớn hơn mức máy cho được.
    NotEnough {
        need: u64,
        have: u64,
    },
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes(text) => llmk_env::put!(
                f,
                "không đọc được trần RAM `{text}`",
                "cannot parse RAM budget `{text}`"
            ),
            Self::ExpertCount => llmk_env::put!(
                f,
                "có byte expert nhưng số expert bằng 0",
                "there are expert bytes but the expert count is 0"
            ),
            Self::Overflow => llmk_env::put!(f, "ngân sách RAM bị tràn số", "RAM budget overflows"),
            Self::NotEnough { need, have } => {
                let gib = |n: &u64| *n as f64 / (1u64 << 30) as f64;
                llmk_env::put!(
                    f,
                    "model cần ít nhất {:.1} GiB RAM, máy chỉ dành được {:.1} GiB; dùng bản lượng tử nhỏ hơn",
                    "model needs at least {:.1} GiB of RAM, this machine can spare only {:.1} GiB; use a smaller quantization",
                    gib(need),
                    gib(have)
                )
            }
        }
    }
}

impl std::error::Error for PlanError {}
