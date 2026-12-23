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
            Self::Bytes(text) => write!(f, "không đọc được trần RAM `{text}`"),
            Self::ExpertCount => write!(f, "có byte expert nhưng số expert bằng 0"),
            Self::Overflow => write!(f, "ngân sách RAM bị tràn số"),
            Self::NotEnough { need, have } => {
                let gib = |n: &u64| *n as f64 / (1u64 << 30) as f64;
                write!(
                    f,
                    "model cần ít nhất {:.1} GiB RAM, máy chỉ dành được {:.1} GiB; dùng bản lượng tử nhỏ hơn",
                    gib(need),
                    gib(have)
                )
            }
        }
    }
}

impl std::error::Error for PlanError {}
