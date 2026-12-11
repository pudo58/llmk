use std::fmt;

#[derive(Debug)]
pub enum PlanError {
    Bytes(String),
    ExpertCount,
    Overflow,
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes(text) => write!(f, "không đọc được trần RAM `{text}`"),
            Self::ExpertCount => write!(f, "có byte expert nhưng số expert bằng 0"),
            Self::Overflow => write!(f, "ngân sách RAM bị tràn số"),
        }
    }
}

impl std::error::Error for PlanError {}
