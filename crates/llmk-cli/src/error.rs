#[derive(Debug)]
pub(crate) enum Stop {
    Usage(String),
    Data(String),
    #[allow(dead_code)]
    Unbuilt(String),
}

impl From<llmk_tok::TokError> for Stop {
    fn from(err: llmk_tok::TokError) -> Self {
        Self::Data(err.to_string())
    }
}
