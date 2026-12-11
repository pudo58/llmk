#[derive(Debug)]
pub(crate) enum Stop {
    Usage(String),
    Data(String),
    #[allow(dead_code)]
    Unbuilt(String),
}
