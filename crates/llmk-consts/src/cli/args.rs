/// Cờ không nhận giá trị.
pub const FLAGS: &[&str] = &[
    "--json",
    "--gpu",
    "--tuned",
    "--gate-warm",
    "--show-special",
    "--strict",
];

/// Cờ của run và bench chỉ dùng khi prompt là văn bản.
pub const TEXT_FLAGS: &[&str] = &[
    "--prompt",
    "--prompt-file",
    "--special",
    "--show-special",
    "--output",
];
