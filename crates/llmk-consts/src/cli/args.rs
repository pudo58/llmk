/// Cờ không nhận giá trị.
pub const FLAGS: &[&str] = &[
    "--json",
    "--gpu",
    "--tuned",
    "--gate-warm",
    "--show-special",
    "--strict",
    "--chat",
    "--show-thinking",
];

/// Cờ của run và bench chỉ dùng khi prompt là văn bản.
pub const TEXT_FLAGS: &[&str] = &[
    "--prompt",
    "--prompt-file",
    "--special",
    "--show-special",
    "--output",
    "--chat",
    "--thinking",
    "--effort",
    "--system",
    "--show-thinking",
];

/// Cờ nhận được của từng lệnh, chưa gồm `TEXT_FLAGS`.
pub const COMMAND_FLAGS: &[(&str, &[&str])] = &[
    ("probe", &["--ssd-file-mib"]),
    ("tensors", &["--model"]),
    (
        "plan",
        &[
            "--model",
            "--ram",
            "--state",
            "--ctx",
            "--ssd-file-mib",
            "--gpu",
        ],
    ),
    ("tokenize", &["--model", "--json"]),
    ("detokenize", &["--model", "--ids-file", "--strict"]),
    (
        "run",
        &[
            "--model",
            "--ids-file",
            "--force-ids",
            "--ctx",
            "--max-new",
            "--ram",
            "--state",
            "--gpu",
            "--json",
            "--tuned",
            "--tune-file",
        ],
    ),
    (
        "bench",
        &[
            "--model",
            "--ids-file",
            "--force-ids",
            "--gate-list",
            "--gate-warm",
            "--ctx",
            "--max-new",
            "--ram",
            "--state",
            "--gpu",
            "--json",
            "--tuned",
            "--tune-file",
        ],
    ),
    (
        "tune",
        &[
            "--model",
            "--ids-file",
            "--ctx",
            "--max-new",
            "--ram",
            "--state",
            "--gpu",
            "--tune-file",
            "--repeats",
            "--min-gain",
            "--try",
        ],
    ),
    (
        "serve",
        &[
            "--model",
            "--ctx",
            "--ram",
            "--state",
            "--gpu",
            "--tuned",
            "--tune-file",
        ],
    ),
];
