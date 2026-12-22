pub const MAGIC: &str = "llmk-tune 1";

/// Cấu hình thử mặc định trên GPU. Mỗi mục là một biến đang mặc định tắt.
pub const GPU_TRIALS: &[(&llmk_env::Var, &str)] = &[
    (&llmk_env::VERIFY, "14"),
    (&llmk_env::GPU_G3, "3"),
    (&llmk_env::GPU_G4, "1"),
];

/// Cấu hình thử không được làm prefill chậm hơn mặc định quá mức này (tỉ số trung vị).
pub const PREFILL_FLOOR: f64 = 0.9;

/// Biến làm lệch phép đo hoặc ghi file của người dùng: bỏ khỏi tiến trình con.
pub const QUIET: &[&llmk_env::Var] = &[
    &llmk_env::PROFILE,
    &llmk_env::TIMING,
    &llmk_env::PLAN,
    &llmk_env::LOGITS_DUMP,
    &llmk_env::GPU_KERNEL_PROFILE,
    &llmk_env::GPU_MEM,
];

/// Chính sách expert cố định cho lượt kiểm ID: mọi expert routed tính trên CPU, nên hai lượt
/// chạy cùng cấu hình cho cùng ID và ID khác nhau là do cấu hình đang thử.
pub const FIXED: &[(&llmk_env::Var, &str)] = &[
    (&llmk_env::GPU_INSERT, "0"),
    (&llmk_env::PREFILL_GPU, "0"),
    (&llmk_env::PREFILL_WARM, "0"),
];
