pub const MAGIC: &str = "llmk-tune 1";

/// Chỉ nhận tham số hiệu năng từ file đặt cạnh model.
pub const TUNABLE: &[&llmk_env::Var] = &{
    use llmk_env::*;
    [
        &THREADS,
        &LOAD_READ,
        &PAR_READ,
        &READ_GAP,
        &READ_RUN,
        &ROW_READ,
        &PREFILL_BATCH,
        &PREFILL_TAIL,
        &PREFILL_WARM,
        &PREFILL_GPU,
        &GPU_PLE_READ,
        &GPU_HC_MMA,
        &GPU_DENSE_WINDOW,
        &GPU_MOE_MMA_MIN,
        &GPU_EXPERT_CAP,
        &GPU_KV_STEP,
        &GPU_INSERT,
        &GPU_ADMIT,
        &GPU_G1,
        &GPU_G3,
        &GPU_G4,
        &GPU_FLOW,
        &VERIFY,
        &GPU_PIN_RAM,
        &GPU_PREFETCH_RING,
        &GPU_PREFETCH_MAX,
    ]
};

/// Cấu hình thử mặc định trên GPU. Mỗi mục khác mặc định đúng một biến.
pub const GPU_TRIALS: &[(&llmk_env::Var, &str)] = &[
    (&llmk_env::VERIFY, "14"),
    (&llmk_env::VERIFY, "0"),
    (&llmk_env::GPU_G3, "0"),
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

/// `tune --costs`: mỗi lượt nối ngắn đọc chừng này token đã biết rồi viết `COST_WRITE` token.
pub const COST_READ: usize = 24;

pub const COST_WRITE: u32 = 8;

/// Số lượt nối ngắn của một phiên, nhiều nhất và ít nhất.
pub const COST_ROUNDS: usize = 40;

pub const COST_ROUNDS_MIN: usize = 16;

/// Số lượt nối ngắn đầu không tính: cache expert còn đang đầy dần.
pub const COST_WARM: usize = 3;

/// Cỡ các lượt đọc của pha nhiều cỡ, tính bằng phần tư của `STEP_MAX`: bốn cỡ đi lô tiếp sức rồi bốn cỡ
/// đi lô lớn.
pub const COST_SIZES: [usize; 8] = [1, 2, 3, 4, 6, 8, 12, 16];

/// Số vòng của pha nhiều cỡ, nhiều nhất.
pub const COST_CYCLES: usize = 3;

/// Phiên thứ ba giữ lại chừng này cache expert: tử số và mẫu số.
pub const COST_CAP: (usize, usize) = (3, 4);

/// Nghỉ sau lượt đọc prompt, dài hơn `SETTLE_IDLE`, để `serve` ghim RAM trước các lượt đo.
pub const COST_SETTLE: std::time::Duration = std::time::Duration::from_secs(1);

/// Sau `quit`, đợi tiến trình con tự thoát tối đa chừng này rồi mới buộc dừng.
pub const COST_QUIT: std::time::Duration = std::time::Duration::from_secs(20);

/// `tune --costs` cần prompt dài ít nhất chừng này token: một phần ba đầu làm prompt, phần còn lại nối dần.
pub const COST_PROMPT_MIN: usize = 64;
