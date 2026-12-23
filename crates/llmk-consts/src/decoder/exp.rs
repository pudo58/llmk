pub mod attn {
    pub const DOT_LANES: usize = 8;
}

pub mod copy_plan {
    pub mod g1 {
        pub const HISTORY: usize = 16;
    }
}

pub mod ffn {
    pub const MOE_LAYER_MAX: usize = 128;

    /// Số ô expert trong khối kết quả router trên card: `[id; 8] [trọng số; 8] [trúng; 8]`.
    /// Model dùng `k` < 8 expert chỉ đọc `k` ô đầu (`exp::ffn::Routed`).
    pub const ROUTE_SLOTS: usize = 8;

    /// Số từ u32 của một khối kết quả router (ba nhóm `ROUTE_SLOTS` và một từ cuối).
    pub const ROUTE_WORDS: usize = 25;

    /// Đo trên RTX 4060 (mục 10): 0 → 18,4 lần chép và 20,9 expert trượt/token;
    /// 16 → 3,8 lần chép và 19,4 expert trượt/token.
    pub const ADMIT_DEFAULT: u64 = 16;

    pub const GROUP_LEGACY: usize = 3;

    pub const GROUP_SKIP: usize = 4;

    /// Byte trọng số mỗi task. Đủ lớn để chi phí lượng tử hoá activation mỗi task không đáng kể.
    pub const TASK_BYTES: usize = 96 * 1024;

    /// Prefill nạp thẳng vào cache card expert của chừng này lớp kế tiếp, chạy chồng lên lớp đang
    /// tính.
    pub const AHEAD_LAYERS: usize = 2;

    /// Số expert tối đa nạp sẵn vào ô trống của card trong lúc gom PLE, khi card còn hơn
    /// `PREWARM_CAP_ABOVE` ô trống. RTX 5080 16 GB (7.071 ô, 4.000 token): không giới hạn
    /// 1.152 tok/s prefill, 512 → 1.491, 1.024 → 1.431, 2.048 → 1.221; ghi sổ quá nhiều expert
    /// làm chậm chính bước gom PLE.
    pub const PREWARM_MAX: usize = 512;

    /// Từ số ô trống này trở xuống thì nạp sẵn hết như cũ: card 8 GB (tối đa khoảng 2.800 ô)
    /// được đo +2,9% với cách đó, chưa đo giới hạn trên card nhỏ.
    pub const PREWARM_CAP_ABOVE: usize = 4096;
}

pub mod forward {
    /// D5: lô tới cỡ này tính lượt 1 của DeltaNet bằng GEMM (mỗi token giữ một hàng qkv 49 KiB
    /// trên card). Lô lớn hơn đi đường dense hoặc GEMV từng token như trước.
    pub const DELTA_PRE_MAX: usize = 64;

    /// VRAM tạm của một lô prefill ngoài residual: đo được 111 MiB ở 72 token, 192 MiB ở 1.372 token
    /// và 332 MiB ở 3.872 token, tức không quá mức này cộng thêm một lần residual.
    pub const PREFILL_TEMPS: u64 = 192 << 20;

    /// Bước 1: số token cuối lô prefill dùng để đếm tần suất expert (`LLMK_PREFILL_WARM`, mặc định
    /// `PREFILL_WARM_DEFAULT`). `0` tắt làm nóng cache card.
    pub const PREFILL_WARM_DEFAULT: usize = 128;

    /// PLE lớp 1 của lô gom song song chia thành chừng này đoạn: đoạn sau đang gom thì PLE của
    /// đoạn trước đã tính.
    pub const PLE_PARTS: usize = 4;
}

pub mod plan {
    /// Mặc định thật của `LLMK_GPU_HC_MMA` (registry `llmk-env` chỉ để hiển thị):
    /// - `0`: giữ FP32 (`q4gemmr`/`q6gemm8`);
    /// - `5`: HC up và `rank` hàng đầu HC down tách activation và trọng số FP16 hi+lo (3 MMA:
    ///   `W_hi·x_hi + W_hi·x_lo + W_lo·x_hi`, down chia K), `hc` hàng inject FP32;
    /// - `6`: đối chứng FP32 chỉ đổi thứ tự cộng cho cả HC up và toàn bộ `rank + hc` hàng HC down
    ///   (`q4gemm_sk`/`q6gemm_sk`, split-K liền đoạn + đổi cây reduce, không FP16/MMA);
    /// - `7`: như `6` nhưng chỉ HC up (down giữ `q4gemmr`/`q6gemm8`).
    /// - 8 như 6, giới hạn HC down ở 4 đoạn K.
    ///
    /// Mặc định `5` từ 15/12/2026: qua cổng KL v2 (dải nhiễu FP32, `docs/PREFILL_1000.md` vòng 9) và
    /// A/B docs_4000 có ghim +6,2% prefill (4/4 cặp). Giá trị khác 0 và 5–8 về mặc định.
    pub const HC_MMA_DEFAULT: u8 = 5;
}

pub mod state {
    /// Số vị trí mỗi khối của `k_lanes` (xem `attn::push_lanes`).
    pub const LANES: usize = 8;
}
