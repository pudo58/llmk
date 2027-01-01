pub mod attn {
    /// Số hàng CPU chọn khối mỗi lần khi đọc theo lô, trước khi giao các hàng đó cho card.
    pub const PICK_ROWS: usize = 512;

    pub const DOT_LANES: usize = 8;
}

pub mod copy_plan {
    pub mod g1 {
        pub const HISTORY: usize = 16;

        /// Expert được đoán là sẽ dùng chỉ cần hai lần trượt trong chừng này token.
        pub const LIKELY_WINDOW: u64 = 32;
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

    /// gpt-oss (`ffn/heat.rs`): điểm của expert giảm một nửa sau chừng này token, và expert trượt phải nóng gấp chừng
    /// này lần expert nguội nhất trên card mới được thay nó. Mô phỏng trên router thật của 120b: 16,6 lần đọc SSD
    /// mỗi token, so với 22,6 khi card không giữ gì.
    pub const HEAT_HALF: f32 = 32.0;
    pub const HEAT_GAIN: f32 = 2.0;

    /// Lô ngắn hơn chừng này token thì CPU gánh expert nguội (`ffn/cold_host.rs`). Lô dài hơn chép trước expert của các
    /// lớp sau, và expert nào cũng có nhiều token dùng.
    pub const COLD_LOT: usize = 1024;

    /// Số lượt nhân một expert với một token trên CPU (activation 16 bit) tốn bằng một lần chép expert lên card. Đo trên
    /// i5-13400F và PCIe 4.0 x8: 1 nhanh hơn 2 từ 340 token trở lên, ngang nhau khi ngắn hơn.
    pub const COLD_PER_COPY: usize = 1;

    /// Đọc sớm expert đoán cho từng lớp sau (`ffn/foresee.rs`): điểm router phải hơn expert đầu tiên không được
    /// chọn chừng này. Trên 120b, ngưỡng 0,2 đoán trúng khoảng một nửa số expert phải đọc mà hầu như không đọc
    /// thừa; đọc thừa thì tranh SSD với expert đang cần.
    pub const SOON_GAPS: [f32; 2] = [0.1, 0.2];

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

    /// Tiếp sức nghỉ bao lâu sau khi CPU không kịp trả lời card (`exp/forward/relay/pause.rs`).
    pub mod pause {
        /// Token đường thường dưới mức này là trôi chảy. Bình thường mất 15–60 ms; card bỏ cuộc khi một
        /// lớp phải đợi hơn 1 giây.
        pub const SMOOTH_MS: u64 = 300;

        /// Số token trôi chảy liên tiếp phải thấy trước khi tiếp sức lại, khoảng 2 giây.
        pub const SMOOTH_TOKENS: u32 = 64;

        /// Nghẽn lại trước khi được bỏ qua thì số trên gấp đôi, tối đa chừng này lần.
        pub const DOUBLINGS: u32 = 6;

        /// Lần nghẽn phải nạp lại nhiều token thì đợi ít nhất một phần chừng này của số đó.
        pub const REREAD_SHARE: usize = 16;

        /// Tiếp sức yên ổn chừng này token thì quên các lần nghẽn cũ.
        pub const CALM: u32 = 4096;
    }
}

pub mod habit {
    /// Đầu file `MODEL.llmk-habit`.
    pub const MAGIC: &[u8] = b"LLMKHAB1";

    /// Số loại câu hỏi được nhớ, mỗi loại 20 KB với model 40 lớp 256 expert.
    pub const NOTES: usize = 64;

    /// Số note giống nhất cùng góp ý cho một câu hỏi.
    pub const NEAR: usize = 3;

    /// Note kém note giống nhất 0,05 thì chỉ còn khoảng một phần ba sức nặng.
    pub const SHARP: f32 = 20.0;

    /// Phần của chính câu hỏi trong thứ tự làm nóng là `1 - TRUST * độ giống`, không dưới `OWN_MIN`. Mô
    /// phỏng trên 24 câu trả lời thật với 12 note: câu cùng chủ đề giống nhau 0,36 tới 0,8, thường 0,54; câu
    /// khác chủ đề thường 0,24, cao nhất 0,35. Ít note hơn thì mọi điểm đều thấp hơn.
    pub const TRUST: f32 = 1.7;
    pub const OWN_MIN: f32 = 0.15;

    /// Lúc rảnh thì từ mức này, và khi câu hỏi đã có chừng này token, mới chép sẵn expert. Vài chữ đầu của câu
    /// nào cũng giống các câu chào hỏi.
    pub const SURE: f32 = 0.42;
    pub const GUESS_MIN: usize = 8;

    /// Câu hỏi và câu trả lời cùng giống hơn mức này thì gộp vào note cũ thay vì thêm note mới. Đo như
    /// trên: hai câu trả lời cùng chủ đề giống nhau 0,79 tới 0,91, khác chủ đề cao nhất 0,80.
    pub const SAME_ASK: f32 = 0.42;
    pub const SAME_ANSWER: f32 = 0.85;

    /// Câu trả lời ngắn hơn chừng này token không đủ để học.
    pub const ANSWER_MIN: u32 = 64;

    /// Phần còn lại của dấu vết sau mỗi token: 64 token trước còn hơn một phần ba.
    pub const FADE: f32 = 1.0 - 1.0 / 64.0;

    /// Phần dành cho expert vừa dùng, trong số không phải của chính câu hỏi, và độ mờ của chúng.
    pub const LATELY: f32 = 0.1;
    pub const FADE_SLOW: f32 = 1.0 - 1.0 / 256.0;
}

pub mod long {
    /// Chuỗi dài hơn mức này thì K/V giữ 8 bit trong RAM, card chỉ giữ phần đang dùng (`exp/long.rs`).
    pub const LONG_MIN: usize = 16_384;

    /// Số hàng mỗi khối bộ nhớ của `Rows`.
    pub const BLOCK: usize = 1024;

    /// Một hàng K/V 8 bit: K rồi V, mỗi thứ hai head 256.
    pub const KV_ROW: usize = 1024;
    pub const KV_HEADS: usize = 4;

    /// Số khoá xếp cạnh nhau, và số byte của một nhóm.
    pub const LANE: usize = 8;
    pub const LANE_BYTES: usize = LANE * 128;

    /// Số nhóm khoá quét một lượt cho cả nhóm hàng, vừa cache L2; và số hàng mỗi nhóm.
    pub const TILE: usize = 128;
    pub const TOGETHER: usize = 16;

    /// Lấy mẫu một trên chừng này nhóm khoá để đoán ngưỡng điểm, và lấy dư chừng này lần.
    pub const SAMPLE: usize = 16;

    /// Lấy mẫu chừng này nhóm là đủ, nên chuỗi càng dài càng lấy thưa.
    pub const PROBE: usize = 256;

    /// Lô từ chừng này hàng trở lên thì card chấm điểm khối.
    pub const CARD_ROWS: usize = 64;
    pub const SLACK: usize = 2;

    /// Mỗi lớp giữ trên card chừng này hàng K/V: vòng cho token vừa viết, rồi phần chép lên khi cần.
    pub const RING: usize = 512;
    pub const POOL: usize = RING + 8192;

    /// Vị trí cuối mà header của lõi attention chấp nhận, khi danh sách là ô thay vì vị trí.
    pub const LAST_SLOT: usize = POOL - 1;

    /// Vị trí không có trên card.
    pub const NONE: u16 = u16::MAX;

    /// Hàng nhiều nhất một token cần chép lên: 2.048 vị trí được chọn, khối cuối chưa đủ, và hàng của token
    /// trước.
    pub const FILL: usize = 2052;
}

pub mod state {
    /// Số vị trí mỗi khối của `k_lanes` (xem `attn::push_lanes`).
    pub const LANES: usize = 8;
}
