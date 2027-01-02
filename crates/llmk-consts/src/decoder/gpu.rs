pub mod drv {
    /// Expert MXFP4 theo lô (`drv/moe/fp4.rs`).
    pub mod fp4 {
        /// Số token mỗi mẻ GEMM.
        pub const TILE: usize = 512;

        /// Tới chừng này token thì nhân thẳng từng token rẻ hơn giải cả expert ra FP16.
        pub const FEW: usize = 6;
    }

    pub mod relay {
        /// Kiểu tiếp sức chỉ chạy với `hidden` này: một khối 512 luồng, mỗi luồng 4 f32.
        pub const RELAY_HIDDEN: usize = 2048;

        /// Mốc byte trong ô hộp thư của một lớp: chiều card ghi `[cờ | hàng router | x]`, rồi chiều
        /// host ghi `[cờ | trễ | y]`. Khớp với `gen_host.py`.
        pub const OUT_ROW: usize = 64;
        pub const OUT_X: usize = OUT_ROW + super::flow::ROUTE_ROW * 4;
        pub const IN: usize = OUT_X + RELAY_HIDDEN * 4;
        pub const IN_LATE: usize = IN + 4;
        pub const IN_Y: usize = IN + 64;
        pub const STRIDE: usize = (IN_Y + RELAY_HIDDEN * 4).next_multiple_of(4096);

        /// Ô trên card: `[seq, trễ]` 16 byte, rồi `[vị trí | header mọi vị trí | bảng RoPE]` của từng
        /// token trong lượt, nhiều nhất `CELL_ROWS`.
        pub const CELL_HEAD: usize = 16;
        pub const CELL_ROW: usize = 32 + 256 * 4;
        pub const CELL_ROWS: usize = crate::decoder::decode::VERIFY_MAX + 1;

        /// Ô chọn khối của một lớp attention sparse: chiều card ghi `[cờ | khoá, query indexer]`, rồi
        /// chiều host ghi `[cờ | trễ | header và vị trí]`. Khớp với `gen_host.py`.
        pub const PICK_WORDS: usize = 640;
        pub const PICK_OUT: usize = 64;
        pub const PICK_IN: usize = PICK_OUT + PICK_WORDS * 4;
        pub const PICK_IN_META: usize = PICK_IN + 64;
        /// Từ tối đa của header (4) và vị trí được chọn (2.048 và đuôi chưa đủ khối).
        pub const PICK_META: usize = 2056;
        pub const PICK_STRIDE: usize = (PICK_IN_META + PICK_META * 4).next_multiple_of(4096);

        /// Số lần kernel đọc cờ của host trước khi bỏ cuộc: khoảng 1–1,5 giây qua PCIe. Windows
        /// dừng driver khi card không nhường được trong 2 giây.
        pub const RELAY_SPINS: u32 = 1_500_000;

        /// Từ lớp này của token kế, ô bảng của expert mới chép mới được ghi: tới đó DMA đã xong,
        /// nên card không phải đợi nó.
        pub const PUBLISH_LAYER: usize = 10;
    }

    pub mod lot {
        /// f32 tạm mỗi token của DeltaNet: `[ba 64 | g, beta 64 | qkv 12.288 | o 4.096]`.
        pub const DELTA_WORK: usize = 64 + 64 + 12_288 + 4_096;
        /// f32 tạm mỗi token của attention, theo thứ tự trong `lot_attn`: q kèm cổng, k, v, khoá và
        /// query indexer, bản gửi CPU, `[K | V]` mới, q, đầu ra, danh sách vị trí.
        pub const ATTN_WORK: usize = 8_192
            + 512
            + 512
            + 128
            + 512
            + super::relay::PICK_WORDS
            + 1_024
            + 4_096
            + 4_096
            + super::relay::PICK_META;
    }

    pub mod flow {
        /// Từ `u32` mỗi hàng router của token chạy liền (25 từ dùng, căn 128 byte).
        pub const ROUTE_ROW: usize = 32;
    }

    pub mod mem {
        /// Số luồng riêng chép expert chưa ghim vào vòng bộ đệm lúc prefill có mốc DMA cố định,
        /// và số luồng của pool chép trước.
        pub const STAGE_THREADS: usize = 4;

        /// Trong lô prefill, lệnh chép lên từ chừng này byte đi qua vòng khối ghim `Bulk`.
        pub const BULK_MIN: usize = 1 << 10;
        pub const BULK_BLOCK: usize = 8 << 20;
        pub const BULK_BLOCKS: usize = 6;

        /// Luồng chép phụ, nguồn đã ghim: cứ chừng này byte ghi một event, và tối đa chừng này cụm nằm
        /// chờ trên stream.
        pub const PINNED_GROUP_BYTES: usize = 16 << 20;
        pub const PINNED_GROUPS: usize = 4;

        /// Byte tối đa của một lệnh chép gộp nhiều expert liền nhau. Lệnh chép nhỏ của kernel phải
        /// xếp sau tối đa vài lệnh này trên bộ chép PCIe.
        pub const MERGE_BYTES: usize = 8 << 20;

        /// `LLMK_DETERMINISTIC`: VRAM chừa ngoài ngân sách mặc định cho màn hình, driver và ứng
        /// dụng khác.
        pub const BUDGET_HEADROOM: u64 = 5 << 28;

        /// Phần ngân sách không báo là trống: cache expert dừng trước nó, để vùng tạm nhỏ và KV
        /// cấp giữa lô không phải đẩy expert. Ở đường thường, độ dư của driver giữ vai này.
        pub const BUDGET_SLACK: usize = 256 << 20;

        /// Ngân sách mặc định làm tròn xuống bội này.
        pub const BUDGET_STEP: u64 = 128 << 20;

        /// Trang VRAM của driver: vùng lớn chiếm nguyên trang.
        pub const BUDGET_PAGE: usize = 2 << 20;
    }

    pub mod attn {
        /// L12: số vị trí mỗi phần split-K của attention decode (mục tiêu).
        pub const ATTN_SPLIT_POS: usize = 64;

        /// L12: số phần split-K tối đa.
        pub const ATTN_SPLIT_MAX: usize = 8;

        /// Số vị trí tối đa mà lõi attention đọc được khi không chọn khối.
        pub const DENSE_MAX: usize = ATTN_SPLIT_MAX * super::super::ATTN_MAX_POS;

        /// Nấc nới K/V nhỏ nhất, tính bằng vị trí. Model không có cache expert luôn dùng nấc này.
        pub const KV_STEP_MIN: usize = 256;

        /// Nấc nới K/V lớn nhất.
        pub const KV_STEP_MAX: usize = 4096;

        /// `2R/c` của công thức nấc nới K/V (`drv::kv_step`), đơn vị byte nhân vị trí, với `R` là `KV_MOVE_MS`
        /// và `c` là `VRAM_BYTE_MS`.
        pub const KV_STEP_AREA: u64 = 333_000_000_000;

        /// `R`: một lần K/V đổi địa chỉ làm lượt đọc nối kế đó chậm thêm chừng này ms. Đo trên RTX 4060 với
        /// Qwen4, ngữ cảnh khoảng 10.000 token.
        pub const KV_MOVE_MS: f64 = 50.0;

        /// `c`: mỗi byte VRAM lấy của cache expert làm mỗi token chậm thêm chừng này ms. Đo cùng chỗ với `R`.
        pub const VRAM_BYTE_MS: f64 = 3e-10;

        /// Cache expert nhỏ hơn chừng này ô thì giữ nấc nhỏ nhất. `c` đo với cache 1.664 tới 2.432 ô; cache
        /// nhỏ hơn nhiều thì mỗi ô đáng giá hơn, và nấc lớn có thể không vừa VRAM dù đã đẩy hết expert.
        pub const KV_STEP_CACHE: usize = 1024;
    }

    pub mod attn_full {
        /// Head q, head k/v mà các kernel `full_*` đóng sẵn. Số head khác dùng `span_*`.
        pub const FIXED: (usize, usize) = (32, 4);

        /// Các độ rộng head của `attn_full.ptx` và `attn_wide.ptx`, và số head q tối đa mỗi nhóm.
        pub const HEADS: [usize; 2] = [128, 64];
        pub const GROUP_MAX: usize = 8;

        /// Số token mỗi khối, số phần (warp) mỗi khối, và số f32 đứng trước các giá trị của một phần:
        /// `[max, tổng, đệm 2]`.
        /// Nhóm ít head thì một khối `span_*` nhận nhiều token hơn (`FullShape::tile`).
        pub const TILE: usize = 4;
        pub const WARPS: usize = 8;
        pub const PART_HEAD: usize = 4;

        /// Lúc viết: cứ chừng này vị trí thêm một khối, tối đa `SPLIT_MAX`.
        pub const SPLIT_POS: usize = 256;
        pub const SPLIT_MAX: usize = 8;

        /// Từ chừng này token thì dùng `wide_part`, mỗi khối `WIDE_ROWS` hàng q.
        pub const WIDE_MIN: usize = 32;
        pub const WIDE_ROWS: usize = 128;
    }

    pub mod long {
        /// K rồi V của một vị trí trên card, f32.
        pub const KV_BYTES: usize = 4096;

        /// Số hàng mỗi hộp khi đưa cả lớp lên vùng tạm, và nấc lớn dần của vùng tạm.
        pub const LOAD_ROWS: usize = 4096;
        pub const STAGE_STEP: usize = 32 << 10;

        /// `pick_scan`: số query mỗi khối luồng, số nhóm 8 khoá mỗi khối luồng, và số query mỗi phần.
        pub const SCAN_TILE: usize = 128;
        pub const SCAN_LANES: usize = 512;
        pub const SCAN_PART: usize = 2048;

        /// Số khối đạt ngưỡng mà danh sách của một `SCAN_TILE` query chứa được, trung bình mỗi query. Ngưỡng
        /// được đoán để có khoảng 1.024.
        pub const SCAN_HITS: usize = 1536;

        /// Số nhóm query mỗi phần, và số khối mỗi danh sách chứa được, 8 byte mỗi khối.
        pub const TILES: usize = SCAN_PART / SCAN_TILE;
        pub const TILE_HITS: usize = SCAN_TILE * SCAN_HITS;

        /// Vùng kết quả một phần: số khối đạt ngưỡng của từng nhóm, rồi các danh sách.
        pub const COUNTS: usize = (TILES * 4).next_multiple_of(256);
        pub const HITS_BYTES: usize = COUNTS + TILES * TILE_HITS * 8;

        /// Vùng query một phần: 512 byte mỗi query, rồi 32 byte số bù, ngưỡng và số khối.
        pub const ROW_BYTES: usize = 512;
        pub const INFO_BYTES: usize = 32;
        pub const QUERY_BYTES: usize = SCAN_PART * (ROW_BYTES + INFO_BYTES);
    }

    pub mod dense {
        /// Hệ số hoàn nguyên phần thấp đã nhân `2^11 = 2048` khi tách FP16 hi+lo
        /// (Ootomo & Yokota 2022, IJHPCA, eq. 3; tiếp nối sơ đồ tách Dekker 1971 / Ozaki 2012).
        pub const SPLIT_LO_ALPHA: f32 = 1.0 / 2048.0;

        pub const QKVZ_W: usize = 12288 * 2048 * 2;

        pub const PROJ_W: usize = 2048 * 4096 * 2;

        /// Số hàng mỗi khối của `int_rows`, `int_mat`, `int_swiglu` (`BAND` trong `gen_proj_int.py`).
        pub const INT_BAND: u32 = 8;

        /// Số vị trí tối đa của một đoạn để `part_rows8` giữ điểm số trong bộ nhớ chia sẻ
        /// (`CAP` trong `gen_attn.py`).
        pub const GROUP_CAP: usize = 1024;

        /// Số vị trí tối đa của một đoạn để `part_rows8_fast` dùng bộ nhớ chia sẻ nhỏ (`gen_attn_fast.py`).
        pub const GROUP_FAST_CAP: usize = 320;
    }

    pub mod graph {
        /// Trần số Graph mỗi device.
        pub const GRAPH_CAP: usize = 256;

        /// Đoạn băng ghi ngắn hơn chừng này lệnh thì chạy từng lệnh, không dựng Graph.
        pub const TAPE_MIN: usize = 3;

        /// Trần tổng số lệnh trong các Graph đang giữ. Driver giữ VRAM cho từng Graph tới khi nó bị huỷ, đo
        /// trên RTX 4060 với Windows là khoảng 8,6 KB mỗi lệnh, nên trần này là khoảng 140 MiB. Lúc viết
        /// ổn định một token dùng chừng 20 Graph, 1.000 tới 1.500 lệnh.
        pub const GRAPH_OPS: usize = 16_384;

        /// Graph vừa phát trong chừng này lần giao băng thì không bị huỷ để nhường chỗ cho Graph mới.
        pub const GRAPH_FRESH: u64 = 64;
    }

    pub mod hc {
        /// Bước 8: số token mỗi khối của `hc_batch` (buffer tạm ~17 MB với HC 4 × 2048).
        pub const HC_BATCH_TILE: usize = 256;

        /// Số đoạn split-K cho HC down (`256×8192`) khi lưới M×N nhỏ (16 CTA → 128 CTA trên 24 SM).
        pub const HC_DOWN_SPLITK: usize = 8;
    }

    pub mod moe {
        /// Bước A2: số token mỗi khối của `moe_route_batch` (buffer tạm ~3 MB với shared 512).
        pub const ROUTE_BATCH_TILE: usize = 256;

        /// Số token mỗi khối của `ffn_lot`.
        pub const FFN_TILE: usize = 512;

        /// Số cặp tối đa mỗi lần xếp của `moe_cold`: vùng tạm khoảng 7 MiB với intermediate 512 và
        /// hidden 2048. Lô 4K văn bản thường có trung bình khoảng 420 cặp mỗi lớp.
        pub const COLD_CHUNK: usize = 512;
    }

    pub mod plain {
        /// Chỗ `mixed` trong `hcb` (số f32) của HC một luồng: `inject` ở `hcb[0]`, `mixed`
        /// căn 16 byte.
        pub const MIXED_AT: usize = 4;

        /// Số cột tối đa của `plain_step`.
        pub const STEP_MAX: usize = 8192;
    }

    pub mod moe_group {
        /// Vùng metadata đầu `batch_tmp`: token và trọng số router của mọi expert nóng trong lớp.
        pub const META_BYTES: usize = 1 << 20;

        /// Cỡ duy nhất đang hỗ trợ (Qwen4-35B-A3B): `hidden`, `intermediate` của expert.
        pub const SHAPE: (usize, usize) = (2048, 512);
    }

    pub const BLOCK: u32 = 128;

    pub const WARP: u32 = 32;

    pub const COPY_SLOTS: usize = 16;

    /// Dung lượng vùng đệm của `htod_bytes` và bước căn mỗi nguồn trong vùng.
    pub const UPLOAD_ARENA: usize = 8 << 20;

    pub const UPLOAD_ALIGN: usize = 256;

    pub const DEQUANT_BLOCK: u32 = 256;

    pub const VEC: u32 = 256;

    pub const CUDA_OOM: i32 = 2;

    /// Số vector mỗi khối của `q4gemmr`/`q6gemm8` (`gen_gemv.py`).
    pub const MULTI_TILE: u32 = 8;

    /// Số hàng mỗi warp của `q4gemmr`.
    pub const GEMM_R_ROWS: u32 = 4;
}

pub mod kernel;

pub mod rt {
    pub mod arena {
        /// Khối lớn nhất. `used` là `u64` nên không vượt 64.
        pub const MAX_BLOCK: usize = 32;
    }

    pub mod ple {
        /// Số ca `exp` khó tối đa mỗi kernel PLE; mỗi đoạn 2.000 token thường có vài trăm ca.
        pub const HARD_CAP: usize = 1 << 18;
    }

    pub const SSM_BUDGET: u64 = 64 * 1024 * 1024;

    /// Số nạn nhân LRU xếp sẵn mỗi lần quét cache expert: khoảng một lớp của lượt nạp trước.
    pub const VICTIM_QUEUE: usize = 256;

    /// `LLMK_GPU_PIN_RAM=auto`: ghim tối đa `1 / PIN_AUTO_SHARE` RAM vật lý của máy, phần còn lại
    /// Windows vẫn đẩy ra đĩa được khi ứng dụng khác cần.
    pub const PIN_AUTO_SHARE: u64 = 2;

    /// `LLMK_GPU_PIN_RAM=auto`: RAM trống dưới mức này lúc nạp xong thì không ghim gì.
    pub const PIN_AUTO_MIN_FREE: u64 = 2 << 30;

    /// Như trên, khi llmk nhường RAM được (`decoder/share/ram.rs`): thiếu thì bỏ ghim dần. Còn phải đủ cho lần
    /// cấp thử 1 GiB ở cuối.
    pub const PIN_SHARED_MIN_FREE: u64 = 1280 << 20;

    /// Vùng tạm từ cỡ này trở lên đủ chỗ cho ít nhất một expert của model thử (1,9 MiB).
    pub const REGROW_BYTES: usize = 1 << 20;

    /// L16: kích thước bảng expert trên card.
    pub const ETAB_LAYERS: usize = 64;

    pub const ETAB_EXPERTS: usize = 256;

    /// Đầu decode: VRAM chừa thêm cho vùng làm việc của prefill (scratch, KV) và driver khi
    /// chốt sức chứa cache card, để decode không chạm sàn VRAM.
    pub const DECODE_WORK: u64 = 512 * 1024 * 1024;

    /// Sức chứa cache card khi decode làm tròn xuống bội này: dao động nhỏ của VRAM trống lúc
    /// nạp không đổi số ô.
    pub const DECODE_CAP_STEP: usize = 32;
}

/// Kiến trúc thấp nhất chạy được PTX của llmk (`.target sm_80`, Ampere).
pub const MIN_ARCH: u32 = 80;

/// Bản phác 2 bit của LM head, xem `gpu/gen_sketch.py`.
/// Các ma trận cùng đọc một vector `x`, xếp theo thứ tự nối. Cạnh nhau, cùng dạng và cùng số cột thì nằm liền
/// trong VRAM, để `GemvOps::launch_joined` nhân chúng như một ma trận.
pub const TOGETHER: [&[&str]; 2] = [
    &["attn_q.weight", "attn_k.weight", "attn_v.weight"],
    &["ffn_gate.weight", "ffn_up.weight"],
];

/// Chia lớp của model FFN thường giữa card và CPU.
pub mod split {
    /// VRAM chừa cho vùng tạm của lô prefill và trọng số đang giải.
    pub const WORK: u64 = 768 << 20;

    /// Số vị trí K/V tính sẵn cho mỗi lớp trên card. Dài hơn thì các lớp cuối nhường chỗ.
    pub const KV_ROWS: u64 = 4096;

    /// Lô ít token hơn thì lớp ở RAM tính trên CPU: chép cả lớp lên card không đáng.
    pub const LOT_MIN: usize = 16;

    /// Lúc viết, FFN chỉ lên card thêm khi sau đó còn trống chừng này ngoài `RESERVE`, để K/V dài ra.
    pub const GROW_SPARE: u64 = 256 << 20;
}

pub mod sketch {
    /// Số cột đóng sẵn trong `sketch.ptx`. Số cột khác (bội số của 256, tới `COLS_MAX`) dùng `sketch_any.ptx`.
    pub const COLS: usize = 2048;
    pub const COLS_MAX: usize = 8192;

    /// Model không có expert: dựng bản phác xong phải còn trống chừng này VRAM cho K/V.
    pub const DENSE_SPARE: u64 = 1 << 30;

    /// Số hàng một khối `sketch_scan` chấm.
    pub const BLOCK: usize = 256;

    /// Trọng số nhỏ lớn dần gấp đôi quanh ngưỡng `CUT` × căn trung bình bình phương của hàng.
    pub const CUT: f32 = 0.982;

    /// Giá trị một cột là `scale * (±1 ± LOW)`.
    pub const LOW: f32 = 0.538_461_57;

    /// Cận trên của điểm thật = điểm thô cộng chừng này độ lệch chuẩn. Đo trên 18 triệu điểm:
    /// lệch lớn nhất theo chiều này là 7,9; của token được chọn là 1,9.
    pub const SIGMAS: f32 = 10.0;

    /// `top_k` lớn nhất card tự lọc. Lớn hơn thì tải cả logits về.
    pub const TOP_MAX: usize = 256;

    /// Số token tối đa của danh sách `sketch_lead`, trùng `LIST` trong `gen_sketch.py`.
    pub const LIST: usize = 1024;

    /// Đầu danh sách 16 byte (ô đếm), rồi mỗi token 8 byte `[điểm, hàng]`.
    pub const LIST_BYTES: usize = 16 + LIST * 8;

    /// Dưới số slot expert này thì VRAM để cho expert, không dựng bản phác.
    pub const MIN_SLOTS: usize = 1024;
}

/// Chừa chỗ cho buffer kích hoạt và allocator của driver.
pub const RESERVE: u64 = 64 * 1024 * 1024;

/// Trên Windows mỗi tiến trình có một hạn mức VRAM, và `cuMemGetInfo` báo phần còn lại của hạn mức đó. Hạn mức
/// co lại khi ứng dụng khác dùng thêm VRAM (RTX 4060 với trình duyệt và vài cửa sổ: lên xuống cỡ 200 MiB). Tiến
/// trình vượt hạn mức thì bị chuyển bớt vùng nhớ trên card sang RAM mà không có lỗi nào, và kernel đọc vùng đó
/// chậm đi 10–40 lần. llmk coi chừng này byte cuối của hạn mức là không có.
pub const WDDM_SPARE: u64 = 256 << 20;

/// L11: số vị trí tối đa của kernel `attn_dec` (mảng điểm trong shared memory).
pub const ATTN_MAX_POS: usize = 2048;

/// R11: tổng hàng padded tối đa của một nhóm.
pub const GROUP_ROWS: usize = 640;

/// R11: số expert tối đa của một nhóm (kernel `moe_group.ptx` nhận đúng ba bộ con trỏ).
pub const GROUP_MAX: usize = 3;

/// n_qk, n_v, channels, conv_k, qkv_rows, proj_rows cho kernel DeltaNet theo cửa sổ.
pub const DENSE_DELTA_SHAPE: (usize, usize, usize, usize, usize, usize) =
    (16, 32, 8192, 4, 12288, 2048);

/// Cặp tensor tách rời (`qwen35moe`) ghim thành một ma trận trên card: hàng của tensor sau
/// nối sau tensor đầu, như `attn_qkv_gate` và `ssm_beta_alpha` của `qwen4exp`.
pub const JOIN_SUFFIXES: [(&str, &str); 2] = [
    ("attn_qkv.weight", "attn_gate.weight"),
    ("ssm_beta.weight", "ssm_alpha.weight"),
];
