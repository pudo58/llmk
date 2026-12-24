pub mod drv {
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
    }

    pub mod long {
        /// K rồi V của một vị trí trên card, f32.
        pub const KV_BYTES: usize = 4096;

        /// Số hàng mỗi hộp khi đưa cả lớp lên vùng tạm, và nấc lớn dần của vùng tạm.
        pub const LOAD_ROWS: usize = 4096;
        pub const STAGE_STEP: usize = 32 << 10;
    }

    pub mod dense {
        /// Hệ số hoàn nguyên phần thấp đã nhân `2^11 = 2048` khi tách FP16 hi+lo
        /// (Ootomo & Yokota 2022, IJHPCA, eq. 3; tiếp nối sơ đồ tách Dekker 1971 / Ozaki 2012).
        pub const SPLIT_LO_ALPHA: f32 = 1.0 / 2048.0;

        pub const QKVZ_W: usize = 12288 * 2048 * 2;

        pub const PROJ_W: usize = 2048 * 4096 * 2;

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

        /// Số cặp tối đa mỗi lần xếp của `moe_cold`: vùng tạm khoảng 7 MiB với intermediate 512 và
        /// hidden 2048. Lô 4K văn bản thường có trung bình khoảng 420 cặp mỗi lớp.
        pub const COLD_CHUNK: usize = 512;
    }

    pub mod plain {
        /// Chỗ `mixed` trong `hcb` (số f32) của HC một luồng: `inject` ở `hcb[0]`, `mixed`
        /// căn 16 byte.
        pub const MIXED_AT: usize = 4;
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

    /// Số vector mỗi khối của `q4gemm8`/`q6gemm8` (`gen_gemv2.py`).
    pub const MULTI_TILE: u32 = 8;

    /// Số hàng mỗi warp của `q4gemmr`.
    pub const GEMM_R_ROWS: u32 = 4;
}

pub mod kernel {
    use std::ffi::CStr;

    pub const K_GEMV: usize = 0;

    pub const K_DEQUANT: usize = 1;

    pub const K_Q4: usize = 2;

    pub const K_Q6: usize = 3;

    pub const K_SWIGLU: usize = 4;

    pub const K_MOE: usize = 5;

    pub const K_RMS: usize = 6;

    pub const K_SCALE: usize = 7;

    pub const K_MIX: usize = 8;

    pub const K_GDN: usize = 9;

    pub const K_DWCONV: usize = 10;

    pub const K_SILU: usize = 11;

    pub const K_L2: usize = 12;

    pub const K_Q4V2: usize = 13;

    pub const K_Q6V2: usize = 14;

    pub const K_Q4V2B: usize = 15;

    pub const K_Q6V2B: usize = 16;

    pub const K_GDN2: usize = 17;

    pub const K_COMBINE: usize = 18;

    pub const K_Q4V2SS: usize = 19;

    pub const K_Q6V2SS: usize = 20;

    pub const K_COMB_RMS: usize = 21;

    pub const K_ATTN_PREP: usize = 22;

    pub const K_ATTN_DEC: usize = 23;

    pub const K_ATTN_PART: usize = 24;

    pub const K_ATTN_MERGE: usize = 25;

    pub const K_MOE_ROUTE: usize = 26;

    pub const K_Q4M: usize = 27;

    pub const K_Q6M: usize = 28;

    pub const K_ATTN_GATHER: usize = 29;

    pub const K_HCB_RMS: usize = 30;

    pub const K_HCB_SS: usize = 31;

    pub const K_HCB_MIX: usize = 32;

    pub const K_HCB_COMB: usize = 33;

    pub const K_GEMV_ROWS: usize = 34;

    pub const K_MOE_ROUTE_B: usize = 35;

    pub const K_MOE_GAIN_B: usize = 36;

    pub const K_MMA_GATH: usize = 37;

    pub const K_MMA_GU: usize = 38;

    pub const K_MMA_DN: usize = 39;

    pub const K_CAST_ROWS: usize = 40;

    pub const K_DENSE: usize = 41;

    pub const K_DENSE_WIDE: usize = 42;

    pub const K_CONV_ROWS: usize = 43;

    pub const K_CONV_COMMIT: usize = 44;

    pub const K_RECUR: usize = 45;

    pub const K_RMS_GATE: usize = 46;

    pub const K_PREP_ROWS: usize = 47;

    pub const K_PART_ROWS: usize = 48;

    pub const K_MERGE_ROWS: usize = 49;

    pub const K_DELTA_FUSED: usize = 50;

    pub const K_GREEDY: usize = 51;

    /// D5: `moe_route` cho cả lô token, một block mỗi token (`route_n.ptx`).
    pub const K_MOE_ROUTE_N: usize = 52;

    /// PREFILL_1000 mục 2: `moe_mix` cho nhiều token một lần (`moe_seg.ptx`).
    pub const K_MOE_MIX_SEG: usize = 53;

    /// PREFILL_1000 mục 3: Q4_K nhiều vector, mỗi warp 4 hàng × 8 vector (`gen_gemv2.py`).
    pub const K_Q4R: usize = 54;

    /// PREFILL_1000 mục 4: attention prefill một block cho cả 8 head của một head KV (`gen_attn.py`).
    pub const K_PART_ROWS8: usize = 55;

    /// R11: kernel nhóm expert nóng (`moe_group.ptx`, sinh bởi `gen_moe_group.py`).
    pub const K_DEQUANT_GRP: usize = 56;

    pub const K_MMA_GATH_GRP: usize = 57;

    pub const K_MMA_GU_GRP: usize = 58;

    /// HC FP16 tách hi+lo (Ootomo & Yokota 2022 / Dekker-Ozaki) + split-K (`hc_split.ptx`).
    pub const K_DEQUANT_SPLIT: usize = 59;

    pub const K_CAST_ROWS_SPLIT: usize = 60;

    pub const K_MMA_PROJ_ACC: usize = 61;

    pub const K_MMA_PROJ_SPLITK: usize = 62;

    pub const K_MMA_SPLITK_REDUCE: usize = 63;

    /// Đối chứng FP32 chỉ đổi thứ tự cộng cho batched HC (`hc_reord.ptx`, chế độ 6/7/8).
    pub const K_Q4_SK: usize = 64;

    pub const K_Q6_SK: usize = 65;

    pub const K_TILE_F16: usize = 66;

    pub const K_TILE_F32: usize = 67;

    /// Họ kernel MMA projection dùng shared memory + `cp.async` + `ldmatrix` (`proj_tile.ptx`).
    pub const K_MMA_PROJ_T64: usize = 68;

    pub const K_MMA_PROJ_T128: usize = 69;

    pub const K_MMA_PROJ_ACC_T64: usize = 70;

    pub const K_MMA_PROJ_SPLITK_T64: usize = 71;

    /// Attention prefill nhanh trùng byte cho đoạn dài tối đa 320 (`attn_fast.ptx`).
    pub const K_PART_ROWS8_FAST: usize = 72;

    /// DeltaNet recurrence prefill nhanh trùng byte (`recur_fast.ptx`, sub-warp 4 luồng × 2 kênh
    /// giữ K trong thanh ghi, 32 kênh/CTA, lưới 128 × 64 luồng, `cp.async` 3 tầng × 4 token).
    pub const K_RECUR_FAST: usize = 73;

    /// K12d: giải lượng tử Q4_K/Q6_K vector hoá + họ MMA MoE chia khối trùng byte (`moe_fast.ptx`).
    pub const K_DEQUANT_FAST: usize = 74;

    pub const K_DEQUANT_GRP_FAST: usize = 75;

    pub const K_MMA_GU_T32: usize = 76;

    pub const K_MMA_GU_T64: usize = 77;

    pub const K_MMA_GU_GRP_T32: usize = 78;

    pub const K_MMA_GU_GRP_T64: usize = 79;

    pub const K_MMA_DN_T32: usize = 80;

    pub const K_MMA_DN_T64: usize = 81;

    /// PLE lớp 1 theo lô trên card (`ple.ptx`): cổng, norm, conv + SiLU, vá ca khó.
    pub const K_PLE_GATE: usize = 82;

    pub const K_PLE_NORM: usize = 83;

    pub const K_PLE_CONV: usize = 84;

    pub const K_PLE_FIX: usize = 85;

    /// DeltaNet cổng silu của model một luồng (`plain.ptx`): epilogue prefill, decode một token.
    pub const K_RMS_GATE_SILU: usize = 86;

    pub const K_GDN2_SILU: usize = 87;

    /// GEMV đọc thẳng Q8_0 (`q8.ptx`, sinh bởi `gen_q8.py`): trùng bit với bản F16 giải khi ghim.
    pub const K_Q8GEMV: usize = 88;

    pub const K_Q8GEMV_ROWS: usize = 89;

    pub const K_Q8_TILE: usize = 90;

    /// Giải Q8_0 ra f16 `[rows, cols]` cho đường prefill cần f16.
    pub const K_Q8DEQ: usize = 91;

    /// Cổng DeltaNet và gain HC trên card (`flow.ptx`).
    pub const K_FLOW_GATE: usize = 92;
    /// `q4gemm2`/`q6gemm2`: như `q4gemm8`/`q6gemm8` với khối 2 vector, cho lô 1–2 vector.
    pub const K_Q4M2: usize = 93;
    pub const K_Q6M2: usize = 94;

    /// Chép RAM ghim lên card bằng stream tính (`host.ptx`).
    pub const K_HOST_COPY: usize = 95;
    /// Hộp thư giữa card và CPU trong một token decode.
    pub const K_RELAY_OUT: usize = 96;
    pub const K_RELAY_IN: usize = 97;
    /// K/V mới vào đúng hàng và về host; gửi khoá indexer cho CPU; nhận vị trí CPU đã chọn.
    pub const K_KV_PUT: usize = 98;
    pub const K_PICK_OUT: usize = 99;
    pub const K_PICK_IN: usize = 100;

    /// Chọn token qua bản phác LM head (`sketch.ptx`).
    pub const K_SKETCH_SCAN: usize = 101;
    pub const K_SKETCH_SEED: usize = 102;
    pub const K_SKETCH_EXACT: usize = 103;

    /// Nhóm token đứng đầu qua bản phác (`sketch.ptx`).
    pub const K_SKETCH_SEEDS: usize = 104;
    pub const K_SKETCH_RANK: usize = 105;
    pub const K_SKETCH_LEAD: usize = 106;

    /// Bung hàng K/V 8 bit (`long.ptx`).
    pub const K_KV_FILL: usize = 107;

    pub const KERNEL_NAMES: [&CStr; 108] = [
        c"gemv",
        c"dequant",
        c"q4gemv",
        c"q6gemv",
        c"swiglu",
        c"moe_mix",
        c"rms_rows",
        c"scale_silu",
        c"mix_sig",
        c"gdn",
        c"dwconv",
        c"silu_vec",
        c"l2_heads",
        c"q4gemv2",
        c"q6gemv2",
        c"q4gemv2b",
        c"q6gemv2b",
        c"gdn2",
        c"hc_combine",
        c"q4gemv2ss",
        c"q6gemv2ss",
        c"comb_rms",
        c"attn_prep",
        c"attn_dec",
        c"attn_part",
        c"attn_merge",
        c"moe_route",
        c"q4gemm8",
        c"q6gemm8",
        c"attn_gather",
        c"hcb_rms",
        c"hcb_ss",
        c"hcb_mix",
        c"hcb_comb",
        c"gemv_rows",
        c"moe_route_b",
        c"moe_gain_b",
        c"mma_gath",
        c"mma_gu",
        c"mma_dn",
        c"cast_rows",
        c"mma_proj",
        c"mma_proj_wide",
        c"conv_rows",
        c"conv_commit",
        c"recur_rows",
        c"rms_gate",
        c"prep_rows",
        c"part_rows",
        c"merge_rows",
        c"delta_fused",
        c"greedy_tile",
        c"moe_route_n",
        c"moe_mix_seg",
        c"q4gemmr",
        c"part_rows8",
        c"mma_deq_grp",
        c"mma_gath_grp",
        c"mma_gu_grp",
        c"dequant_split",
        c"cast_rows_split",
        c"mma_proj_acc",
        c"mma_proj_splitk",
        c"mma_splitk_reduce",
        c"q4gemm_sk",
        c"q6gemm_sk",
        c"gemv_tile2",
        c"gemv_tile4",
        c"mma_proj_t64",
        c"mma_proj_t128",
        c"mma_proj_acc_t64",
        c"mma_proj_splitk_t64",
        c"part_rows8_fast",
        c"recur_rows_fast",
        c"dequant_fast",
        c"mma_deq_grp_fast",
        c"mma_gu_t32",
        c"mma_gu_t64",
        c"mma_gu_grp_t32",
        c"mma_gu_grp_t64",
        c"mma_dn_t32",
        c"mma_dn_t64",
        c"ple_gate",
        c"ple_norm",
        c"ple_conv",
        c"ple_fix",
        c"rms_gate_silu",
        c"gdn2_silu",
        c"q8gemv",
        c"q8gemv_rows",
        c"q8gemv_tile",
        c"q8deq",
        c"flow_gate",
        c"q4gemm2",
        c"q6gemm2",
        c"host_copy",
        c"relay_out",
        c"relay_in",
        c"kv_put",
        c"pick_out",
        c"pick_in",
        c"sketch_scan",
        c"sketch_seed",
        c"sketch_exact",
        c"sketch_seeds",
        c"sketch_rank",
        c"sketch_lead",
        c"kv_fill",
    ];
}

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
pub mod sketch {
    /// Kernel viết cho đúng số cột này.
    pub const COLS: usize = 2048;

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
