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

pub const K_Q6M: usize = 27;

pub const K_ATTN_GATHER: usize = 28;

pub const K_HCB_RMS: usize = 29;

pub const K_HCB_SS: usize = 30;

pub const K_HCB_MIX: usize = 31;

pub const K_HCB_COMB: usize = 32;

pub const K_GEMV_ROWS: usize = 33;

pub const K_MOE_ROUTE_B: usize = 34;

pub const K_MOE_GAIN_B: usize = 35;

pub const K_MMA_GATH: usize = 36;

pub const K_MMA_GU: usize = 37;

pub const K_MMA_DN: usize = 38;

pub const K_CAST_ROWS: usize = 39;

pub const K_DENSE: usize = 40;

pub const K_DENSE_WIDE: usize = 41;

pub const K_CONV_ROWS: usize = 42;

pub const K_CONV_COMMIT: usize = 43;

pub const K_RECUR: usize = 44;

pub const K_RMS_GATE: usize = 45;

pub const K_PREP_ROWS: usize = 46;

pub const K_PART_ROWS: usize = 47;

pub const K_MERGE_ROWS: usize = 48;

pub const K_DELTA_FUSED: usize = 49;

pub const K_GREEDY: usize = 50;

/// D5: `moe_route` cho cả lô token, một block mỗi token (`route_n.ptx`).
pub const K_MOE_ROUTE_N: usize = 51;

/// PREFILL_1000 mục 2: `moe_mix` cho nhiều token một lần (`moe_seg.ptx`).
pub const K_MOE_MIX_SEG: usize = 52;

/// PREFILL_1000 mục 3: Q4_K nhiều vector, mỗi warp 4 hàng × 8 vector (`gemv2_rows.py`).
pub const K_Q4R: usize = 53;

/// PREFILL_1000 mục 4: attention prefill một block cho cả 8 head của một head KV (`gen_attn.py`).
pub const K_PART_ROWS8: usize = 54;

/// R11: kernel nhóm expert nóng (`moe_group.ptx`, sinh bởi `gen_moe_group.py`).
pub const K_DEQUANT_GRP: usize = 55;

pub const K_MMA_GATH_GRP: usize = 56;

pub const K_MMA_GU_GRP: usize = 57;

/// HC FP16 tách hi+lo (Ootomo & Yokota 2022 / Dekker-Ozaki) + split-K (`hc_split.ptx`).
pub const K_DEQUANT_SPLIT: usize = 58;

pub const K_CAST_ROWS_SPLIT: usize = 59;

pub const K_MMA_PROJ_ACC: usize = 60;

pub const K_MMA_PROJ_SPLITK: usize = 61;

pub const K_MMA_SPLITK_REDUCE: usize = 62;

pub const K_TILE_F16: usize = 63;

pub const K_TILE_F32: usize = 64;

/// Họ kernel MMA projection dùng shared memory + `cp.async` + `ldmatrix` (`proj_tile.ptx`).
pub const K_MMA_PROJ_T64: usize = 65;

pub const K_MMA_PROJ_T128: usize = 66;

pub const K_MMA_PROJ_ACC_T64: usize = 67;

pub const K_MMA_PROJ_SPLITK_T64: usize = 68;

/// Attention prefill nhanh trùng byte cho đoạn dài tối đa 320 (`attn_fast.ptx`).
pub const K_PART_ROWS8_FAST: usize = 69;

/// DeltaNet recurrence prefill nhanh trùng byte (`recur_fast.ptx`, sub-warp 4 luồng × 2 kênh
/// giữ K trong thanh ghi, 32 kênh/CTA, lưới 128 × 64 luồng, `cp.async` 3 tầng × 4 token).
pub const K_RECUR_FAST: usize = 70;

/// K12d: giải lượng tử Q4_K/Q6_K vector hoá + họ MMA MoE chia khối trùng byte (`moe_fast.ptx`).
pub const K_DEQUANT_FAST: usize = 71;

pub const K_DEQUANT_GRP_FAST: usize = 72;

pub const K_MMA_GU_T32: usize = 73;

pub const K_MMA_GU_T64: usize = 74;

pub const K_MMA_GU_GRP_T32: usize = 75;

pub const K_MMA_GU_GRP_T64: usize = 76;

pub const K_MMA_DN_T32: usize = 77;

pub const K_MMA_DN_T64: usize = 78;

/// PLE lớp 1 theo lô trên card (`ple.ptx`): cổng, norm, conv + SiLU, vá ca khó.
pub const K_PLE_GATE: usize = 79;

pub const K_PLE_NORM: usize = 80;

pub const K_PLE_CONV: usize = 81;

pub const K_PLE_FIX: usize = 82;

/// DeltaNet cổng silu của model một luồng (`plain.ptx`): epilogue prefill, decode một token.
pub const K_RMS_GATE_SILU: usize = 83;

pub const K_GDN2_SILU: usize = 84;

/// GEMV đọc thẳng Q8_0 (`q8.ptx`, sinh bởi `gen_q8.py`): trùng bit với bản F16 giải khi ghim.
pub const K_Q8GEMV: usize = 85;

pub const K_Q8GEMV_ROWS: usize = 86;

pub const K_Q8_TILE: usize = 87;

/// Giải Q8_0 ra f16 `[rows, cols]` cho đường prefill cần f16.
pub const K_Q8DEQ: usize = 88;

/// Cổng DeltaNet và gain HC trên card (`flow.ptx`).
pub const K_FLOW_GATE: usize = 89;
/// `q4gemm2`/`q6gemm2`: như `q4gemmr`/`q6gemm8` với khối 2 vector, cho lô 1–2 vector.
pub const K_Q4M2: usize = 90;
pub const K_Q6M2: usize = 91;

/// Chép RAM ghim lên card bằng stream tính (`host.ptx`).
pub const K_HOST_COPY: usize = 92;
/// Hộp thư giữa card và CPU trong một token decode.
pub const K_RELAY_OUT: usize = 93;
pub const K_RELAY_IN: usize = 94;
/// K/V mới vào đúng hàng và về host; gửi khoá indexer cho CPU; nhận vị trí CPU đã chọn.
pub const K_KV_PUT: usize = 95;
pub const K_PICK_OUT: usize = 96;
pub const K_PICK_IN: usize = 97;

/// Chọn token qua bản phác LM head (`sketch.ptx`).
pub const K_SKETCH_SCAN: usize = 98;
pub const K_SKETCH_SEED: usize = 99;
pub const K_SKETCH_EXACT: usize = 100;

/// Nhóm token đứng đầu qua bản phác (`sketch.ptx`).
pub const K_SKETCH_SEEDS: usize = 101;
pub const K_SKETCH_RANK: usize = 102;
pub const K_SKETCH_LEAD: usize = 103;

/// Bung hàng K/V 8 bit (`long.ptx`).
pub const K_KV_FILL: usize = 104;

/// Chọn khối cho chuỗi dài (`long.ptx`).
pub const K_PICK_SCAN: usize = 105;

/// Attention nhìn cả prefix, head 128 (`attn_full.ptx`).
pub const K_FULL_PREP: usize = 106;
pub const K_FULL_PART: usize = 107;
pub const K_FULL_MERGE: usize = 108;

/// Router 128 chọn 8 cho cả lô, không có shared expert (`route_plain.ptx`).
pub const K_MOE_ROUTE_128: usize = 109;

/// Như `full_*`, số head qua tham số.
pub const K_SPAN_PREP: usize = 110;
pub const K_SPAN_PART: usize = 111;
pub const K_SPAN_MERGE: usize = 112;

/// Nhân ma trận int8 (`proj_int.ptx`).
pub const K_INT_ROWS: usize = 113;
pub const K_INT_MAT: usize = 114;
pub const K_INT_PROJ: usize = 115;

/// Attention nhìn cả prefix cho lô nhiều token (`attn_wide.ptx`).
pub const K_WIDE_PART: usize = 116;

/// SwiGLU ra thẳng int8 (`proj_int.ptx`).
pub const K_INT_SWIGLU: usize = 117;

/// Như `span_*` và `wide_part` cho head 64.
pub const K_SPAN64_PREP: usize = 118;
pub const K_SPAN64_PART: usize = 119;
pub const K_SPAN64_MERGE: usize = 120;
pub const K_WIDE64_PART: usize = 121;

/// Như các kernel `sketch_*` cho LM head có số cột khác 2.048 (`sketch_any.ptx`).
pub const K_SKETCH_ANY_SCAN: usize = 122;
pub const K_SKETCH_ANY_SEED: usize = 123;
pub const K_SKETCH_ANY_EXACT: usize = 124;
pub const K_SKETCH_ANY_SEEDS: usize = 125;
pub const K_SKETCH_ANY_LEAD: usize = 126;

/// Cộng residual rồi RMSNorm của model một luồng (`plain_step.ptx`).
pub const K_PLAIN_STEP: usize = 127;

/// Phép nhân của HC theo lô với Q4_K giữ nguyên số nguyên (`hc_int.ptx`).
pub const K_HQ_MAT: usize = 128;
pub const K_HQ_ROWS: usize = 129;
pub const K_HQ_PROJ: usize = 130;

/// Expert MXFP4 của gpt-oss (`mxfp4.ptx`).
pub const K_FP4_GEMV: usize = 131;
pub const K_FP4_HALF: usize = 132;
pub const K_FP4_ROWS: usize = 133;
pub const K_FP4_GLU: usize = 134;
pub const K_FP4_ADD: usize = 135;

pub const KERNEL_NAMES: [&CStr; 136] = [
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
    c"pick_scan",
    c"full_prep",
    c"full_part",
    c"full_merge",
    c"moe_route_128",
    c"span_prep",
    c"span_part",
    c"span_merge",
    c"int_rows",
    c"int_mat",
    c"int_proj_t64",
    c"wide_part",
    c"int_swiglu",
    c"span64_prep",
    c"span64_part",
    c"span64_merge",
    c"wide64_part",
    c"sketch_any_scan",
    c"sketch_any_seed",
    c"sketch_any_exact",
    c"sketch_any_seeds",
    c"sketch_any_lead",
    c"plain_step",
    c"hq_mat",
    c"hq_rows",
    c"hq_proj",
    c"fp4_gemv",
    c"fp4_half",
    c"fp4_rows",
    c"fp4_glu",
    c"fp4_add",
];
