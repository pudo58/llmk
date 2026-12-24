# Dọn biến `LLMK_*`: danh sách đề xuất

Registry `llmk-env` có 80 biến. 46 biến là cờ bật/tắt (38 mặc định bật, 7 mặc định tắt, 1 bật khi có mặt). Đề xuất:

- **Xoá 26 cờ.** Chỉ 5 cờ trong số đó kéo theo xoá được code cũ đáng kể (khoảng 400 dòng). 21 cờ còn lại có đường cũ vẫn chạy tự động ở trường hợp khác, nên chỉ bớt được điều kiện 1–10 dòng mỗi cờ.
- **Giữ 13 cờ** vì chúng đổi kết quả và được dùng làm chuẩn so hoặc chính sách cố định.
- **Giữ 5 cờ debug:** `PROFILE`, `TIMING`, `PLAN`, `GPU_KERNEL_PROFILE`, `GPU_MEM`.
- **Giữ 2 cờ mới** của PJ51 tới hết vòng tối ưu này.

Biến số và chuỗi (34 biến) không thuộc đợt này.

Không cờ "quay về đường cũ" nào nằm trong ma trận `accept` hay cổng m5. Accept chỉ đặt `PREFILL_TAIL`, `GPU_HC_MMA`, `GPU_MOE_GROUP`, `GPU_EXPERT_CAP` và `GPU_PIN_RAM`. Vì vậy đường tắt của các cờ này hiện không được kiểm thường xuyên.

## A. Xoá cờ và xoá code cũ (5 cờ)

Đường cũ chỉ đi được qua cờ.

| Cờ | Đường cũ | Code xoá được | Ghi chú |
|---|---|---|---|
| `PREFILL_GEMM` (mặc định tắt) | Bật lên là GEMM theo expert (`multi_begin`/`multi_expert`/`multi_finish`) | Khoảng 300 dòng: `GemmRows` và nhánh gemm trong `exp/ffn/miss.rs`, `gemm_outs` trong `miss_card.rs`, `gpu/moe_api.rs:275-367`, `gpu/rt/moe.rs`, `gpu/drv/moe/many.rs` | Chậm hơn 2–5% trên RTX 4060. Khi bật còn tắt prefetch và fence DMA. Ứng viên tốt nhất. |
| `GPU_GEMM_R` | Kernel `q4gemm8` (`K_Q4M`) cho Q4 | Khoảng 5 dòng Rust và kernel trong PTX sinh từ `gen_gemv2.py` | Trùng bit. Q6 vẫn dùng `q6gemm8`. |
| `GPU_RECUR_FAST` | Kernel `recur_rows` (`K_RECUR`) | Khoảng 10 dòng Rust ở `gpu/drv/dense/delta.rs:238-245` | Test `recur_fast_matches_old_bits` dùng `recur_rows` làm chuẩn. Nên giữ kernel cho test, chỉ xoá nhánh chạy thật. |
| `GPU_PROJ_TILE` | `mma_proj`, `mma_proj_wide`, `mma_proj_acc` | Khoảng 40 dòng Rust. `mma_proj_splitk` phải giữ vì vẫn dùng khi `(width/splits) % 32 ≠ 0` | Test `proj_tile_cases.rs` dùng kernel cũ làm chuẩn: giữ kernel cho test. |
| `PREFILL_WARM_RAM` | Bỏ bước nạp trước expert vào RAM | Thật ra cờ này tắt một tính năng (`warm_ram`, khoảng 30 dòng). Xoá cờ thì giữ tính năng, không xoá code. | Tắt có thể đổi thứ tự LRU RAM. Agent không chắc logits có đổi không. |

**Đợt 1 đã làm** (16/12/2026): xoá `PREFILL_GEMM`, `GPU_GEMM_R`, `GPU_RECUR_FAST`, `GPU_PROJ_TILE`. Kết quả:

- 17 file, bớt 494 dòng, thêm 44.
- Đường GEMM theo expert (`multi_begin`/`multi_expert`/`multi_finish`, `GemmRows`, `gemm_outs`) đã bỏ hẳn.
- Kernel cũ `recur_rows`, `mma_proj`, `mma_proj_wide`, `mma_proj_acc` vẫn ở trong PTX và chỉ được nhập trong `#[cfg(test)]`, vì test so bit dùng chúng làm chuẩn.
- `q4gemm8` (`K_Q4M`) giờ không còn chỗ nào gọi, kể cả test. Gỡ nó khỏi PTX và `KERNEL_NAMES` để một đợt sau, vì phải sinh lại PTX và dời chỉ số kernel.

## B. Xoá cờ, giữ code (21 cờ)

Đường cũ vẫn chạy tự động trong ít nhất một trường hợp: decode, lô nhỏ, hình dạng lệch, thiếu VRAM, máy không phải Windows. Xoá cờ chỉ bỏ một điều kiện. Lợi ích:

- README và registry bớt dòng;
- bớt tổ hợp phải nghĩ tới khi sửa code;
- không còn đường tắt mà không ai kiểm.

| Cờ | Đường cũ vẫn chạy khi | Trùng bit |
|---|---|---|
| `GPU_ROPE_REUSE` | Không (chỉ là dựng lại bảng mỗi lớp, khoảng 5 dòng) | có |
| `GPU_KV_TAKE` | `base > 0` hoặc `n < 2048` | có |
| `GPU_INDEX_POOL` | `n − t0 < 512` | có |
| `GPU_VEC_ASYNC` | Không có `batch_tmp`, vector từ 256 KiB | có |
| `GPU_STAGE_NT` | Máy không phải x86, phần đầu và đuôi buffer | có |
| `GPU_KEEP_WARM` | Không (nhánh 5 dòng) | có |
| `GPU_BATCH_ASYNC` | DeltaNet `n < 512`; các chỗ khác chủ yếu chỉ qua cờ (khoảng 30–40 dòng ở 6 chỗ) | có |
| `GPU_PLE_OVERLAP` | `n < 2048`, lượt kiểm, PLE ở lớp 0 | có |
| `PREFILL_STREAM` | `PAR_READ < 2`, ít hơn 2 khoá, khoá trùng | có |
| `PREFILL_ARENA` | Đường residual từng token với hình dạng khác | không ghi |
| `PREFILL_DEFER` | `rslot_bytes ≤ 128`, router theo lô tắt hoặc lỗi | token |
| `GPU_MOE_OVERLAP` | Hàng không liền, thiếu `expert_room`, `min = 0` | có |
| `GPU_MOE_COLD` | `xd == 0`, token bỏ qua, `moe_cold` trả `false` | có |
| `GPU_ATTN_FAST` | `320 < đoạn dài nhất ≤ 1024` dùng `part_rows8` | có |
| `GPU_ATTN_GROUP` | Đoạn dài nhất trên 1024, decode | có |
| `GPU_ROWS_TILE` | `cols ≠ 2048`, `rows % 4 ≠ 0`, `m < 4` | có |
| `GPU_MOE_FAST` | Hình dạng lệch căn (fallback trong `fast.rs`); chỉ `mma_gu_grp` là chỉ qua cờ | có |
| `GPU_EXPERT_ARENA` | Cỡ blob khác cỡ ô trên card | có |
| `GPU_PREFETCH` | `n < 1024`, thiếu VRAM | có |
| `GPU_SHARED_DMA` | `n < 1024`, OOM | có |
| `DIRECT_IO` | Chế độ preload, máy không phải Windows | cùng byte |

Hai cờ trong nhóm B có số đo nghiêng về đường cũ:

- **`GPU_SHARED_DMA`:** riêng P12f ở `EXPERT_CAP=2048` chậm 0,9%. Ở cap mặc định nó thắng 6/6 cặp (+1,5–3,7%).
- **`GPU_EXPERT_ARENA`:** ở giới hạn VRAM 3000 MiB, tắt chạy 9,26 s, bật chạy 9,44 s, trong vùng nhiễu.

Không đủ lý do để giữ cờ, nhưng nên ghi lại trong commit xoá.

**Đợt 2 đã làm** (16/12/2026): xoá cả 21 cờ nhóm B. Registry bớt 21 biến, README bớt 21 dòng. 25 file, bớt 407 dòng, thêm 109. Điều kiện tự động trong bảng trên giữ nguyên; code chỉ còn tới được qua cờ thì bỏ:

- `GPU_BATCH_ASYNC`: bỏ nhánh đồng bộ ở `dense_ba` (đọc beta), `dense_delta` (bung trọng số trước vòng cửa sổ), `hcb_combine` (`stream_sync` sau combine) và metadata attention (`upload_staged`). Riêng DeltaNet `n < 512` vẫn tính gate trên một luồng.
- `GPU_ROPE_REUSE`, `GPU_STAGE_NT`, `PREFILL_ARENA`: bỏ nhánh cũ (dựng bảng RoPE mỗi lớp, `memcpy` thường, cấp residual từng token). Trường `ExecutionPlan::arena` và mục `arena=` trong `LLMK_PLAN` cũng bỏ.
- `GPU_MOE_FAST`: bỏ nhánh gọi thẳng `dequant`, `mma_deq_grp`, `mma_gu`, `mma_gu_grp`, `mma_dn`. Các hàm `*_fast` vẫn tự rơi về kernel cũ khi hình dạng hoặc căn lề không hợp, trừ `mma_gu_grp`. Kernel này giờ chỉ được nhập trong `#[cfg(test)]`.
- `GPU_ROWS_TILE`: `launch_rows` luôn gọi `rows_impl(.., true)`. Tham số `tile` giữ lại vì test so bit dùng `false` làm chuẩn.
- `DIRECT_IO`: chế độ LRU luôn đọc không đệm. Dòng đo `LLMK_DIRECT_IO=0` trong bảng RAM của README đổi thành "page cache (no Direct I/O)" để giữ lý do.

Kiểm tra: accept lệch 0/14, m5 trùng 12/12, `cargo test` 240 đạt / 0 lỗi, clippy sạch, `limits.py` 0. Cảnh báo ARM giống hệt `main`.

## C. Giữ (13 cờ)

Đường tắt của các cờ này đổi kết quả và có người dùng.

| Cờ | Vì sao giữ |
|---|---|
| `PREFILL_GPU` | Lượt kiểm D5 (`MissOnCpu`) và chính sách `FIXED` của `llmk tune` dùng đường CPU. Có test (`verify.rs`). |
| `ACT_F32` | Chế độ tham chiếu f32 so với llama.cpp, đo KL. `gpu_matches_cpu.rs` cần nó. |
| `FORCE_SCALAR` | Kiểm đường scalar dùng trên ARM và CPU không có AVX2. |
| `GPU_ROUTE`, `GPU_ATTN`, `GPU_ATTN_SPARSE`, `GPU_HC_BATCH` (bỏ ở đợt 4) | Đường host cần cho chế độ CPU và model khác hình dạng. Tắt đổi logits (KL đến khoảng 4e-4), nên đây là công tắc chức năng, không phải đường lùi. |
| `GPU_IDX_BATCH`, `GPU_DENSE_GEMM`, `GPU_MOE_ROUTE_BATCH`, `GPU_MOE_COMB_BATCH`, `GPU_MOE_MMA`, `GPU_DELTANET` (bỏ ở đợt 4) | Prefill theo lô không trùng bit với prefill từng token (`docs/PREFILL_GPU.md`, KL đến khoảng 1e-3). Các cờ này chọn giữa hai cách tính, không chỉ giữa nhanh và chậm. Có thể gom thành một biến chế độ ở đợt sau. |

Phần lớn các cờ trong hàng cuối chỉ để so prefill theo lô với từng token. Gom chúng thành một biến, ví dụ `LLMK_PREFILL_MODE=batch|token`, sẽ bớt thêm 6 dòng README. Cần đọc kỹ hơn trước khi làm.

## D. Hai cờ mới của PJ51

`GPU_ATTN_SPLIT` và `GPU_PREFETCH_LATE` mới vào `main`. Đề xuất giữ tới hết vòng tối ưu prefill hiện tại, vì A/B trên cùng binary còn cần chúng, rồi xoá theo nhóm B. Cả hai đã xoá ở đợt 3.

## Ngoài đợt này

- **`GPU_EXPERT_LRU_INDEX`** (số, mặc định `0`; đã xoá ở đợt 3): ngược với các cờ trên, đường mặc định lại là đường thua ở prefill (+1,5% khi bật). Decode prompt lặp chậm 1,6% khi bật. Cần quyết định riêng: bật chỉ cho prefill, hoặc xoá.
- **`GPU_G1`–`GPU_G4`, `GPU_INSERT`, `GPU_ADMIT`:** tham số chính sách cache, nên xem cùng `llmk tune`.

## Đợt 3 đã làm (21/12/2026)

Xoá 10 biến và các mức thua A/B của 5 biến khác. Registry còn 53 biến. Khoảng 50 file, bớt khoảng 1.500 dòng, thêm khoảng 330. Mặc định không đổi: mọi nhánh bỏ đi chỉ tới được qua biến môi trường.

Biến xoá hẳn:

| Biến | Giữ lại |
|---|---|
| `PREFILL_WARM_RAM` | Luôn nạp trước expert vào RAM (`warm_ram`) khi làm nóng cache cuối prefill. |
| `GPU_PLE_PARTS` | Hằng `PLE_PARTS = 2` trong `llmk-consts`. |
| `GPU_PLE_DEV` | Luôn tính PLE lớp 1 trên card. |
| `GPU_STAGE_THREADS` | Hằng `STAGE_THREADS = 4` trong `llmk-consts`. |
| `GPU_ATTN_SPLIT`, `GPU_PREFETCH_LATE` | Đường mặc định (bật). |
| `GPU_G2` | Mức 2. Bỏ trường `g2`, biến thể `AttentionKernel::Direct` và mục `g2=` trong `LLMK_PLAN`. |
| `VERIFY_REPLAY` | Lượt kiểm D5 khôi phục từ checkpoint từng hàng (S2); chỉ nạp lại khi không lưu được mốc. |
| `GPU_EXPERT_LRU_INDEX` | Quét LRU tuyến tính. Bỏ `gpu/rt/idle_lru.rs` (498 dòng); khi tắt, chỉ mục cũ luôn trả `Pick::Scan` nên kết quả không đổi. |
| `GPU_DENSE_TILE` | Ô 64×64. Bỏ tham số `wide` khỏi `dense` và `DenseBatch`. |

Mức bỏ:

- `GPU_G1=2` (đoán và tải trước expert lớp kế): bỏ `Route`, `observe`, `prefetched`, `uploaded` và ba test của nó. `g1_pf`/`g1_hit` rời dòng profile.
- `GPU_G4=2` (chuẩn bị embedding và PLE cho token đoán): bỏ `Prepared`, `predict` và test `llmk-cli/tests/g4_verify.rs`. `forward_prepared` thành `forward_token`, `step_prepared` thành `step_embed`.
- `GPU_G3=1`, `=2`: `g3_mode()` thành `g3_on()`, chỉ `3` bật.
- `GPU_DENSE_STAGE=1..6`: giá trị khác 0 chạy mức 7. DeltaNet theo lô bỏ nhánh beta từng token, chiếu output từng token và vòng conv/SiLU/L2 từng token. Test `dense_recurrence_preserves_state_history_and_gate` nay so `delta_window` với đường từng token viết ngay trong test.
- `GPU_HC_MMA=1..4`: còn 0, 5, 6–8; giá trị khác về 5. Bố cục `HcMmaLayout` bỏ trường `mode`; `dense_shaped`, `dense_in` và `expand_hc` không còn chỗ gọi nên bỏ.

`ref/decode_cache_check.py` chỉ nhận G1=1, G3=3, G4=1.

Còn mở:

- `GPU_G3=3` và `GPU_ADMIT`: chính sách cache, xem cùng `llmk tune`.
- Hằng chỉnh theo RTX 4060: `GPU_PREFETCH_MAX`, `GPU_PREFETCH_RING`, `GPU_DENSE_WINDOW`, `GPU_MOE_MMA_MIN`, `GPU_PLE_READ`. Cần đo lại trên card lớn trước khi gộp thành hằng.
- Hàng cuối nhóm C (6 công tắc prefill theo lô): chưa gom.

Kiểm tra: accept `LLMK_GPU_HC_MMA=0` lệch 0/14, m5 lệch 0/12, chạy trên binary build đúng từ commit `b6039d9` và lại trên bản sửa sau review. Tốc độ trên docs_4000 không đổi: decode 38,4–38,9 tok/s trước và 38,3–38,9 tok/s sau, mỗi bản 4 lượt xen kẽ (một lượt sau đợt dọn lệch ID từ bước 36, xem `docs/DECODE_TACH_NHANH.md`). Các test D5 trên model thật (khôi phục trạng thái, từng bước, vắt qua 2.048 vị trí) trùng bit; G3 và G4 trùng 256/256 ID với đường thường. fmt, Clippy, ARM, `cargo test` và `ref/limits.py` sạch; cảnh báo ARM (`F32Ptr`) giống `main`.

## Cách làm khi xoá

1. Mỗi đợt một commit, không lẫn thay đổi phép tính.
2. Xoá dòng README cùng lúc. Test `crates/llmk-env/tests/registry.rs` (`readme_table_matches_registry`) kiểm bảng README khớp registry.
3. Xoá đường không mặc định không đổi cấu hình mặc định, nên kiểm bằng accept HC0 0/14 và m5 12/12 SHA là đủ. Kèm fmt, Clippy, test, ARM, `ref/limits.py`.
4. Thứ tự đề xuất:
   - đợt 1: nhóm A trừ `PREFILL_WARM_RAM`;
   - đợt 2: 21 cờ nhóm B;
   - đợt 3: xem lại hàng cuối nhóm C và `GPU_EXPERT_LRU_INDEX`.

Nguồn: phân loại đọc từ chỗ dùng trong code (agent đọc, tôi kiểm lại `K_RECUR`, `K_Q4M`, `warm_ram`), bảng README, `docs/PREFILL_1000.md`, `docs/PREFILL_1200.md`. Ngày lập: 16/12/2026, trên `main` `e307275`.

## Đợt 4 đã làm (24/12/2026)

Registry từ 63 còn 46 biến, bớt khoảng 4.800 dòng. Mặc định không đổi: mọi nhánh bỏ đi chỉ tới được qua biến môi trường.

| Biến | Giờ là |
|---|---|
| `GPU_ROUTE`, `GPU_ATTN`, `GPU_ATTN_SPARSE`, `GPU_HC_BATCH`, `GPU_IDX_BATCH`, `GPU_DENSE_GEMM`, `GPU_DENSE_STAGE`, `GPU_DELTANET`, `GPU_MOE_ROUTE_BATCH`, `GPU_MOE_COMB_BATCH`, `GPU_MOE_MMA` | Có card thì luôn chạy đường nhanh. Card hoặc model không nhận thì từng lớp vẫn tự lùi như trước. |
| `GPU_MOE_GROUP` | Hằng `GROUP_MAX = 3`. |
| `MTP_PROBE`, `MTP_PROBE_DEPTH`, `MTP_PROBE_KV0` | Bỏ phép đo MTP trên CPU, kết quả ở [MTP.md](MTP.md). |
| `VERIFY_ORACLE`, `VERIFY_WRONG` | Bỏ. Đây là token đoán giả để đo D5. |

Mức bỏ:

- `GPU_HC_MMA=6..8` (đối chứng FP32 đổi thứ tự cộng): bỏ `hc_reord.ptx` và script sinh. Số đo của chúng mà cổng KL dùng nằm ở `ref/fixtures/gate/kl_controls.json`. Còn `0` (FP32) và `5`.
- `GPU_G3=3` (graph riêng cho HC): bỏ bộ nhớ graph trong `gpu/drv/graph.rs`. Biến thành cờ bật/tắt băng ghi.

Kernel bỏ: `q4gemm8` (không còn ai gọi từ đợt 1), `q4gemm_sk`, `q6gemm_sk`. Chỉ số các kernel sau đó dời lên, còn 106 kernel.

Script bỏ: `ref/prefill_check.ps1`, `ref/prefill_check.py` (thay bằng `ref/check.py`) và `ref/mtp_chain.py`.

Lý do giữ 10 cờ prefill và attention ở nhóm C là để so đường theo lô với đường từng token. `LLMK_PREFILL_BATCH=1` làm được việc đó mà không cần thêm cờ nào: cả prompt đi đúng đường decode.

Kiểm tra: `ref/check.py` ra `ĐẠT`, mọi mã băm trùng bản khoá. Lệnh này chỉ chạy Qwen4 trên card, nên đợt này so thêm 17 đường với bản trước, đều trùng từng byte: Qwen3.6 dài và ngắn, model thử router 128/4 và 256/8, ba model trên CPU, prefill từng token, lô 100 token, `GPU_FLOW=0`, trần VRAM 3,5 GB, prompt 30.000 token, và bốn lượt sinh 200 token có đoán trước. Mười lăm test trên model thật (D5, tiếp sức, reset, tiếp nối hội thoại, tài liệu lưu trên đĩa) đều đạt.

Còn mở: các hằng chỉnh theo RTX 4060 nêu ở đợt 3 cần đo trên card lớn trước khi gộp.
