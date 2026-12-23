# Prefill trên 1.200 tok/s: nhật ký đêm 16/12/2026

Prefill trên `prompts/docs_4000.txt` tăng từ khoảng 595 lên **khoảng 1.019–1.041 tok/s** (+71–75%, ghim RAM 16 GiB), logits trùng từng byte với bản cũ. **Đêm đó chưa đạt mốc 1.200 tok/s** (dưới 3,34 s); mốc này đạt ngày 23/12/2026 với 1.307 tok/s, xem mục [IN1](#nạp-trước-hai-lớp-và-chép-không-qua-bộ-chép-pcie-in1-23122026). Điểm xuất phát là `main` `aa1ff7f` (`REF34.exe`). Phần dưới ghi từng phương pháp, số đo và quyết định; phần cuối nói vì sao chưa tới 1.200 và việc tiếp theo.

## Tóm tắt

| Bản | Thêm gì | Prefill trung vị (tok/s) | So với bản trước |
|---|---|---:|---:|
| REF34 | `main` `aa1ff7f` | ~595 | |
| MAIN37 | astra P12b + P12e: PLE chạy cùng lớp 0, chép vector bất đồng bộ, 48 luồng đọc PLE, indexer song song, dùng lại bảng RoPE, lô đầu nhận thẳng K/V | 628 | +5,5% |
| MAIN38 | Neon K12a: kernel projection dùng shared memory, `cp.async`, `ldmatrix` | 694 | +10,5% |
| MAIN39 | Neon K12b2: kernel attention `part_rows8_fast` | 715 | +3,7% |
| MAIN40 | Neon K12c: kernel hồi quy DeltaNet `recur_rows_fast` | 739 | +3,0% |
| MAIN41B | astra P12g: router đọc trước shared để DMA expert bắt đầu sớm, chép staging 4 luồng riêng | 777 | +4,2% (tỷ lệ cặp) |
| MAIN42 | Neon K12d: họ kernel MoE nhanh (giải lượng tử, gate/up, down) trùng bit | 742 (buổi chiều, máy chậm hơn sáng khoảng 6%) | +2,4% (cùng binary, bật/tắt cờ) |
| MAIN43 | Claude: `exp` nhanh trùng bit cho conv PLE | 751 | +3,4% so với MAIN42 cùng lượt (726) |
| PS44 | Claude: PLE lớp 1 tính theo 2 đoạn, chồng với gom hàng | 774 | +3,2% so với MAIN43 cùng lượt |
| NT45 | Claude: chép expert vào buffer ghim bằng lệnh ghi bỏ qua cache | 789 | +6,0% so với tắt cờ, cùng binary |
| PF48 | Claude: chép trước 128 expert lớp kế vào vùng VRAM riêng trong lúc tính attention | 863 | +9,8% so với tắt cờ, cùng binary |
| PJ51 | Claude: card chạy attention của 2048 hàng đầu trong lúc CPU tính indexer; mỗi expert chép trước có event riêng | 977 (ghim RAM) | +5,3% so với PIN49 cùng lượt (928) |
| GW56 | Claude: DeltaNet tính gate/beta theo từng cửa sổ 512 token, chồng với card | 988 (ghim RAM) | +1,9% so với CL53 cùng lượt (970) |
| PW59 | Claude: nạp sẵn expert lớp 1–7 vào ô trống của card trong lúc đợi gom PLE | 1.019 (ghim RAM) | +2,9% so với GW56 cùng lượt (990) |
| PD61 | Claude: PLE lớp 1 (cổng, norm, conv, SiLU) tính trên card, trùng bit | 1.009 (máy có tải ngoài) | +4,1% so với PW59 cùng lượt (970) |

Mỗi bản ghép vào `main` đều qua: fmt, Clippy `-D warnings`, toàn bộ test, `cargo check` ARM, `ref/limits.py` 0 vi phạm, `accept.sh` HC0 0/14 lệch, dump m5 trùng SHA 12/12, và A/B xen kẽ có lợi. Mọi cờ mới bật mặc định, đặt `0` để quay về đường cũ (bảng biến môi trường trong README).

## Cách chia việc

Kprof `REF34`: span 6.124 ms, tổng kernel 4.186 ms. Wall prefill khoảng 6.700 ms. Hai nguồn chậm gần ngang nhau:

- **Card rảnh** khoảng 1.940 ms trong span và khoảng 580 ms ngoài span (mở, PLE trước lớp 0, warm cuối). Giao **astra** (`ws-p12`, đề bài `gpt/prompt-35.md`): đo lại dòng thời gian, chép expert lớp sau trong lúc tính lớp hiện tại, bỏ chỗ host đợi readback router, bỏ cấp phát và đồng bộ trong lớp.
- **Kernel chậm.** Họ `mma_proj` (projection và HC 5) mất khoảng 1.300 ms. Kernel này đọc thẳng từ global, không shared memory, nên chỉ đạt khoảng 8 TFLOPS. Giao **Neon** (`ws-p12k`, đề bài `gpt/neon-p12k.md`): viết lại với shared memory, `cp.async`, `ldmatrix`, giữ đúng thứ tự cộng theo K để trùng byte. Kernel MoE (khoảng 1.370 ms) do MoE tile (`TILE35`) của Neon xử lý.

| Phần | Hiện (ms) | Mốc 1.200 (ms) |
|---|---:|---:|
| Kernel MoE | ~1.370 | ~800 |
| Projection, HC (`mma_proj*`) | ~1.300 | ~700 |
| Attention `part_rows8` | 435 | ~200 |
| Kernel khác | ~1.080 | ~900 |
| Card rảnh trong span | ~1.940 | ≤ 300 |
| Ngoài span | ~580 | ≤ 400 |
| **Tổng** | **~6.700** | **~3.300** |

DMA expert khoảng 17–19 GB mỗi prompt, cận 1,5 s ở 12,7 GB/s, nên phải chạy chồng hết dưới kernel.

## Quy tắc giữ trong đêm

- Thay đổi lịch chạy hoặc cách chia khối mà không đổi thứ tự phép tính phải trùng byte (`accept.sh` 0/14).
- Thay đổi số học phải qua cổng KL v2, không nới ngưỡng.
- Mỗi thay đổi đi sau cờ `LLMK_GPU_*` riêng, mặc định tắt tới khi trùng byte (hoặc qua cổng) và A/B có lợi.
- A/B 4 cặp xen kẽ so với `REF34.exe`; chỉ so tốc độ gen khi chuỗi ID sinh trùng (xem `DECODE_TACH_NHANH.md`).

## Kết quả

### Đo lại nền (astra, 02:36–02:50)

`REF34.exe`, docs_4000, ghim 20 GiB: prefill 6,97 s (574 tok/s), span 6.213 ms, tổng kernel 4.189 ms. Đồng hồ prefill của bench không tính mở, ghim và đọc logits.

Card rảnh 2.119 ms trong span, chia theo nguyên nhân:

| Nguyên nhân | ms |
|---|---:|
| Sau router (`moe_gain_b`), gồm 262 ms chờ DMA, 66 ms lập plan, 48 ms cấp phát | 542 |
| PLE | 497 |
| Indexer attention | 250 |
| Đợi event | 244 |
| Sau attention | 137 |
| Trước kernel đầu | 685 |

DMA expert 17,6 GB trong 1.508 ms (11,7 GB/s); chỉ 57% thời gian DMA chồng với kernel. Lớp 29–39 nằm ngoài vùng ghim 20 GiB, DMA chỉ đạt khoảng 7,4 GB/s và mỗi lớp mất 24–33 ms trước lần đợi đầu.

### Hướng lịch chạy (astra, `ws-p12`)

| Bản | Cờ | Prefill 1 lượt (tok/s) | Quyết định |
|---|---|---:|---|
| P12a | `EARLY_EXPERT`: chép expert lớp sau thẳng vào slot | 564 | bỏ: thêm 279 lần trượt cache |
| P12a | `PLE_PIPE`: GEMM PLE theo nhóm 256 hàng, gối CPU | 577 | bỏ: lợi 40–50 ms, trong nhiễu |
| P12a | `ROUTE_FIRST`: CPU gom nhóm expert khi shared chạy | 578 | bỏ: như trên |
| P12a | `PLE_OVERLAP`: đọc bảng PLE song song với lớp 0 | 592 | **giữ** |
| P12b | `VEC_ASYNC`: chép vector norm/conv/gate lên stream tính, không đợi | 586 | **giữ** |
| P12b | `PLE_READ=48`: 48 luồng đọc cho lượt gom PLE lớn | 590 | **giữ** |
| P12b | ba cờ trên cùng bật | 608 | **nhận** |
| P12c | `BLOCK_DMA`: fence trước block, gửi DMA sau HC | 597 | bỏ: thêm 279 trượt |
| P12c | `PLE_RING`: gom gate/conv theo đoạn | 578 | bỏ: PLE chậm thêm 313 ms |
| P12d | `PIN_SPREAD`: rải thứ tự ghim | 603 | bỏ: warm chậm 29 → 103 ms |
| P12d | `COLD_WAVES`: `copy_done` sau mỗi 24 expert nguội | 532 | bỏ: thêm 344 launch, card rảnh 3,1 s |
| P12e | `INDEX_POOL`: chuẩn hoá truy vấn indexer trong luồng song song; `ROPE_REUSE`: dùng chung bảng imRoPE giữa các lớp trong lô; `KV_TAKE`: lô đầu nhận thẳng vector K/V làm cache | 607–619 | **nhận** |

**P12e** (P12b + ba cờ trên): trùng byte HC0 0/14, HC5 12/12, cổng v2 ĐẠT. A/B 4 cặp của astra (lúc máy rảnh): REF34 610,1, P12b 650,0, P12e **658,7 tok/s** (+7,8% so với REF34, +1,4% so với P12b, thắng 4/4 ở cả hai phép so). Phần ngoài span giảm 745 → 137 ms; card rảnh trong span còn 2.175 ms; DMA vẫn chỉ chồng 52–57% với kernel.

**P12b** nghiệm thu đủ: trùng byte HC0 0/14 với `REF34`, dump HC5 trùng 12/12 với cổng m5 và cổng v2 "KẾT LUẬN: ĐẠT", fmt/Clippy/test (233 đạt, 17 bỏ qua)/ARM/limits sạch. A/B 4 cặp: trung vị 608,8 → 630,2 tok/s, từng cặp +3,5%, +4,4%, +2,5%, +5,4%. Wall prefill có `LLMK_TIMING` 6.819 → 6.522 ms. Claude ghép vào `main` và bật ba cờ mặc định (`MAIN36.exe`, SHA `9cd823189f7c31a3`):

- Clippy `-D warnings`, test (233 đạt, 17 bỏ qua), ARM, build sạch. Accept HC0 0/14, dump m5 trùng SHA 12/12.
- A/B 4 cặp so với `REF34`, docs_4000, ghim 20 GiB, 256 token: prefill trung vị 594,5 → **624,1 tok/s**. Từng cặp 593,3→623,3, 597,8→624,9, 595,8→626,9, 592,7→620,7 (+4,5% đến +5,2%). Gen 41,6 và 41,4 tok/s, ID sinh trùng hết.

**MAIN37** (`main` + P12b + P12e, sáu cờ bật mặc định, SHA `e6cf4671bff1bc3f`): Clippy, 233 test, ARM sạch; HC0 0/14, m5 12/12 SHA. A/B 6 cặp so với REF34 (máy có tải ngoài, gen cả hai bên chỉ 37–38 tok/s): prefill trung vị 594,5 → **628,3 tok/s**, từng cặp 1,096 / 1,052 / 1,055 / 1,008 / 1,051 / 1,067. Decode tách nhánh ở cả hai bên (từ token 2 hoặc 61), đúng hiện tượng ở `DECODE_TACH_NHANH.md`, không do thay đổi này.

### Vòng 12 của astra (đêm 04:37 dừng vì hết hạn mức, làm tiếp từ 07:41)

Đo từng lớp trên MAIN37: mỗi lớp dùng 196–252 expert (tổng 9.253) và **không expert nào có sẵn trên card khi lớp chạy**. Cache 2.719 slot bị lấp rồi xoá dần qua 40 lớp, nên prefill luôn chép đủ 17,6 GB. DMA 1.519 ms, trong đó 730 ms không chồng với kernel. Chép cả 256 expert mỗi lớp sẽ thêm 987 lần chép.

- `P12f` (`LLMK_GPU_SHARED_DMA`): đọc inject trước router; router ghi gain từng tile vào vùng tạm HC có sẵn rồi xếp shared sau khi đọc kết quả router; đặt mốc stream chép trước router, nên DMA expert bắt đầu khi shared còn chạy (khoảng từ cuối shared tới DMA đầu 3,9 → 1,1 ms). `CopyGuard` trả mốc khi lỗi hoặc rời nhánh.
- `P12g` (`LLMK_GPU_STAGE_THREADS`): nhóm 2–8 luồng riêng chép expert chưa ghim vào vòng 16 buffer ghim khi mốc DMA cố định, không đánh thức cả pool GEMV mỗi expert. Lớp 29–39: 6,95 → 8,22 GB/s kể cả ngắt.
- astra đo trên nền MAIN37 với `EXPERT_CAP=2048`: P12f riêng −0,9% (loại riêng), P12f+P12g +2,41% (thắng 4/4), HC0 0/14, m5 12/12. Thứ tự cộng không đổi. Báo cáo: `v3_1213/gpt/plan-36.md`.

**MAIN41/MAIN41B** (Claude ghép lên MAIN40, đo ở cấu hình mặc định 2.719 slot):

- MAIN41 chỉ bật `SHARED_DMA` (SHA `5621f8cf58ff91b4`): HC0 0/14, m5 12/12. A/B 6 cặp so với MAIN40: thắng 6/6, từng cặp 1,015–1,037, trung vị 752 → 764 tok/s. Khác với đo của astra ở cap 2048, ở cap mặc định cờ này có lợi riêng.
- MAIN41B bật thêm `STAGE_THREADS=4` mặc định (SHA `cf3e519d8682e825`): fmt, Clippy, 236 test, ARM, limits qua; HC0 0/14, m5 12/12. A/B 6 cặp so với MAIN41: 747,9 / 759,7 / 769,8 / 754,7 / 737,4 / 772,7 → 777,2 / 779,3 / 777,7 / 771,6 / 765,7 / 776,4 tok/s, thắng 6/6, trung vị 757,2 → **776,8 tok/s**. Gen trung vị tỷ lệ 0,992 (astra cũng thấy −1,4%); chưa rõ nguyên nhân, cần đo dài hơn.

### Thử ghim RAM (Claude, MAIN37, 2 lượt mỗi mức)

| `LLMK_GPU_PIN_RAM` | Prefill (tok/s) |
|---|---|
| 0 | 561, 587 |
| 20 | 614, 621 |
| 26 | 624, 615 |

Ghim nhanh hơn không ghim khoảng 6%. Mức 26 không ghim thêm: cả 20 và 26 đều dừng ở 7.393/10.240 expert (14,04 GiB). Log cho thấy lý do: `cuMemHostRegister` trả mã 2 (hết bộ nhớ) ở 15,05 GiB, rồi `pin_hosts` nhả bớt để chừa 1 GiB. Đây là trần của driver trên Windows (WDDM), khoảng một nửa RAM máy 32 GB, không phải do code. Vì vậy lớp 29–39 chỉ nhanh lên được nhờ đường staging (việc của astra), không nhờ ghim thêm.

### MoE tile (Neon, `TILE35`)

Trùng byte ở cả hai chế độ: accept 0/14 với `LLMK_GPU_MOE_TILE=0` và `=1`; dump m5 với tile bật trùng SHA 12/12, cổng v2 ĐẠT. A/B 4 cặp (Claude chạy): prefill trung vị 586,9 → 592,9 tok/s, từng cặp 1,010 / 1,035 / 0,997 / 1,003. Trong nhiễu: kernel MoE nhanh hơn nhưng MoE đang đợi DMA expert, nên wall không đổi. **Chưa ghép** (khoảng 12 nghìn dòng, phần lớn PTX). Patch giữ ở `v3_1213/moe/Tile35.patch`, dùng lại khi DMA đã chồng kín dưới kernel.

### Kernel projection (Neon, `K12a`)

Kernel cũ (`gen_dense.py`, `gen_hc_split.py`) đọc A và B thẳng từ global mỗi bước K16, CTA 64×64, không shared memory, chỉ đạt khoảng 13 TFLOPS. Neon viết `gen_proj_tile.py` → `proj_tile.ptx`: khối A/B nạp vào shared memory bằng `cp.async.cg` ba tầng, BK 32, swizzle XOR tránh xung đột bank, đọc fragment bằng `ldmatrix.x4`. Vẫn dùng lệnh `mma.sync.m16n8k16` và cộng theo K tăng dần từng đoạn 16, nên mỗi phần tử đầu ra có đúng chuỗi phép tính như cũ: **trùng bit**.

- Thử bốn cỡ CTA trên 7 hình dạng thật; giữ CTA 128×128 cho ma trận trọng số lớn hơn 32 MiB (`delta_qkvz` 512×12288×2048), còn lại 64×64 (4 CTA/SM). Đạt 23–33 TFLOPS. HC split-K (3 lượt hi/lo) 309 → 172 ms.
- Cờ `LLMK_GPU_PROJ_TILE`. Nghiệm thu của Neon: accept HC0 0/14 cả cờ bật và tắt, m5 trùng 12/12, test so bit với kernel cũ. A/B 4 cặp so với REF34: prefill 595,4 → 651,0 tok/s (+9,3%, từng cặp 1,084–1,128).

**MAIN38** (`MAIN37` + `K12a`, `LLMK_GPU_PROJ_TILE` bật mặc định, SHA `b87e42c8cf05bf60`): Clippy, 234 test (18 bỏ qua), ARM sạch; HC0 0/14, m5 12/12 SHA. A/B 4 cặp so với REF34: prefill trung vị 594,7 → **693,9 tok/s** (+16,7%), từng cặp 1,182 / 1,175 / 1,158 / 1,152; bốn lượt MAIN38 lệch nhau dưới 0,1%. Gen 38,0 so với 37,9 (máy có tải ngoài cả hai bên).

Kprof MAIN38 (một lượt, có profile nên chậm hơn bench thường): span 5.763 ms, tổng kernel **3.601 ms** (REF34 4.186), card rảnh 2.162 ms. Kernel nặng còn lại: MoE khoảng 1.368 ms (`mma_deq_grp` 362, `mma_dn` 339, `mma_gu_grp` 332, `mma_gu` 217, `mma_gath_grp` 64, `dequant` 54), `part_rows8` 436, họ projection mới khoảng 710 (`t64` 268, `splitk_t64` 173, `t128` 163, `acc_t64` 106), `recur_rows` 252. Card rảnh giờ là phần lớn nhất.

### Kernel attention prefill (Neon, `K12b2`)

`part_rows8` (436 ms) chạy một block cho 8 head dùng chung một head KV, nhưng đọc Q và bảng chỉ số từ global mỗi lần và chỉ được vài block mỗi SM vì giữ điểm số đến 1.024 vị trí trong shared memory. Prefill theo lô 256 hàng có đoạn split-K dài tối đa 320, nên Neon viết `part_rows8_fast` (`gen_attn_fast.py` → `attn_fast.ptx`): shared memory chỉ cần cho 320 vị trí, Q và bảng chỉ số nạp vào shared một lần, nhiều block mỗi SM hơn, đọc K/V theo đường ống. Thứ tự cộng giữ nguyên nên trùng bit với `part_rows`. Đoạn dài hơn 320 vẫn dùng `part_rows8`. Cờ `LLMK_GPU_ATTN_FAST`.

- Nghiệm thu của Neon: HC0 0/14 khi bật và khi tắt cả hai cờ, m5 12/12. Có test so bit ở các độ dài đoạn biên 0..320, causal và sparse.
- Claude tách phần chênh `K12a` → `K12b2`, áp lên main, sinh lại PTX trùng byte, đổi doc test đo cho đúng tên kernel.

**MAIN39** (`MAIN38` + `K12b2`, `LLMK_GPU_ATTN_FAST` bật mặc định, SHA `715913aea9bc903f`): fmt, Clippy, 235 test (19 bỏ qua), ARM, limits đều qua; HC0 0/14, m5 12/12 SHA. A/B 4 cặp so với MAIN38: prefill 688,2 / 691,3 / 685,4 / 701,1 → 716,5 / 714,3 / 720,8 / 704,4 tok/s, thắng 4/4, trung vị 689,7 → **715,4 tok/s** (+3,7%, từng cặp 1,005–1,052). Gen 38,0 hai bên.

Kprof MAIN39 (một lượt có profile, 674 tok/s): span 5.595 ms, tổng kernel 3.464 ms, card rảnh 2.131 ms. `part_rows8_fast` 297 ms (trước 436). Kernel nặng nhất giờ là nhóm MoE (`mma_deq_grp` 362, `mma_dn` 340, `mma_gu_grp` 332, `mma_gu` 217) và `recur_rows` 253. Phía host: `pcie_upload_ms` 1.620, `moe_wait_ms` 959, `ple_ms` 887, `sync_ms` 731, `ins_up_ms` 564.


### Kernel hồi quy DeltaNet (Neon, `K12c`)

`recur_rows` (253 ms) chạy mỗi warp một kênh và mỗi bước token cộng qua 5 tầng `shfl.sync`. Neon viết `recur_rows_fast` (`gen_recur_fast.py` → `recur_fast.ptx`): sub-warp 4 luồng, mỗi sub-warp 2 kênh giữ trọn K trong thanh ghi, 32 kênh mỗi CTA (lưới 128 × 64 luồng), nạp Q/K/V/g/beta theo nhóm 4 token bằng `cp.async` ba tầng. Cây cộng butterfly 16→8→4→2→1 giữ nguyên nên trùng bit với `recur_rows` ở cả đầu ra lẫn trạng thái cuối. Microbench `M=512`: 1,234 → 0,281 ms (4,4×). Cờ `LLMK_GPU_RECUR_FAST`.

- Nghiệm thu của Neon: HC0 0/14 khi bật và khi tắt, m5 12/12. A/B 4 cặp so với K12b2: 653,9 → 686,8 tok/s, thắng 4/4, ID sinh trùng đủ.
- Claude ghép lên main, sinh lại PTX trùng byte. `dense.rs` lên 621 dòng (quá ngưỡng tách 550), nên tách ba hàm DeltaNet (`dense_ba`, `dense_delta`, `delta_window`) sang `drv/dense/delta.rs` thành trait `DenseDeltaOps`, không đổi thân hàm (chỉ thêm một cấp `super` cho `batch_async`).

**MAIN40** (`MAIN39` + `K12c`, `LLMK_GPU_RECUR_FAST` bật mặc định, SHA `2ff20200d67dbcd4`): fmt, Clippy, 236 test (20 bỏ qua; gồm ba test so bit `proj_tile_matches_old_bitwise`, `grouped_attention_fast_matches_part_rows_bits`, `recur_fast_matches_old_bits`), ARM, limits đều qua; HC0 0/14, m5 12/12 SHA.

A/B so với MAIN39, hai lượt 4 cặp:

- Lượt 1 bị nhiễu: hai lượt lẻ tụt (MAIN39 507, MAIN40 627 tok/s), hai cặp sạch MAIN40 thắng 1,018 và 1,040.
- Lượt 2 sạch: 728,8 / 719,8 / 714,8 / 710,0 → 732,1 / 742,6 / 735,6 / 753,2 tok/s, thắng 4/4, trung vị 717,3 → **739,1 tok/s** (+3,0%, từng cặp 1,005–1,061). Gen 38,9 so với 38,6.

### Kernel MoE (Neon, `K12d`)

Nhóm MoE (`mma_deq_grp`, `dequant`, `mma_gu`, `mma_gu_grp`, `mma_dn`) chiếm khoảng 1,3 s kernel. Neon viết họ kernel mới trong `moe_fast.ptx`, sinh từ `gen_moe_fast.py`, `moe_fast_deq.py` và `moe_fast_mma.py`. Cờ là `LLMK_GPU_MOE_FAST`.

- **Giải lượng tử:** mỗi khối 256 phần tử do một warp làm, mỗi làn giải 8 phần tử rồi ghi một lần `st.global.v4.u32`.
- **gate/up và down:** chia khối 32×64 hoặc 64×64, dùng `cp.async` ba tầng, swizzle XOR và `ldmatrix.x4`, giữ đúng thứ tự K16 và phần epilogue nên trùng bit với kernel cũ.
- **Không tốn thêm VRAM:** bố cục `batch_tmp` giữ nguyên.

Theo kprof của Neon, nhóm MoE giảm từ 1.301 xuống 764 ms (1,70×) và tổng kernel từ 3.276 xuống 2.747 ms.

**Nghiệm thu.** Claude ghép lên MAIN41B. Hàm shared expert `dense_shared` trong `dense/attn.rs` gọi `launch_mma_gu_fast` (t32) khi cờ bật. PTX sinh lại trùng byte.

**MAIN42** (SHA `04885ed1fd08983a`):
- fmt, Clippy, ARM và limits qua; 238 test qua (21 bỏ qua), gồm hai test so bit `moe_fast_dequant_matches_old_bits` và `moe_fast_mma_matches_old_bits`.
- HC0 0/14, m5 12/12 SHA.

**A/B.**
- So với MAIN41B, 6 cặp: lượt này nhiễu (cặp 6 rơi xuống 613). Trung vị 731,9 → 711,7, MAIN42 thắng 2/6.
- Cô lập trên cùng `MAIN42.exe`, `MOE_FAST=0` so với mặc định, 6 cặp: 724,5 / 718,4 / 729,9 / 716,2 / 725,6 / 725,1 → 750,3 / 754,3 / 721,3 / 743,5 / 741,4 / 723,6 tok/s. Thắng 4/6; hai cặp thua là 0,988 và 0,998. Trung vị 724,8 → **742,4 tok/s** (+2,4%). Gen 39,2 so với 38,9.
- Buổi chiều mọi bản đều chậm hơn sáng khoảng 6%: MAIN41B đo 777 lúc sáng, 732 lúc chiều. Ổ C khi đó gần đầy, Windows phải nới `pagefile`.

**Vì sao lợi ít hơn kprof.** Kernel giảm khoảng 530 ms nhưng prefill chỉ nhanh khoảng 80 ms, vì MoE phần lớn đứng chờ DMA expert. Từ đây, trần là đường chép chứ không còn là kernel.

### Chép trước expert lớp kế (Claude, `PF43`, bỏ)

Thử chép trước expert của lớp L+1 ngay cuối lớp L, trong lúc card chạy attention lớp kế: đóng băng mốc copy sau MoE và combine, rồi giữ (`hold_expert`) mọi expert chưa có trên card.

- Bản đầu chép cả expert đi qua staging. Lượt không ghim: hit 9.016, miss 10.221, `moe_wait` giảm từ khoảng 710 xuống 163 ms, nhưng prefill chậm hơn (607 và 679 so với 685 và 673 tok/s).
- Bản sau (`PF43B`) chỉ chép expert đã ghim RAM. Kprof với `PIN_RAM=20`: span 4.949 → 5.230 ms, tổng kernel gần như không đổi (2.770 → 2.731 ms), prefill 759 → 716 tok/s.

Nguyên nhân là DMA chép trước chiếm copy engine đúng lúc stream tính cần chép nhỏ của chính nó. Ví dụ `q4gemmr` đã xếp ngay sau `hcb_mix`, nhưng card đợi thêm khoảng 18 ms mỗi lớp (19 lần, 346 ms). Code đã gỡ; patch lưu ở `v3_1213/pf43/prefetch_gapdbg.patch`.

### Đo khoảng card rảnh (Claude)

Tạm thêm vào kprof: mỗi launch ghi giờ host lúc xếp lệnh; khi flush thì gộp khoảng trống giữa hai kernel liền nhau theo cặp tên, và in những khoảng trên 3 ms kèm giờ host. Nếu giờ host xếp kernel sau gần bằng giờ card chạy nó thì khoảng trống đó do host. Kết quả trên MAIN42 + `PIN_RAM=20` (tổng rảnh khoảng 2,0–2,4 s trong span 5 s):

| Khoảng rảnh | ms | Nguyên nhân |
|---|---|---|
| Đầu prefill, `hcb_comb → q4gemmr` | 320 | Đợi gom hàng PLE (đọc ngẫu nhiên SSD khoảng 405 ms, chỉ chồng với lớp 0 khoảng 85 ms) |
| Đầu prefill, `q4gemmr → dequant_split` | 417 | PLE lớp 1 trên CPU: đọc residual 32, `pre_conv` 26, conv 286, ghi 24 ms |
| Đầu MoE mỗi lớp, `moe_gain_b → q4gemv2b` | 250–570 | Kernel expert nguội đợi DMA của toàn bộ expert nguội; thứ tự này quyết định thứ tự cộng nên không đảo được |
| Lớp attention, `gemv_tile2 → dequant_fast` và `mma_proj_t64 → hcb_comb` | 270 | Host bận (indexer, attention CPU) |
| Trong MoE, `mma_dn → mma_deq_grp_fast` | 210 | Nhóm expert đợi DMA |

Conv PLE chậm vì `expf` của UCRT tốn khoảng 30–40 ns một lần, trong khi conv gọi `silu` 32,8 triệu lần (3.999 token × 8.192).

### `exp` nhanh trùng bit (Claude, MAIN43)

So toàn bộ 2^32 giá trị f32 cho thấy `expf` của UCRT luôn bằng `exp` f64 làm tròn về f32. `math::exp_neg` (cho `x <= 0`, dùng trong `sigmoid`) tính:

1. rút gọn theo ln2 hai phần;
2. đa thức Taylor bậc 10 trên f64;
3. làm tròn về f32.

Khi 29 bit bị bỏ nằm trong ±4.096 đơn vị quanh điểm giữa, hoặc khi `x` ngoài khoảng (-87, 0], hàm gọi lại `x.exp()`. Test `exp_neg_all_bits` quét đủ 2^31 giá trị âm: 0 lệch. Hàm nhanh hơn khoảng 4,3 lần. Nền khác Windows giữ `x.exp()`, vì `expf` của glibc không chắc làm tròn đúng.

**MAIN43** (SHA `d6dcff52870cd719`):
- fmt, Clippy, ARM và limits qua; 239 test qua.
- HC0 0/14, m5 12/12 SHA.

**A/B, 5 cặp** (`v3_1213/ps44/ab.out`, cùng lượt với PS44): MAIN42 720,6 / 731,4 / 731,3 / 720,1 / 725,7 → MAIN43 786,0 / 738,3 / 750,7 / 761,3 / 746,7 tok/s. Thắng 5/5, từng cặp 1,009–1,091, trung vị 725,7 → **750,7 tok/s** (+3,4%). Gen 38,9 so với 39,8.

### PLE theo đoạn (Claude, PS44)

Trước đây PLE lớp 1 chạy hoàn toàn sau khi gom xong mọi hàng PLE: đợi đọc SSD (khoảng 405 ms, chỉ chồng với lớp 0), rồi GEMM key/value, đọc residual, `pre_conv`, conv và ghi. Giờ lô được chia thành `LLMK_GPU_PLE_PARTS` đoạn token, mặc định 2:

- Đoạn đầu gom cùng lúc với lớp 0.
- Trong lúc gom đoạn k+1, đoạn k chạy GEMM key/value và `pre_conv` + conv trên bản residual ở host. Code ở `exp/ple/run.rs` (`PleRun`) và `exp/forward/ple_stream.rs`.
- Sau đoạn cuối, residual được ghi lên card một lần và lịch sử conv đổi như `apply_batch`. Lớp 1 bỏ qua `chunk_ple`.

Từng token vẫn cùng phép tính và cùng thứ tự cộng: GEMM `q4gemm8` cho từng vector trùng bit với GEMV, và conv chỉ đọc `normed` của token cũ hơn. Nếu GEMM không chạy được trên card, lớp 1 đi đường cũ, vì `PleRun` chỉ sửa bản host.

**PS44** (SHA `a35c6a5438beb2ea`):
- fmt, Clippy, ARM và limits qua; 239 test qua.
- HC0 0/14, m5 12/12 SHA.

**A/B, 5 cặp** (`v3_1213/ps44/ab.out`, prefill tok/s):

| Bản | Từng lượt | Trung vị | Thắng MAIN43 | Tỷ lệ từng cặp |
|---|---|---|---|---|
| MAIN43 | 786,0 / 738,3 / 750,7 / 761,3 / 746,7 | 750,7 | — | — |
| 2 đoạn | 796,9 / 758,5 / 782,1 / 774,4 / 773,5 | **774,4** (+3,2%) | 5/5 | 1,014–1,042 |
| 3 đoạn | — | 749,9 | 2/5 | — |
| 4 đoạn | có một lượt nhiễu 665 | 750,7 | 2/5 | — |

Chia 3 hoặc 4 đoạn không lợi. Có lẽ vì mỗi đoạn còn dưới 16.384 hàng nên rơi về nhóm 16 luồng đọc thay vì 48.

### Chép staging bỏ qua cache (Claude, NT45)

Khi không ghim RAM, mỗi expert được chép vào một trong 16 buffer ghim trước khi DMA lên card. Đo tạm trong `upload_queued` ở cấu hình mặc định:

- chép 15 GB tốn khoảng 1,29 s;
- chờ slot trống chỉ 45 ms;
- 2 luồng chép nhanh gần bằng 4 luồng, còn 8 luồng chậm hơn.

Vậy giới hạn là băng thông RAM chứ không phải số luồng. `memcpy` thường phải đọc dòng cache của đích trước khi ghi, nên mỗi byte expert đi qua RAM thêm một lượt.

`llmk_cpu::copy_stream` chép phần thân bằng `movntdq` (ghi thẳng, không đọc đích), đầu và đuôi lệch căn dùng `copy_nonoverlapping`, rồi kết thúc bằng `sfence` trước khi xếp DMA. Byte chép ra không đổi. Test so với chép thường ở 20 độ lệch và 12 cỡ. Cờ `LLMK_GPU_STAGE_NT` mặc định bật; đặt 0 để về `memcpy`.

**NT45** (SHA `6a327e74930819af`):
- fmt, Clippy, ARM và limits qua.
- HC0 0/14, m5 12/12 SHA.

**A/B, 5 cặp, cùng binary** (`v3_1213/nt45/ab.out`, prefill tok/s):

| Cờ | Từng lượt | Trung vị |
|---|---|---|
| tắt | 667,8 / 744,3 / 615,9 / 782,4 / 762,4 | 744,3 |
| bật | 788,8 / 800,7 / 784,4 / 788,7 / 780,3 | **788,7** (+6,0%) |

Bản bật thắng 5/5 cặp và ổn định hơn hẳn (780–801 so với 616–782).

### Chép trước expert lớp kế (Claude, PF47 bỏ, PF48)

PF43 hỏng vì DMA chép trước chiếm copy engine trên chính stream tính. Lần này việc chép chạy trên một luồng phụ với stream riêng. Luồng phụ có vòng 4 buffer ghim, mỗi lúc chỉ giữ tối đa 4 lệnh chép đang chờ, nên các lệnh chép nhỏ của attention không phải xếp sau cả lớp expert. Luồng phụ chép vào buffer ghim bằng `copy_stream` (như NT45).

**Đo trong lúc chạy.** Chép trước đủ 256 expert một lớp (453–522 MB) mất 68–110 ms, tức chỉ khoảng 6 GB/s. Đo riêng (`upload_bandwidth`, `register_bandwidth`) thì DMA đạt 12,6 GB/s. Ngay cả khi RAM đã ghim (không phải chép vào buffer), lúc chạy vẫn chỉ khoảng 7–9 GB/s, nên giới hạn nằm ở việc chung băng thông với attention, không phải ở số luồng chép. Đổi 2–8 luồng chép hay vòng 4–8 buffer chỉ xê dịch vài phần trăm. Vì vậy chép trước cả lớp làm luồng chính phải đợi tổng cộng khoảng 0,8 s. Giới hạn số expert mỗi lớp (một lượt mỗi mức, bản PF47):

| Số expert chép trước mỗi lớp | 96 | 128 | 160 | 192 | 256 |
|---|---|---|---|---|---|
| Prefill (tok/s) | 876 | 896 | 890 | 858 | 849 |
| Luồng chính đợi tổng (ms) | 21 | 49 | 206 | 471 | ~800 |

**PF47 (bỏ).** Bản đầu giữ (`hold_expert`) expert lớp kế ngay cuối lớp trước, nên sổ cache ghi chúng sớm hơn, kể cả khoảng 10% expert rốt cuộc không dùng. Kiểm HC0 lệch 2/14 (`tail128`, `tail128-pin`): 128 token cuối nạp từng token, nên kết quả phụ thuộc expert nào còn trên card. m5 vẫn trùng 12/12.

**PF48.** Luồng phụ chép vào một vùng VRAM riêng ngoài cache expert (khoảng 260 MB cho 128 expert). Sổ cache không đổi gì: tới MoE lớp kế, expert vẫn là cache trượt và được cấp ô, chọn nạn nhân, ghi dấu LRU như cũ. Chỉ có lệnh chép vào ô đi từ vùng này (`cuMemcpyDtoDAsync`, device → device) thay vì từ RAM. Lô mới chỉ ghi đè vùng sau mọi lệnh đọc vùng đã xếp trên stream chép. Nếu không cấp được vùng thì bỏ qua, không đẩy expert khỏi cache. Hết lô prefill thì trả vùng. Mọi cổng kiểm đều đặt `LLMK_GPU_EXPERT_CAP` tối đa 2048, nên VRAM còn khoảng 450 MB. Ở cấu hình mặc định không giới hạn, vùng này làm cache trong prefill nhỏ đi khoảng 130 ô.

Cờ: `LLMK_GPU_PREFETCH` (bật; đã bỏ ở đợt dọn cờ 2), `LLMK_GPU_PREFETCH_MAX` (128), `LLMK_GPU_PREFETCH_RING` (4).

**PF48** (SHA `1bb29e9173ef660c`):
- fmt, Clippy, ARM và limits qua; 240 test qua.
- HC0 0/14 (kể cả `tail128`), m5 12/12 SHA.

**A/B, 5 cặp, cùng binary** (`v3_1213/pf48/ab.out`, prefill tok/s):

| Cờ | Từng lượt | Trung vị |
|---|---|---|
| tắt | 761,2 / 818,0 / 785,8 / 796,3 / 654,4 | 785,8 |
| 128 expert (mặc định) | 879,7 / 884,7 / 860,3 / 862,5 / 857,2 | **862,5** (+9,8%) |
| 112 expert | 771,3 / 877,3 / 884,3 / 859,9 / 789,3 | 859,9 |
| 160 expert | 744,7 / 861,7 / 824,0 / 854,5 / 792,9 | 824,0 |

Mức 128 thắng bản tắt 5/5 cặp và ổn định nhất. Gen 38,6–40,6 tok/s, ngang bản tắt.

**Khoảng card rảnh còn lại** (PF47B, kprof, khoảng 1,82 s): đầu MoE mỗi lớp `moe_gain_b → q4gemv2b` 429 ms (kernel expert nguội đợi DMA của toàn bộ expert nguội), host bận lúc attention khoảng 360 ms (`gemv_tile2 → dequant_fast` 216, `mma_proj_t64 → hcb_comb` 90, `hcb_comb → dequant_split` 50), đầu prefill (PLE) khoảng 420 ms, `mma_proj_t128 → conv_rows` 129 ms, giữa MoE đợi DMA khoảng 184 ms.

### Ghim RAM tự động (Claude, PIN49)

`LLMK_GPU_PIN_RAM` mặc định đổi từ tắt sang `auto`:
- chỉ ghim khi mọi expert đã nạp vào RAM (preload); máy ít RAM chạy LRU nên không đổi gì;
- ghim tối đa nửa RAM vật lý, phần còn lại Windows vẫn đẩy ra đĩa được khi ứng dụng khác cần;
- RAM trống lúc nạp xong dưới 2 GiB thì không ghim và in một dòng báo.

Đặt số GiB để tự chọn mức, `0` để tắt. Trên máy đo (32 GB, `--ram 24GiB`), RAM trống sau khi nạp chỉ còn 1,8 GiB nên `auto` không ghim, tốc độ như PF48. Người dùng chọn giữ ngưỡng 2 GiB. Nhánh ghim theo nửa RAM chưa chạy trên máy này.

**PIN49** (SHA `a6d12f90ab3c8770`): fmt, Clippy, ARM và limits qua; 240 test qua. HC0 0/14 (`accept2.sh` đặt `LLMK_GPU_PIN_RAM=0` cho các cấu hình không ghim), m5 12/12 SHA.

### Attention chạy trong lúc tính indexer, event riêng cho expert chép trước (Claude, PJ51)

Kprof trên main (PF48 + PIN49) chỉ ra ba khoảng card rảnh lớn: đầu MoE `moe_gain_b → q4gemv2b` 441 ms, đầu prefill (PLE) khoảng 440 ms, và `gemv_tile2 → dequant_fast` 204 ms (khoảng 20 ms mỗi lớp attention). Đo trong code: ở mỗi lớp attention, CPU mất khoảng 3 ms lập block indexer và 12 ms chấm điểm 1.951 hàng. Suốt lúc đó card không có việc.

**Tách attention theo hàng** (`LLMK_GPU_ATTN_SPLIT`, mặc định bật). Hàng nằm dưới `top-k` vị trí (2.048 hàng đầu của lô đầu) không cần indexer chọn block. `dense_batch` xếp trước phần bung trọng số và các tile của những hàng này, rồi mới để CPU chấm điểm các hàng còn lại. `attention_dense` nhận thêm khoảng hàng (`fresh`, `from`, `upto`), nên một lớp có thể xếp qua hai lần gọi. Thứ tự kernel trên stream giữ nguyên, nên logits trùng bit. Bản đầu (AS50) truyền con trỏ norm bằng 0 ở lần gọi thứ hai và lỗi `CUDA_ERROR_ILLEGAL_ADDRESS`; lần gọi sau giờ tra lại `pinned_vec`.

**Event riêng cho expert chép trước** (`LLMK_GPU_PREFETCH_LATE`, mặc định bật). Ở PF48, lần lấy expert chép trước đầu tiên phải join luồng phụ, và stream chép đợi event `finish` của cả lô 128 expert. Giờ luồng phụ ghi một event sau DMA của từng expert và báo tiến độ qua `Condvar`. `prefetch_take` chỉ đợi đúng expert đó. Vùng chép trước được trả sau `prefetch_drain`, tức là đồng bộ cả stream chép lẫn stream phụ. Khi cờ bật, slot RAM nguồn được thả sau đường trượt thay vì trước.

A/B 5 vòng xen kẽ, cả ba bên ghim RAM 16 GiB (`LLMK_GPU_PIN_RAM=16`):

| Bên | Prefill (tok/s) | Trung vị |
|---|---|---:|
| PIN49 (main) | 927,6 / 940,8 / 908,3 / 925,0 / 943,3 | 927,6 |
| PJ51 | 987,5 / 976,2 / 980,8 / 976,8 / 965,7 | **976,8** |
| PJ51, `ATTN_SPLIT=0` | 937,3 / 780,9 / 947,9 / 933,1 / 946,0 | 937,3 |

PJ51 thắng cả 5 vòng. Phần lớn mức tăng đến từ tách attention; event riêng chỉ thêm khoảng +1%. Vòng 780,9 là nhiễu.

**Chỉ mục LRU** (`LLMK_GPU_EXPERT_LRU_INDEX=1`, chưa đổi mặc định). A/B 4 vòng trên PIN49: 944 so với 930 (+1,5%, thắng 4/4). Lúc prefill, mỗi lần trượt cache quét LRU toàn bộ mất khoảng 115 ms (`ins_scan_ms`). Mặc định vẫn `0`, vì `docs/PREFILL_1000.md` ghi decode prompt lặp chậm 1,6% khi bật.

**Đọc hàng PLE.** Gom hàng PLE đọc 21.774 + 18.747 hàng mất 214 + 155 ms. Một script Python 48 luồng đọc 40.000 hàng 88 byte ngẫu nhiên mất 214–284 ms, nên phần đọc đã gần trần IOPS của SSD. Muốn bớt thì phải chồng nó lên việc khác, không phải đọc nhanh hơn.

**PJ51** (SHA `12a39398`): fmt, Clippy, ARM và limits qua; 240 test qua. HC0 0/14, m5 12/12 SHA.

### Gate/beta DeltaNet theo cửa sổ (Claude, GW56)

Kprof trên CL53 (`1380cdb`, ghim 16 GiB, span 4,21 s, tổng kernel 2,83 s) còn khoảng 1,38 s card rảnh:

| Khoảng rảnh | ms | Nguyên nhân |
|---|---:|---|
| Đầu prefill, lớp 0–1 (`→ q4gemmr`, `→ dequant_split`) | ~400 | gom 40.521 hàng PLE |
| `moe_gain_b → q4gemv2b` | 368 | đầu MoE mỗi lớp: chép expert nguội |
| `mma_proj_t128 → conv_rows` | 118 | DeltaNet: host tính gate/beta |
| `mma_proj_t64 → hcb_comb` | 84 | đầu lớp attention |
| DMA giữa MoE, các khoảng nhỏ | ~250 | |

Ở mỗi lớp DeltaNet, `dense_ba` đọc `ba` của cả lô về host. Host tính `softplus`/`sigmoid` cho 3.999 × 64 phần tử (CRT `expf`/`logf`, khoảng 14 ms một luồng, 3,5–4,5 ms trên pool), rồi mới xếp cửa sổ đầu. Trong lúc đó card chỉ có phép chiếu cửa sổ đầu để chạy. Giờ `dense_delta` nhận closure `gb(t0, dst)` và gọi nó cho từng cửa sổ 512 token, ngay sau khi xếp phép chiếu của cửa sổ đó. gb của cửa sổ ghi đè `ba` của chính cửa sổ ấy. Card chạy cửa sổ trước trong lúc host tính cửa sổ sau, nên chỉ còn phải đợi gb của cửa sổ đầu. Mỗi phần tử vẫn tính bằng đúng hàm cũ, nên kết quả trùng bit; khúc pool giảm từ 128 xuống 32 token để một cửa sổ chia được 16 tác vụ.

A/B 5 vòng xen kẽ, ghim RAM 16 GiB:

| Bên | Prefill (tok/s) | Trung vị |
|---|---|---:|
| CL53 (main) | 979,4 / 949,1 / 972,2 / 969,5 / 939,6 | 969,5 |
| GW56 | 980,0 / 991,1 / 993,5 / 987,7 / 984,8 | **987,7** |

Tỷ lệ từng cặp 1,001 / 1,044 / 1,022 / 1,019 / 1,048, thắng cả 5. Tốc độ sinh không đổi (38,7 → 39,6).

**GW56**: fmt, Clippy, ARM và limits qua; 240 test qua. HC0 0/14, m5 12/12 SHA.

**Đã thử, bỏ (cùng đợt):**

- **Ghim theo thứ tự mới** (`PN54`). Driver dừng ghim ở 15,05 GiB (7.393/10.240 expert), nên lớp 28–39 chép qua staging (9–16 ms mỗi lớp thay vì 1,5–5 ms). Bản thử ghim trước expert ID ≥ 128 (phần luồng chính tự chép) ở mọi lớp. Đầu MoE lớp 28–39 nhanh hơn, nhưng luồng chép trước (ID < 128) giờ chép staging nên không kịp ở lớp 18–38. Tổng thời gian chép nguội 227 → 254 ms; A/B trung vị 0,99 (0,94–1,06).
- **Warm theo chỗ thật của cache** (`WK54X`, `WK55X`). Trong prefill cache chỉ có 2.159–2.164 ô (vùng chép trước và workspace chiếm VRAM) thay vì 2.719. Giữ sớm hay chọn warm theo số ô thật đều không nhanh hơn: `warm_up` 1.489 → 1.250 hoặc 1.712, prefill 954–973 so với 961–968.
- **Ghim theo (expert, lớp), chép trước ID cao** (`PH57`, sau GW56). Đầu dò host cho thấy FFN lớp 28–39 (RAM không ghim) mất 55–83 ms so với khoảng 35 ms ở lớp đã ghim, vì luồng chính chép expert qua staging. Bản thử ghim ID thấp ở mọi lớp và cho luồng chép trước lấy ID cao trước, để phần staging nằm ở luồng phụ. A/B 10 cặp so với GW56: 1,006 / 0,998 / 1,021 / 1,016 / 1,015 rồi 0,999 / 1,006 / 0,934 / 1,010 / 0,991, lợi dưới 1% và không ổn định. Patch lưu ở `v3_1213/ph57/ph57.patch`.
- **Khoảng rảnh trước `hcb_comb` ở lớp attention** (khoảng 85 ms, 10 lớp) vẫn còn khi tắt chép trước (`LLMK_GPU_PREFETCH_MAX=0`: 86 ms), nên không do DMA chép trước chiếm copy engine. Host gọi combine ngay sau đường trượt, chưa rõ card đợi gì; cần đo bằng event.
- **Gom PLE nhanh hơn.** Bảng `per_layer_token_embd` là 160 triệu hàng 88 byte (14 GB) chọn bằng băm n-gram, nên 40.521 lần đọc ngẫu nhiên là trần IOPS của SSD (đo 100–107 nghìn IOPS, có hay không đệm, 16–256 luồng). Khoảng ~350 ms này chỉ bớt được nếu có việc khác cho card làm trước lớp 1.

### Hướng qua cổng KL: expert sẵn sàng xếp trước (Claude, RF58, bỏ)

Chủ dự án chọn thử hướng không trùng bit, nghiệm thu bằng cổng KL v2. Bản đầu (`LLMK_GPU_MOE_READY_FIRST`, kernel mới `moe_mix_seg_add`) đổi thứ tự trong MoE:
1. Xếp trước GEMM của expert nóng đã có trên card hoặc trong vùng chép trước.
2. Chép expert nguội.
3. Xếp expert nóng còn phải qua PCIe.
4. Expert nguội cộng dồn ở cuối thay vì ghi đè trước.

Kprof (cùng binary, bật/tắt cờ): khoảng rảnh `moe_gain_b → q4gemv2b` 373 ms biến mất (còn khoảng 34 ms ở chỗ khác), nhưng span gần như không đổi (4,17 s bật, 4,12 s tắt). Chờ DMA chỉ dời xuống giữa MoE, vì mỗi lớp phải chép đủ số byte qua PCIe trước khi tính xong. Chạy đơn với `LLMK_GPU_PREFETCH_MAX` 128/160/192 cho 942–1.009 tok/s so với 992–995 khi tắt cờ, trong vùng nhiễu. Không chạy cổng KL vì không có lợi; patch lưu ở `v3_1213/rf58/rf58.patch`.

Kết luận: MoE prefill bị chặn bởi byte PCIe mỗi lớp, không phải thứ tự. Đòn bẩy lớn còn lại theo hướng KL là kernel MMA cộng dồn FP16 (thông lượng tensor gấp đôi trên GeForce Ada), đề bài cho Neon ở `v3_1213/gpt/neon-f16.md`.

### Hướng qua cổng KL: MMA cộng dồn FP16 cho projection (Neon, F16a, chưa ghép)

Neon viết họ kernel `mma_proj*_f16` (sinh bởi `gen_proj_f16.py`) sau cờ `LLMK_GPU_PROJ_F16ACC`. Kernel cộng dồn FP16 trong từng đoạn K rồi đổ sang bộ cộng FP32. Microbench nhanh hơn kernel FP32 28–48% (tới 41,5 TFLOPS), nhưng cổng KL v2 chặn gần hết phần lợi đó:

| Cấu hình (m5) | Bước vượt trần (≤ 60) | Prompt vượt TB (≤ 4) | Lỗi top-1 mới (≤ 8) | Kết luận |
|---|---:|---:|---:|---|
| Mọi projection, đoạn K 32 | 68,75 | 2,00 | 5 | TRƯỢT |
| Mọi projection, đoạn 128 | 82,25 | 6,50 | 7 | TRƯỢT |
| Giữ HC `hi·hi` ở FP32, đoạn 32 | 68,75 | 7,50 | 6 | TRƯỢT |
| Xả mỗi bước k=16, trừ HC `hi·hi` | 63,00 | 5,25 | 6 | TRƯỢT |
| k=16 chỉ cho qkv, shared_dn và `hc_lo` (F16a) | 56,50 | 2,25 | 8 | ĐẠT |

Phép chiếu HC tách số kiểu Dekker (`hi·hi` cộng phần hiệu chỉnh nhân 2⁻¹¹), nên hạng `hi·hi` phải cộng dồn FP32; bật FP16 cho hạng này làm số bước vượt trần tăng thêm khoảng 20.

F16a đạt cổng ở cả m5 lẫn m0. Khi tắt cờ, accept trùng 0/14 và m5 trùng SHA 12/12. Nhưng kprof chỉ giảm tổng kernel 41 ms (2,817 → 2,776 s), còn A/B 5 cặp với GW56 cho trung vị 1,02 (khoảng 0,94–1,14). Lợi nằm trong vùng nhiễu, và lỗi top-1 mới chạm đúng trần, nên chưa ghép. Patch lưu ở `v3_1213/f16/F16a.patch`. Bản MoE (`F16b`) dừng giữa chừng vì Neon hết quota.

### Nạp sẵn expert trong lúc đợi PLE (Claude, PW59)

Bản dò dòng thời gian TR59 ghi event có đo giờ quanh mọi lệnh chép expert (stream chép, luồng chép trước) cùng mốc với kernel. Trong 4,25 s span:

| Trạng thái | ms |
|---|---:|
| Card tính, bộ chép rảnh | 1.687 |
| Card rảnh, bộ chép bận (đợi chép) | 579 |
| Card và bộ chép cùng rảnh | 810 |

Khoảng cùng rảnh lớn nhất nằm ở đầu prefill: sau lớp 0, host đợi gom hàng PLE (181 ms), chạy GEMM PLE lớp 1, đợi tiếp (110 ms) rồi conv PLE trên CPU (119 ms). Suốt khoảng 410 ms đó PCIe không chép gì.

PW59 (`exp/ffn/prewarm.rs`) dùng khoảng này. Sau lớp 0, trong lúc gom PLE, host ghi sổ cache cho expert lớp 1, 2, … theo thứ tự ID vào các ô còn trống. Expert đã nằm trong vùng chép trước PF48 thì lấy từ đó, còn lại gom thành một lô giao luồng chép phụ chép thẳng vào ô (`PrewarmOps`, `drv/mem/prefetch/direct.rs`). Cuối pha PLE, stream chép đợi event cuối lô; host đợi DMA xong rồi thả slot RAM nguồn. Hai bản đầu cho thấy hai bẫy:

- Xếp DMA ngay trên luồng chính thì host bị chặn theo tốc độ DMA (khoảng 140 µs mỗi expert, 278 ms cho 1.949 expert), kéo dài pha PLE thêm khoảng 150 ms.
- `cap` tính lúc khởi tạo (khoảng 2.740) lớn hơn số expert VRAM thật chứa được (khoảng 2.170), nên nạp tới `cap` làm cache tự đẩy chính expert vừa nạp (`evict` tăng 2.360). Số ô trống giờ tính theo luật của `arena_slot` (sàn VRAM, chừa thêm 512 MiB).

Bản PW59C nạp 1.855 expert (lớp 1 tới khoảng lớp 7), host mất 58 ms, cuối pha PLE không phải đợi DMA. Không đẩy expert nào, nên sổ cache sau đó và kết quả như cũ: accept 0/14 lệch, m5 trùng SHA 12/12. A/B 7 cặp xen kẽ với GW56 (docs_4000, ghim 16 GiB), prefill: 977,8 / 1.003,8 / 987,2 / 846,9 / 999,3 / 990,1 / 992,3 → 1.019,1 / 1.009,1 / 1.008,2 / 1.020,4 / 1.018,6 / 1.020,0 / 1.005,7 tok/s. Thắng 7/7, trung vị 990,1 → **1.018,6 tok/s** (+2,9%; tỷ lệ cặp trung vị 1,021). Gen 41,0 so với 41,2.

Giới hạn: chỉ dùng ô trống, nên khi cache card đã đầy từ lượt trước (dùng nhiều lượt trong một tiến trình) thì không nạp gì.

### PLE lớp 1 trên card (Claude, PD61)

Đo trong tiến trình (bản dò `TR60G`), lô 3.999 token chia hai đoạn:

| Bước | ms |
|---|---:|
| Đọc hàng PLE đoạn 1 (21.774 hàng trượt) | 214–226 |
| Đọc hàng PLE đoạn 2 (18.747 hàng) | 160–174 |
| `PleRun::start`: đọc residual cả lô về host (131 MB) | 48–55 |
| Mỗi đoạn: GEMM key/value và chép về host | 58–66 |
| Mỗi đoạn: `pre_conv` trên CPU | 13–20 |
| Mỗi đoạn: conv + SiLU trên CPU | 41–58 |
| `finish`: ghi residual lên card | 20–25 |

Phần tính của đoạn 1 (khoảng 200 ms) dài hơn lần đọc đoạn 2, và phần tính của đoạn 2 cộng `finish` (khoảng 150 ms) nằm thẳng trước lớp 1. Card rảnh trong cả quãng này.

PD61 chuyển bước tính sang card (`gen_ple.py` → `ple.ptx`, `drv/ple.rs`, `rt/ple.rs`, `LLMK_GPU_PLE_DEV`, mặc định bật):

- GEMM key/value dùng `launch_q2_multi` như cũ, nhưng kết quả giữ trên card.
- `ple_gate`, `ple_norm`, `ple_conv` cộng thẳng vào residual của lô trên card.
- Lịch sử conv nằm trong một vòng `normed` trên card, chỉ đọc về `hist` hàng cuối.
- Không còn đọc và ghi 131 MB residual.

Để trùng bit, mỗi kernel giữ đúng thứ tự phép tính của bản CPU: `rms_norm` cộng tuần tự trên một luồng, nhân và cộng `.rn` không gộp FMA, `sqrt`/chia IEEE. `exp` tính bằng cùng công thức Taylor f64 với `math::exp_neg`. Có hai loại ca mà `exp_neg` gọi `x.exp()` của CRT: đối số ngoài (-87, 0], và kết quả f64 sát ranh giới làm tròn f32. Với các ca này, kernel ghi (chỉ số, đối số) vào danh sách khó. Host tính lại bằng `math::sigmoid`/`silu` rồi vá: cổng vá trước `ple_norm`, còn phần cộng của conv do `ple_fix` làm. Mỗi đoạn có khoảng vài trăm ca như vậy. Hai lần đọc nhỏ mỗi đoạn để lấy danh sách khó là chỗ đồng bộ duy nhất.

Kết quả:
- Trùng byte: accept 0/14 lệch, m5 trùng SHA 12/12.
- 240 test đạt. Fmt, Clippy, ARM và `limits` sạch.
- `ple_ms` giảm từ khoảng 600 xuống 450 ms.
- A/B 9 cặp xen kẽ với `MAIN60` (main có PW59), docs_4000, ghim 16 GiB, prefill tok/s:

| Bản | Cặp 1–9 | Trung vị |
|---|---|---:|
| MAIN60 | 793,0 / 971,9 / 973,0 / 969,5 / 980,5 / 980,8 / 960,1 / 966,2 / 955,3 | 969,5 |
| PD61 | 982,4 / 1.008,8 / 1.012,2 / 1.007,1 / 1.014,9 / 931,4 / 995,7 / 1.010,6 / 1.017,2 | **1.008,8** |

  PD61 thắng 8/9 cặp, trung vị +4,1%, tỷ lệ cặp trung vị 1,039. Lượt này máy có tải ngoài (Teams, trình duyệt), nên số tuyệt đối thấp hơn các lượt trước. Lượt A/B 7 cặp trước đó còn nhiễu hơn (cả hai bên có lượt dưới 800, gen chỉ 35 tok/s), nên đã bỏ.

Phần đọc hàng vẫn là nút thắt của quãng PLE. Trong tiến trình, đọc 40.521 hàng mất 360–400 ms, dù dùng 48 hay 128 luồng. Bài đo riêng ngoài tiến trình (`tools/rowbench.rs`) đọc 40.000 hàng ngẫu nhiên nguội mất 250 ms với 48 luồng và 186 ms với 128 luồng. Các cách đọc khác đều không nhanh hơn: đọc không đệm 4 KiB (317 ms), mmap không gọi `PrefetchVirtualMemory` (738 ms), mmap có gọi (290 ms). Chưa rõ vì sao đọc trong tiến trình chậm hơn.

### Thứ tự ghim theo cửa sổ chép trước (astra, PW14, chưa ghép)

Cờ `LLMK_GPU_PIN_WINDOW`: giữ ghim lớp 0–7, rồi ưu tiên ghim expert nằm ngoài lô chép trước, sau đó ghim xen ID chẵn/lẻ trong lô, ưu tiên các lớp cuối. Tổng số expert ghim không đổi (7.393/10.240, 14,04 GiB); chỉ đổi expert nào được ghim.

- Trùng bit: nghiệm thu HC0 lệch 0/14. Sau warm (cap 2048), cache trùng khoá, LRU và số byte với bản cũ; chỉ khác vị trí ô.
- Trace cap 2048: chờ DMA đầu MoE lớp 28–39 giảm từ 174 xuống 128 ms, và số lệnh staging ở các lớp này từ 435 xuống 0. Đổi lại, CPU mất 407 ms điền buffer chép trước ở lớp 8–27, nơi bản cũ không tốn gì. Chỗ chờ chỉ dời lên các lớp trước.
- A/B: 7 cặp nhưng chỉ 2 cặp sạch (gen ≥ 37) vì máy thiếu RAM. Cả hai cặp B đều chậm hơn: prefill −1,25% và −0,76%, gen −3,8% và −1,5%. Lượt đo lại bị ngắt để bench Qwen3.6; lượt sau không lấy được khoá GPU.

Không ghép. Khoảng chờ ở lớp 28–39 không đến từ thiếu cửa sổ chép trước, mà từ việc CPU nạp buffer staging không kịp trong thời gian ngắn của các lớp hồi quy. Muốn bớt phần này phải giảm số byte qua staging, chứ không phải đổi thứ tự ghim.

### Chốt cache card đầu decode, chỉ làm nóng phần đuôi (ND3, đã ghép)

Bản sửa lỗi Qwen3.6 lệch giữa các lần chạy, chi tiết ở [THIET_KE_DA_MODEL.md](THIET_KE_DA_MODEL.md). Đầu decode, card chỉ giữ phần đuôi nóng nhất của danh sách làm nóng, vừa sức chứa decode. Bước làm nóng không còn chép rồi đẩy ra, và vẫn đợi chép xong trong prefill.

- Trùng bit: Qwen4 nghiệm thu HC0 lệch 0/14, m5 trùng 12/12. Dump Qwen3.6 giống nhau qua mọi lần chạy.
- A/B với P01B, 3 cặp xen kẽ, `docs_4000`, trung vị: Qwen4 prefill 1.054 → 1.074 tok/s (+1,9%), sinh 41,9 → 40,2; Qwen3.6 prefill 1.273 → 1.317 (+3,5%), sinh 21,15 → 20,57.

### Nạp trước hai lớp và chép không qua bộ chép PCIe (IN1, 23/12/2026)

Prefill `docs_4000` tăng từ 1.068 lên **1.307 tok/s** (+22%), logits trùng từng byte. Đây là lần đầu vượt mốc 1.200.

Dòng thời gian của bản trước (`5258ccb`): trong 3,85 s, card rảnh 981 ms, cộng 170–220 ms làm nóng cache cuối lô. Bản mới còn rảnh khoảng 230 ms.

| Việc | Trước | Cách sửa |
|---|---:|---|
| Đợi chép expert nguội đầu mỗi MoE | 333 ms | `load_ahead`: cuối mỗi lớp, luồng phụ chép expert của hai lớp kế thẳng vào cache card, đè lên expert của lớp đã xong. MoE mỗi lớp chỉ đợi expert của lớp đó. |
| Đọc hàng PLE và tính PLE lớp 1 | 290 ms | Đọc nền cả lô ngay từ đầu prefill (`RowAhead`), chia 4 đoạn; hoãn trả vùng tạm, vì `cuMemFree` đợi mọi DMA đang chạy. |
| Làm nóng cache cuối lô | 170–220 ms | Giữ expert nóng ngay từ lớp đầu (`Heat::hottest`), và cấp đủ ô trước khi làm nóng: số expert phải chép lại giảm từ 1.070 xuống khoảng 540. |
| Cuối mỗi lớp attention | 91 ms | K/V mới về buffer ghim sau, host nối vào cache khi card đã có việc kế. |
| Chép residual đầu | 50 ms | Chép embedding một lần, card tự lặp cho 4 luồng HC. |

Bốn phát hiện quyết định phần lớn mức tăng:

- **Bộ chép PCIe là một hàng chung.** Lệnh chép nhỏ của stream tính (cổng DeltaNet, danh sách vị trí attention, kết quả router) xếp sau các lệnh chép expert. Hàng chép expert càng sâu thì card càng phải đợi, còn hàng nông thì expert tới muộn. Trong lô prefill, các lệnh nhỏ giờ đi bằng kernel `host_copy`, đọc và ghi thẳng RAM ghim. Riêng bước này đưa tốc độ từ khoảng 1.150 lên 1.310 tok/s.
- **Chép từ RAM thường giữ host lại** tới khi DMA xong: tổng 430–660 ms mỗi prefill. Lệnh từ 1 KiB trở lên giờ đi qua vòng khối ghim (`Bulk`).
- **Mỗi lệnh chép riêng tranh khoá driver** với luồng đang xếp kernel. Lúc card chạy DeltaNet, luồng phụ chỉ chép được 6,2 GB/s (đo riêng 12,2). Giờ expert của một lớp nằm liền trong một khối RAM và ghim theo khối (mất 1,0 s thay vì 2,1 s), và luồng phụ chỉ ghi event sau mỗi 16 MiB.
- **Đọc không đệm trong tiến trình bị Windows xếp hàng** khi file model đang được ánh xạ hoặc có trong page cache: 20.000 hàng mất 2.000 ms, so với 81 ms khi không ánh xạ. Vì vậy vẫn đọc hàng PLE có đệm.

**Đo.** RTX 4060, `docs_4000`, `--ram 22GiB`, 64 token sinh, các cặp xen kẽ, tok/s:

| Cấu hình | `5258ccb` | IN1 | Tỷ lệ từng cặp |
|---|---|---|---|
| Mặc định (ghim 14 GiB), 5 cặp | 1.072,5 / 1.067,9 / 1.067,8 / 1.068,0 / 1.066,7 | 1.312,1 / 1.306,7 / 1.299,7 / 1.309,1 / 1.304,4 | 1,217–1,226 |
| `LLMK_GPU_PIN_RAM=0`, 2 cặp | 935,4 / 935,7 | 1.231,5 / 1.169,2 | 1,317 / 1,250 |
| Prompt lặp, 2 cặp | 1.082,8 / 1.080,9 | 1.338,6 / 1.336,0 | 1,236 / 1,236 |

Tốc độ sinh không đổi (41,6 và 42,2 tok/s).

**Kiểm tra.** m5 trùng SHA 12/12, accept lệch 0/14 (kể cả LRU 8 GiB, cache card 128 và 300 ô, đuôi 128 token). Mọi test đạt, có test chép hai chiều qua `host_copy` và thứ tự các lớp nạp thẳng.

**Đã thử, không dùng:** chép trước 160–224 expert ở đường PF48 (chậm hơn 128), nạp trước 3–4 lớp (chép lại nhiều expert nóng hơn, không nhanh hơn), đọc PLE bằng 96–160 luồng (không nhanh hơn 48).

**Khi nào không áp dụng.** `load_ahead` cần mọi expert trong RAM (preload), cache card từ 1.024 ô, prompt từ 1.024 token và không có đuôi từng token. Các trường hợp khác đi đường PF48 như cũ. Chưa đo trên card lớn và Linux.

## Vì sao chưa tới 1.200 tok/s (trước IN1)

- **Kernel.** Kprof MAIN39 có tổng kernel 3.464 ms; K12c bớt thêm khoảng 190 ms, còn khoảng 3,27 s. Riêng phần này đã gần bằng ngân sách 3,34 s của mốc 1.200, nên kể cả card không nghỉ chút nào cũng chỉ quanh 1.200. Nhóm MoE (`mma_deq_grp`, `mma_dn`, `mma_gu_grp`, `mma_gu`, khoảng 1,25 s) là phần lớn nhất còn lại.
- **Card rảnh** khoảng 2,1 s trong span. Phần lớn là chờ chép expert: mỗi lớp cần 196–252 expert và không expert nào còn trên card, nên prefill luôn chép đủ 17,6 GB qua PCIe (khoảng 1,5 s ở 11,7 GB/s), chỉ chồng 52–57% với kernel.
- **Trần ghim RAM** của driver Windows (khoảng 15 GiB) để lớp 29–39 chép qua staging chậm hơn (khoảng 7,4 GB/s).

## Việc tiếp theo

1. **DMA là trần chính** sau K12d: kernel còn khoảng 2,75 s nhưng prefill vẫn quanh 4,5–5,5 s. astra hết hạn mức tới 20/12, nên hướng rút ngắn đoạn từ route tới DMA đầu tạm dừng.
2. **DMA**: dù có P12f/P12g, DMA vẫn chỉ bắt đầu sau khi có route, chồng khoảng 58% với kernel. Hướng tiếp: rút ngắn đoạn từ lúc có route tới DMA đầu và các khoảng ngắt khi nạp buffer staging (gợi ý của astra).
3. **MoE tile `TILE35`**: dùng lại khi DMA đã chồng kín dưới kernel; hiện MoE đợi DMA nên tile không lợi.
4. Để vượt 1.200 cần cả hai: kernel dưới khoảng 2,6 s **và** DMA chồng gần trọn dưới kernel. Nếu DMA vẫn là trần, hướng còn lại là giảm byte phải chép (ví dụ giữ lại expert dùng nhiều nhất giữa các lô), cần đo trước khi làm.
5. **Sau PF48** (khoảng 863 tok/s, cần 3,33 s cho 3.999 token): tổng kernel khoảng 2,64 s, nên trần khi card không nghỉ là khoảng 1.400–1.500 tok/s. Thứ tự làm tiếp: cho kernel expert nguội đợi theo từng nhóm thay vì cả lớp (429 ms), chồng phần host của attention lên kernel (khoảng 360 ms), rồi đầu prefill (khoảng 420 ms).

## Khoá nốt RAM của expert (23/12/2026, không merge)

`cuMemHostRegister` chỉ nhận khoảng 14 trong 19,5 GiB expert trên máy 32 GB. Đã thử khoá 4,25 GiB còn lại bằng `VirtualLock` để Windows không đẩy chúng ra đĩa. Decode `docs_4000`, tok/s, với một tiến trình chiếm 2 GiB (hai lượt đầu) hoặc 3,5 GiB (hai lượt sau) RAM trong lúc sinh:

| | Lượt |
|---|---|
| Không ghim | 49,9 / 49,3 / 50,4 / 36,9 |
| Ghim qua driver, như mặc định | 41,0 / 51,4 / 48,4 / 47,5 |
| Ghim và khoá hết | 47,7 / 46,4 / 45,0 / 46,1 |

Khi máy yên (300 token, 5 cặp), khoá hết cũng không hơn: trung vị 48,7 so với 50,8. Máy vẫn đọc 2.500–9.000 trang mỗi giây ở mọi cách, chỉ khác là trang của ai. Vì vậy không thêm vào.
