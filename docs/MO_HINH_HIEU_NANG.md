# Mô hình hiệu năng và lộ trình đa card

**14/12/2026.** Claude và GPT 6.3 astra (mức suy luận high, `codex exec` chỉ đọc) dựng tài liệu này qua hai vòng, mỗi bên đọc mã riêng rồi phản biện chéo. Công thức đếm từ mã, hằng số khớp từ số đo trên RTX 4060. Tài liệu thay phần decode của [CONG_THUC_TOKEN_GPU](CONG_THUC_TOKEN_GPU.md), vốn viết từ 12/12 trước G1–G4 và L16–L17.

Máy đo: RTX 4060 8 GiB (272 GB/s, PCIe 4.0 x8), i5-13400F, RAM 32 GB, Windows 11. Binary `I4c.exe` (logits trùng D5m), preload 24 GiB, context 4.352, prompt 4.000 token. "Prompt lặp" là `ids_4000.txt`, "văn bản thường" là `prompts/docs_4000.txt`. Log: `$HOME/llmk-opt/v3_1213/perf-1214/`, `cap-sweep/`, `gpt/prompt-14..15.md`, `gpt/plan-14..15.md`.

Mọi con số lợi ích ở đây là dự báo từ công thức, chưa phải kết quả A/B. Một thay đổi chỉ được nhận khi qua A/B 3 cặp và tiêu chí số học hiện hành (logits, KL prefill ≤ 0,0005, `gpu_matches_cpu` 44/44).

## 1. Decode

### 1.1. Đếm từ mã

Một token decode sau làm nóng cache, context 4K, cấu hình mặc định:

| Khối | Số lần/token | Launch/lần | Đợi card/lần |
|---|---:|---:|---:|
| HC | 81 | 4 | 0 |
| DeltaNet | 30 | 7 | 1 |
| Attention | 10 | 9 | 2 |
| MoE | 40 | 6 | 1 |
| PLE (lớp 1) | 1 | 2 | 3 |
| Combine cuối, residual đầu, HC cuối, LM head | 1 | 2 | 2 |
| **Tổng** | | **868** | **95** |

Hai tổng này trùng đúng `launch_n` và `sync_n` của profile. Trọng số đọc mỗi token khoảng 2,20 GB, tức 8,1 ms nếu đạt 272 GB/s.

### 1.2. Công thức đo được

Quét số expert trên card bằng `LLMK_GPU_EXPERT_CAP` (128 token, có profile). M là số expert trượt tính trên CPU mỗi token, h = 1 − M/320 là tỉ lệ trúng.

| C (expert trên card) | Văn bản thường: h · M · tok/s | Prompt lặp: h · M · tok/s |
|---:|---|---|
| 256 | 0,313 · 220 · 21,3 | 0,361 · 204 · 22,7 |
| 768 | 0,576 · 136 · 27,0 | 0,684 · 101 · 31,3 |
| 1.280 | 0,681 · 102 · 30,3 | 0,815 · 59 · 36,6 |
| 1.792 | 0,732 · 86 · 31,0 | 0,889 · 35 · 40,2 |
| 2.304 | 0,790 · 67 · 33,0 | 0,944 · 18 · 42,1 |
| 2.495 (mặc định) | 0,799 · 64 · 33,1 | 0,956 · 14 · 42,1 |

Hồi quy tuyến tính, đơn vị ms/token, sai số lớn nhất khoảng 0,8 ms:

```
T_lặp    = 21,49 + 0,108·M
T_thường = 22,76 + 0,109·M
M        = 320·(1 − h(C))
```

- **Độ dốc 108 µs mỗi expert trượt** gồm tính trên CPU, chép expert mới lên card và chờ. Phần này gần như không chồng được với việc khác, vì lớp l+1 cần đầu ra MoE của lớp l, kể cả phần CPU (`exp/ffn.rs::gpu_route_rest`).
- **Hệ số chặn chênh 1,27 ms** là phần gom hàng PLE từ ổ đĩa (mục 1.3). Nó nằm ngoài mọi bộ đếm của profile: wall trừ tổng các pha còn 0,92 ms/token ở prompt lặp và 2,16 ms ở văn bản thường.
- Ngay cả khi M = 0, công thức cho 44–47 tok/s có profile. Muốn đạt 60 tok/s phải giảm thêm khoảng 5–6 ms ở phần nền, không chỉ ở expert trượt.

Phần nền (hệ số chặn) chia theo profile và kprof (cận trên, gồm khoảng chờ trong cặp event):

| Hạng tử | ms/token | Ghi chú |
|---|---:|---|
| Kernel GPU | khoảng 18,4–18,8 | Đạt khoảng 44% băng thông biểu kiến trên toàn token |
| trong đó GEMV Q4 (`q4gemv2`, 190 lần) | 4,7 | 618 MB, khoảng 48% băng thông; riêng HC up 8192×256 là 1,2 ms |
| trong đó MoE gộp (`q4gemv2b`, `q6gemv2b`) | 4,0 | |
| trong đó GEMV Q6 gồm LM head | 3,1 | LM head 417 MB trong khoảng 1,65 ms, gần trần |
| trong đó kernel nhỏ (mix, combine, route, gdn2...) | khoảng 4 | sàn launch trên card |
| PLE lớp 1 (`ple_ms`) | 2,9 | `res_read` đồng bộ, hai GEMV key/value, `apply_kv` trên CPU, `res_write` |
| Gom hàng PLE | 0,9–2,2 | ngoài mọi bộ đếm |
| LM head và chọn token | 2,0 | |

Công thức vật lý để chuyển sang card khác (O là phần chồng lấp thật, nên tính theo đồ thị phụ thuộc chứ không bằng một hằng số):

```
T_dec = T_gather + T_host + Σ_k max(W_k/(η_k·B_vram), F_k/P_k)
      + 868·t_launch + 95·t_rt + T_cpu_expert(M) + T_dma − O
```

### 1.3. PLE: phát hiện mới

- Bảng `per_layer_token_embd.weight` có 160.003.584 hàng × 128, kiểu Q5_0, 88 byte mỗi hàng, tổng 14,08 GB. Đây là bảng băm n-gram: mỗi token tra 16 hàng (n-gram 2 và 3, mỗi loại 8 head).
- Hàng được đọc từng hàng một qua `session.gather_rows` → `row_cache` → `seek_read`. Ở chế độ preload là I/O có bộ đệm OS.
- Prefill gom tuần tự từng token (`exp/forward.rs:496–505`). Văn bản thường cần 40.521 hàng khác nhau, prompt lặp 2.512.
- ple_ms prefill là 5,61 s so với 1,79 s. Chênh 3,82 s / 38.009 hàng ≈ **100 µs mỗi hàng**, cỡ độ trễ một lần đọc ngẫu nhiên khi đọc từng hàng một.
- Đây là nguyên nhân chính khiến prefill có hai mức, khoảng 220 tok/s ở văn bản thường và 310 ở prompt lặp (mục 8 [PLAN_V3](PLAN_V3.md)). Dao động trên cùng một prompt vẫn chưa giải thích.
- `RowCache::evict_until` quét cả `HashMap` để tìm LRU. Khi cache đầy, mỗi lần trượt tốn thời gian tỉ lệ với số hàng trong cache.

## 2. Prefill

Phân rã hai lượt 3.999 ID, không bật kprof, đơn vị giây:

| Hạng tử | Lặp | Thường |
|---|---:|---:|
| PLE (gồm gom hàng) | 1,79 | 5,61 |
| HC | 1,95 | 1,92 |
| DeltaNet | 1,72 | 1,56 |
| Attention | 2,53 | 2,53 |
| MoE | 4,55 | 5,35 |
| Làm nóng cache | 0,52 | 0,68 |
| Chưa phân pha | 0,09 | 0,19 |
| **Tổng** | **13,14** (304 tok/s) | **17,84** (224 tok/s) |

```
T_pf = Σ_lô [ U·t_row + T_PLE,còn lại + Σ_lớp (T_HC + T_khối + T_MoE) ] + T_nóng
```

U là số hàng PLE phải đọc sau cache, t_row ≈ 100 µs. Số launch: 13.872 + 6A + 4R, với A là số nhóm expert chạy MMA và R là số cặp token–lớp còn expert nguội. Công thức cho đúng 82.222 (lặp) và 111.692 (thường).

Kprof prefill prompt lặp: kernel 7,00 s trong khoảng 11,90 s. Hai kernel chưa dùng Tensor Core chiếm gần nửa:

| Kernel | Giây | Việc |
|---|---:|---|
| `part_rows` | 1,68 | lõi attention FP32 |
| `q4gemm8` | 1,65 | HC theo lô, không MMA |
| `mma_proj`, `mma_gu`, `mma_dn` | 1,51 | chiếu DeltaNet/attention và expert, đã MMA |
| `gemv_rows`, `dequant`, `recur_rows` | 0,95 | router/shared, giải lượng tử expert, hồi quy DeltaNet |

Expert chép lên card khi prefill: blob được đệm tới 2.039.808 byte, tổng 14,5 GB (lặp) và 18,9 GB (thường), cộng 4,5–5,0 GB khi làm nóng. Ở PCIe 4.0 x8 hiệu dụng 12–13 GB/s, riêng chép đã cần 1,1–1,5 s.

Cận dưới thô cho 4K trên 4060: FLOP khoảng 24 TFLOP (khoảng 1 s) và chép khoảng 1,2 s. Nếu chồng được hai việc thì cỡ 1,5–2 s, tức bản hiện tại chậm hơn khoảng 7–9 lần. Không thể coi toàn bộ khoảng card rỗi là lấy lại được, vì trong đó có DMA, gom việc trên host và đồng bộ.

## 3. Nút thắt và giải pháp

D là ms/token decode, P là giây trên 4K prefill. Lợi ích không cộng cơ học được: các mục 3, 8, 9, 10 có phần thời gian giao nhau.

| # | Thay đổi (hạng tử giảm) | Lặp | Thường | Rủi ro, nghiệm thu |
|---|---|---:|---:|---|
| 1 | Prefill: gom hàng PLE cả lô, khử trùng, sắp theo offset, đọc song song hàng đợi sâu (U·t_row → U/IOPS) | P 0,1–0,4 | **P 2,3–3,3** | **Đã làm (14/12):** gom 4,6 → 0,6 s, prefill 209–223 → 292 tok/s, logits trùng byte ([PLE_GOM](PLE_GOM.md)) |
| 2 | Decode: đọc 16 hàng PLE song song ngay khi có token (T_gather) | D 0–0,1 | D 0,6–1,0 | **Đã làm (14/12):** nhóm luồng bền, decode văn bản thường 36,0 → 37,6 tok/s ([PLE_GOM](PLE_GOM.md)) |
| 3 | PLE: gộp key/value một lần đợi (`gemv_many`), xếp sớm trước lớp 0 | D 0,15–0,6 | D 0,15–0,6 | Thấp. Logits trùng byte |
| 4 | Prefill: chồng chép expert với MMA theo nhóm, hai vùng giải lượng tử luân phiên | P 0,35–0,8 | P 0,45–1,0 | Trung bình: event, vòng đời slot, bảng expert |
| 5 | Expert CPU: lượng tử activation Q8_K một lần cho gate/up, chia task lại (giảm 108 µs·M) | D 0,17–0,43 | D 0,57–1,44 | Thấp nếu giữ byte activation |
| 6 | HC theo lô dùng MMA (`q4gemm8` 1,65 s) | P 0,8–1,3 | P 0,8–1,3 | Cao, FP16. Quét KL từng lớp |
| 7 | Attention prefill theo tile, dùng chung KV giữa các query head (`part_rows` 1,68 s) | P 0,48–0,84 | P 0,48–0,84 | Cao. Causal, sparse, KL quanh mốc 2.048 |
| 8 | Kernel HC up riêng cho K=256, gộp mix; chỉnh GEMV theo shape | D 0,4–0,8 | D 0,4–0,8 | Giữ thứ tự cộng |
| 9 | `apply_kv` lên card, bỏ đọc/ghi residual ở lớp 1 | D 0,7–1,45 | D 0,7–1,45 | Cao: RMS, sigmoid, SiLU trên GPU đổi làm tròn. Giữ nguyên đường CPU, kiểm KL, top-1, cuộn `ple_hist` (D5) |
| 10 | CUDA Graph cho đoạn chỉ có GPU (HC, DeltaNet) sau khi đã gộp kernel | D 0–1,0 | D 0–1,0 | Địa chỉ trong Graph, chi phí tạo |

Ghép lại, nếu các mục đạt giữa khoảng ước tính, trên 4060:

| | Hiện tại | Sau 10 mục (dự báo) |
|---|---:|---:|
| Decode văn bản thường | 35–36 tok/s | khoảng 39–43 |
| Decode prompt lặp | 43–44 | khoảng 47–52 |
| Prefill văn bản thường | 224 | khoảng 290–350 |
| Prefill prompt lặp | 304–315 | khoảng 350–410 |

Mốc 60 tok/s decode văn bản thường chưa có đường đi bằng tối ưu cục bộ. Cần thêm đoán nhiều token: khối MTP `blk.40` có sẵn trong file nhưng chưa dùng. Theo ước tính của GPT ở vòng trước, với chi phí lượt kiểm hiện tại thì phải nhận khoảng 88% token đoán mới hòa vốn. Đó là việc nghiên cứu riêng (mục 12 PLAN_V3).

Kỹ thuật nền đã công bố phải ghi nguồn khi dùng: CUDA Graphs, chồng truyền dữ liệu với kernel, FlashAttention, dạng chunkwise của gated delta rule, speculative decoding. Thiết kế phải bám arena, event và thứ tự cộng của llmk, không chép mã dự án khác.

## 4. Chạy trên nhiều card

### 4.1. Giả định phần cứng trong mã

| Giả định | Hậu quả trên card khác |
|---|---|
| Một module PTX ghép 5 file, header `.version 7.5 .target sm_80` (`drv/ffi.rs:243–268`), có `mma.sync.m16n8k16` | **Không chạy GPU** trên Turing (RTX 20xx, GTX 16xx) và cũ hơn: cả module không nạp được, không chỉ phần MMA |
| Nạp `nvcuda.dll` bằng `LoadLibraryW`, `cfg(not(windows))` trả `None` | **Linux không có GPU**, chỉ chạy CPU |
| Chỉ device 0, không gọi `cuDeviceGetAttribute` | Máy nhiều GPU có thể chọn nhầm card; runtime không biết số SM, L2, compute capability |
| Split-K attention 64 vị trí, tối đa 8; GDN decode 32 CTA; tile 256; `MULTI_TILE 8`; `BLOCK 128` | Chạy đúng nhưng card nhiều SM (3090: 82, 4090: 128) thiếu khối, kém hiệu quả |
| Batch 4.096, dense stage 7, window 512, `ADMIT 16`, 16 slot chép, vùng đệm 8 MiB | Chỉnh trên 4060 + WDDM; card 6 GB dựa vào nhánh hạ stage khi OOM (mục 6 PLAN_V3) |
| `RESERVE` 64 MiB, sức chứa expert theo VRAM trống mỗi lần chèn | Đã thích nghi theo VRAM, nhưng chưa có ngân sách theo context |
| Expert ngoài card nằm trong RAM; bảng PLE 14 GB đọc từ ổ | Máy 16 GB RAM, ổ SATA hoặc HDD sẽ chậm hẳn ở expert trượt và ở PLE |

Không có chỗ nào bắt buộc đúng 24 SM, L2 24 MB hay 8 GiB. Phần gắn với 4060 là các tham số chỉnh tay và việc chọn kernel cố định.

### 4.2. Lộ trình theo pha

| Pha | Việc | Xong khi |
|---|---|---|
| P0 | Đọc thuộc tính card (`cuDeviceGetAttribute`: compute capability, SM, L2, VRAM), chọn device theo chỉ số/UUID, log byte DMA thật và thời gian gom PLE | Profile phân được ≥ 95% wall time |
| P1 | Tách PTX: module cơ sở `sm_75` (GEMV, attention, prefill không MMA) và module MMA `sm_80` chỉ nạp khi card hỗ trợ | **RTX 20xx chạy được GPU** |
| P2 | Tách lớp nạp driver: Windows `nvcuda.dll`, Linux `libcuda.so.1` qua `dlopen/dlsym`, cùng bảng hàm và mã lỗi | **Linux chạy được GPU** |
| P3 | Lập ngân sách VRAM theo context: KV, đỉnh cấp lại KV, vùng tạm prefill, checkpoint, chừa an toàn; tự hạ batch/window trước khi OOM | Card 6 GB chạy ổn định ở 4K và 32K |
| P4 | Tự chỉnh split, tile, grid, pool CPU, ngưỡng nhận expert theo UUID card, driver, context, RAM (mở rộng `llmk tune`) | Cấu hình chọn được phải thắng A/B và qua kiểm số học |
| P5 | Biến thể kernel theo kiến trúc: MMA `m16n8k8` cho Turing, biến thể Ampere/Ada/Hopper/Blackwell | Chỉ giữ biến thể thắng A/B |

```
C = min(10240, ⌊(V_trống − W_ghim − KV(ctx) − S_đỉnh − R) / 2.039.808⌋)
```

### 4.3. Dự báo theo card

Giả định: cùng CPU và RAM, preload, Windows, context 4K, greedy, có profile, **chưa** áp dụng các mục ở phần 3. Mô hình:

```
T_dec ≈ a − 12 + 12/r + 0,108·M(C)        a = 21,49 (lặp) hoặc 22,76 (thường)
T_pf,lặp ≈ 6,14 + 7,00/r − δ      T_pf,thường ≈ 10,35 + 7,49/r − δ      δ = 0–1,2 s
```

- r là tốc độ hiệu dụng của phần GPU so với 4060, giả định: 3060 là 1–1,25; 4070 là 1,3–1,8; 3090 là 1,6–2,6; 4090 là 2–3,5.
- 12 ms là phần decode giả định co giãn theo card; phần còn lại (PLE, gom hàng, host, đồng bộ) không co giãn.
- Với C > 2.495, M(C) là ngoại suy: M(C) = M₂₄₉₅·(C/2495)^(−p), p = 0,45–1,35 cho văn bản thường, 1–2,8 cho prompt lặp. Độ bất định cao vì chưa đo được h(C) ngoài 2.495 trên máy này.

| GPU | C dự kiến | Decode lặp | Decode thường | Prefill lặp | Prefill thường |
|---|---:|---:|---:|---:|---:|
| RTX 4060 8 GB (đo, có profile) | 2.495 | 42 | 33 | 315 | 221 |
| RTX 3060 12 GB | 4.200–4.700 | 45–52 | 35–43 | 304–356 | 224–252 |
| RTX 4070 12 GB | 4.200–4.700 | 51–61 | 39–49 | 347–433 | 248–292 |
| RTX 3090 24 GB | 9.500–10.240 | 58–71 | 45–61 | 380–524 | 266–332 |
| RTX 4090 24 GB | 9.500–10.240 | 63–77 | 49–66 | 415–576 | 284–354 |
| RTX 2080 Ti 11 GB, sau P1 | 3.700–4.200 | 39–54 | 32–44 | 100–220 | 80–170 |
| Laptop RTX 4050 6 GB | 1.100–1.600 | 24–35 | 21–29 | 199–278 | 158–209 |
| Laptop RTX 4060 8 GB | 2.000–2.495 | 32–43 | 27–34 | 236–304 | 183–224 |

- Hiện 2080 Ti chưa chạy được GPU. Số prefill của Turing chỉ là định hướng vì chưa có MMA cho kiến trúc này.
- Laptop phụ thuộc mạnh vào công suất GPU và CPU.
- Trên card 24 GB, prefill lần đầu vẫn phải chép expert lên card: bảng expert khởi tạo rỗng (`gpu/rt.rs:161`) và mọi expert routed đi qua đường gom (`drv/moe.rs:500–506`). Lợi thế đầy đủ chỉ có khi dùng lại decoder, vì cache giữ qua `reset` (`decoder.rs:302–316`).

Trên card 24 GB, nút thắt chuyển sang PLE, host, đồng bộ và kernel nhỏ: những hạng tử không nhanh lên theo card. Trên card 6 GB, expert trượt, VRAM và PCIe chi phối. Muốn chạy trơn trên nhiều card, thứ tự đúng là: P0–P2 để chạy được, mục 1–3 vì không phụ thuộc card, rồi P3–P4.
