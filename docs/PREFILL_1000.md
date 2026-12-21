# Kế hoạch prefill trên 1000 tok/s (14/12/2026)

Mục tiêu do chủ dự án đặt: prefill trên 1000 tok/s, tức 4.000 token trong dưới 4,0 s. Hiện `P4.exe` mất khoảng 13,7 s cho 3.999 ID văn bản thường (292 tok/s, RTX 4060 8 GiB, RAM 24 GiB). Kế hoạch dưới đây do Claude và GPT 6.3 astra cùng lập (GPT vòng 4: `$HOME/llmk-opt/v3_1213/gpt/plan-17.md`, chỉ đọc mã và log). Hai bên cùng đánh giá như sau:
- mốc 400 tok/s khả thi;
- mốc 600 tok/s có cơ sở kỹ thuật;
- mốc 1000 tok/s là mục tiêu nghiên cứu, chưa thể cam kết trên 4060.

## Thời gian hiện tại theo pha

Số đo lấy từ profile P1 và kprof văn bản thường (`acc-p1/prof-docs.err`, `perf-1214/kp-docs.err`). Riêng phần gom PLE đã được P4 giảm thêm. Cột ngân sách là mức mỗi pha phải đạt để tổng xuống 3,9 s. Đó là yêu cầu thiết kế, chưa phải dự báo.

| Pha | Hiện tại (s) | Kernel đáng chú ý | Ngân sách (s) |
|---|---:|---|---:|
| PLE và khởi tạo residual | 1,53 | gom hàng 0,6 trên host; đọc/ghi residual từng token | 0,50 |
| HC (80 lần mỗi token) | 1,92 | `q4gemm8` 1,65, chưa dùng Tensor Core | 0,32 |
| DeltaNet (30 lớp) | 1,61 | `recur_rows` 0,26 | 0,70 |
| Attention (10 lớp) | 2,54 | `part_rows` 1,68, lõi FP32 | 0,61 |
| MoE, kể cả chép expert | 5,42 | expert 1,03; chép 18,9 GB mất khoảng 1,5 s | 1,55 |
| Làm nóng cache | 0,66 | chép thêm 5,0 GB | 0,10 |
| Khác | 0,17 | | 0,12 |
| **Tổng** | **13,85** | kernel 7,49 | **3,90** |

Cận tính toán lý tưởng của cả prompt chỉ khoảng 1 s: khoảng 24 TFLOP, giả định khoảng 30 TFLOPS MMA FP16 tích lũy FP32. Phần còn lại là thời gian chép, launch, đồng bộ và kernel chưa hiệu quả.

Đếm launch từ mã ra đúng 111.692, khớp profile. Trong đó 97.820 lần đến từ hai nhánh expert:
- 6.454 nhóm expert nóng, mỗi nhóm 6 launch;
- 14.774 cặp token–lớp còn expert nguội, mỗi cặp 4 launch.

MoE khó nhất. Mỗi lớp chỉ có 38,8 ms ngân sách, mà riêng việc chép trung bình 471 MB expert đã mất 36–39 ms. Vì vậy gần như mọi phép tính expert phải chạy chồng lên lúc chép.

## Thứ tự làm

Lợi ước tính tính bằng giây trên 4K văn bản thường. Các khoảng có phần giao nhau.

| # | Thay đổi | Lợi (s) | Rủi ro |
|---|---|---:|---|
| 1 | Residual theo lô: ghi residual đầu và đọc/ghi residual quanh PLE một lần cho cả lô, thay vì 3.999 lần đọc kèm đồng bộ (`exp/forward.rs`) | 0,3–0,7 | Thấp, logits phải trùng từng byte |
| 2 | Expert nguội theo nhóm: gom theo shape, chạy một kernel GEMM theo nhóm (grouped GEMM), bảng token phẳng, ghi thẳng output, bỏ 14.774 lần chép DtoD (`exp/ffn.rs`, `gpu/drv/moe.rs`) | 0,7–1,4 | Trung bình: giữ thứ tự cộng, không dùng atomic |
| 3 | HC theo lô dùng MMA, giải lượng tử một lần (`gpu/drv/hc.rs`) | 1,0–1,4 | Cao: FP16 qua 80 lần HC |
| 4 | Attention theo tile kiểu FlashAttention, KV dùng chung giữa các query head (`attention_rows.ptx`) | 0,9–1,4 | Cao: mask nhân quả, sparse sau 2.048 |
| 5 | Chép expert chồng lên lúc tính: hai vùng staging ghim, event theo nhóm | 0,8–1,6 | Tuổi thọ buffer |
| 6 | Bỏ phần đệm blob expert, giữ suất expert nóng mỗi lớp, bớt chép lại khi làm nóng | 0,3–0,6 | Thấp |
| 7 | Chuẩn bị PLE lô sau trong lúc tính lô trước; `apply_batch` lên GPU nếu cần | 0,15–0,45 | Cao khi lên GPU |
| 8 | DeltaNet: bớt readback beta/gate, MMA projection hiệu quả hơn | 0,25–0,6 | Trung bình |
| 9 | DeltaNet tính theo khối (dạng chunkwise của gated delta rule) | 0,08–0,18 | Cao |
| 10 | CUDA Graph cho các đoạn đã cố định workspace | 0,05–0,25 | Thấp |

Đã làm (14/12): mục 1, 2, 5. Mục 3 và 4 đã làm theo cách khác với bảng: giữ FP32 và cùng bit với kernel cũ, không dùng MMA hay tile kiểu FlashAttention.
- HC: mỗi warp 4 hàng.
- Attention: một block cho 8 head cùng head KV.

Vì vậy KL không đổi. Đường MMA/FP16 cho HC và attention vẫn để ngỏ, nhưng sẽ phải kiểm KL lại. Xem mục Tiến độ.

Đạt 1000 tok/s cần tiết kiệm 9,7 s. Cộng thẳng đầu trên của cả mười mục, chưa trừ phần giao nhau, cũng chỉ được khoảng 8,6 s. Vì vậy sau mỗi mục phải đo lại profile rồi mới chọn mục tiếp theo.

| Mốc | Thời gian tối đa cho 3.999 ID | Cần |
|---|---:|---|
| 400 tok/s | 10,0 s | Mục 1–4, có thể thêm 5 |
| 600 tok/s | 6,7 s | Mục 1–8 đạt gần đầu trên |
| 1000 tok/s | 4,0 s | Gần trọn ngân sách ở bảng trên |

## Ràng buộc

- **Dư địa KL rất ít.** KL tối đa hiện là 0,000456, ngưỡng là 0,0005 và không nới. Các mục dùng FP16 (3, 4) phải kiểm KL theo từng giai đoạn. Mục nào không giữ được ngưỡng thì không giữ mục đó.
- Mỗi mốc phải A/B xen kẽ trên cả prompt văn bản thường lẫn prompt lặp, đo thời gian thật không bật kprof. Logits cố định, KL theo `ref/prefill_check.ps1`. Trùng ID không đủ làm bằng chứng.
- Context 16K–32K: với lô 4.096 token, số lần chép expert tăng gần theo số lô. KV chiếm 640 MiB ở 16K và 1,25 GiB ở 32K, lấy bớt chỗ của cache expert. Việc cấp lại KV rồi chép lại tiền tố (`gpu/rt.rs`, `gpu/drv/attn.rs`) nên giữ lại phần đã có thay vì chép lại.
- Kỹ thuật đã công bố phải ghi nguồn và tự thiết kế phần cài đặt:
  - FlashAttention: Dao và cộng sự, 2022, arXiv:2205.14135;
  - dạng chunkwise của gated delta rule: Yang và cộng sự, 2024, arXiv:2412.06464;
  - chồng truyền dữ liệu với kernel và CUDA Graphs: tài liệu NVIDIA;
  - grouped GEMM: tài liệu CUTLASS.

  Không chép mã dự án khác.

## Tiến độ

Đo trên 3.999 ID văn bản thường, `bench --gpu --ctx 4352 --ram 24GiB`, bật `LLMK_PROFILE`, chạy xen kẽ hai bản, 2 cặp. Binary và log ở `$HOME/llmk-opt/v3_1213`.

| Bản | Thay đổi | Prefill (s), 2 cặp | So bản trước | Logits so với `P4.exe` |
|---|---|---|---:|---|
| `P4.exe` | gom PLE ([PLE_GOM](PLE_GOM.md)) | 13,77 / 13,66 | | |
| `R1.exe` | mục 1: residual theo lô | 13,48 / 13,38 | −0,29 | trùng byte: văn bản thường, prompt lặp, dense |
| `R2.exe` | mục 2: expert nguội theo lô | 13,01 / 12,86 | −0,58 | trùng byte: thêm LRU 8 GiB |
| `R3.exe` | mục 5: card tính trong lúc chép expert | 12,15 / 12,09 | −0,72 | trùng ba cấu hình 24 GiB, **lệch ở LRU 8 GiB** (sửa ở `R4`) |
| `R4.exe` | sửa thứ tự LRU của mục 5; mục 3: GEMM HC `q4gemmr` | 11,63 / 11,54 (R3 cùng lượt: 12,35 / 12,24) | −0,71 | trùng cả bốn cấu hình, LRU trùng cả khi tắt `q4gemmr` |
| `R5.exe` | mục 4: attention theo nhóm KV `part_rows8` | 10,85 / 10,31 (R4 cùng lượt: 11,52 / 11,54) | −0,95 | trùng cả bốn cấu hình |
| `R7.exe` | ghim RAM chứa expert (`LLMK_GPU_PIN_RAM`, mặc định tắt); hỏi VRAM trống ít lần hơn | bật ghim: 9,70 / 9,36 (tắt, cùng lượt: 10,62 / 10,25) | −0,9 khi bật | trùng cả bốn cấu hình, bật hay tắt ghim |

**Mục 1.**
- Residual đầu của cả lô được ghi lên card một lần.
- Quanh PLE, residual được đọc về một lần và ghi lên một lần, khi các slot nằm liền nhau trong arena. Không liền nhau thì đọc/ghi từng token như cũ.
- Số lần đồng bộ giảm 5.554 → 1.574, nhưng thời gian đồng bộ không giảm. Phần lớn thời gian đó là đợi kernel đang chạy, nên lợi chỉ khoảng 0,3 s.

**Mục 2.**
- `Device::moe_cold` xếp expert nguội của mọi token trong lớp theo từng cụm 512 cặp (token, expert). Mỗi cụm dùng một bảng con trỏ cho `q4gemv2b`/`q6gemv2b`, một SwiGLU và một kernel mới `moe_mix_seg`. `moe_mix_seg` là `moe_mix` chạy theo đoạn, ghi thẳng vào hàng của token.
- Kết quả trùng từng bit với đường từng token, vì cùng kernel GEMV (bản đơn và bản lô sinh từ cùng mẫu) và cùng chuỗi `fma`. Test `cold_batch_matches_per_token_moe_bits` so 300 token, hơn 512 cặp.
- Thử đột biến: đổi `fma` thành nhân rồi cộng có làm tròn riêng thì test báo lỗi.
- Số launch giảm 111.692 → 52.780, lần chép DtoD 14.774 → 0, HtoD 17.369 → 2.641. Tắt bằng `LLMK_GPU_MOE_COLD=0`.

**Đo băng thông chép expert** (`upload_bandwidth`, test bỏ qua mặc định):

| Phần | GB/s |
|---|---:|
| Chỉ DMA từ vùng ghim | 12,7 |
| Chỉ memcpy song song vào vùng ghim | 9,6–14,6 |
| Cả hai cùng lúc, như prefill đang làm | 7,6–10,0 |

Vòng chép expert trong prefill mất 2,4–2,75 s cho 18,9 GB. Nút nghẽn là băng thông RAM chứ không phải PCIe: CPU chép RAM sang vùng ghim trong lúc DMA cũng đọc RAM. Có hai hướng:
- cho card tính trong lúc chép (mục 5);
- ghim vùng RAM chứa expert để DMA đọc thẳng, bỏ memcpy. Hướng này khoá khoảng 19 GiB RAM nên cần chủ dự án quyết.

**Mục 5.**
- Trước đây prefill chép hết expert trượt của lớp rồi mới xếp phép tính, nên card đứng yên trong lúc chép.
- Giờ chép expert nguội trước và xếp chúng một lần (mục 2). Sau đó chép expert nóng theo thứ tự chỉ số, và xếp GEMM FP16 của từng expert ngay khi nó lên card. Card tính expert trước trong lúc CPU chép expert sau.
- Hàng của token vẫn nhận phần nguội (ghi đè) trước, rồi phần nóng cộng theo cùng thứ tự với đường cũ, nên cùng byte.
- Token có phần nguội mà card không nhận theo lô thì tính trên CPU. Không dùng đường chép DtoD từng token, vì lệnh chép đó sẽ ghi đè phần nóng đã cộng.
- `moe_ms` giảm 4.662–5.270 → 3.659–3.705, `sync_ms` giảm khoảng 0,95 s. Tắt bằng `LLMK_GPU_MOE_OVERLAP=0`.

Lần đầu kiểm, `R3` trùng byte ở văn bản thường, prompt lặp và dense, nhưng lệch ở LRU 8 GiB: logits bước 1 lệch tối đa 1,31, ID lệch từ bước 2. Chạy lại `R3` cho cùng mã băm, và tắt đường chồng thì về lại đúng mã băm của `P4`, nên lỗi tất định chứ không phải race.
- Nguyên nhân: mỗi lần giữ expert, cache expert trên VRAM ghi dấu LRU (`last = tick()`). Đường cũ giữ theo `stream.order()`, còn đường chồng giữ nguội trước, nóng sau. Thứ tự LRU khác nên các lớp và lượt decode sau đẩy expert khác ra, rồi một số expert chạy CPU thay vì GPU.
- Ba cấu hình 24 GiB vẫn trùng vì ở đó prefill không chạy đuôi từng token và có bước làm nóng cuối, bước này xếp lại toàn bộ thứ tự LRU. Đặt `LLMK_PREFILL_TAIL=128` ở 24 GiB thì `R3` cũng lệch `P4` (xem mục Vòng 5).
- Sửa: sau vòng giữ, `restamp_experts` đóng lại dấu LRU theo đúng `stream.order()`. Nạn nhân bị đẩy trong lúc giữ không đổi, vì expert cùng lớp có cùng cỡ và đều đang được giữ.

**Mục 3.**
- `q4gemm8` cho mỗi warp một hàng × 8 vector. Với HC up (8192×256) và HC down (260×8192), mỗi hàng lại nạp x và tính tổng khối con của x từ đầu, nên kernel nghẽn ở L2.
- `q4gemmr` (`gen_gemv2.py`) cho mỗi warp 4 hàng × 8 vector. x và tổng khối con của x tính một lần cho 4 hàng; thang đo và giá trị lượng tử giải một lần cho 8 vector.
- Mỗi lane vẫn cộng theo đúng chuỗi của `q4gemv2`: `sq` là chuỗi `fma` từ 0, `sx` là chuỗi cộng từ 0, `acc` cộng `t0*sq0, t1*sx0, t2*sq1, t3*sx1` theo khối.
- 32 kết quả của warp được cộng qua các lane bằng butterfly chuyển vị. Mỗi bước ghép đúng các cặp lane của cây `shfl.down` (16, 8, 4, 2, 1), nên mỗi kết quả trùng từng bit với `q4gemv2`.
- Test `multi_vector_q4_q6_match_single_gemv_bits` giờ thử cols 256, 1024, 4096 và 8192 (split 1, 2, 4), m = 1, 3, 8, 11, 17, và 37 hàng. Đảo hai `fma` cộng vào `acc` thì test báo lỗi.
- `hc_ms` giảm 1.917–1.922 → 1.327–1.339. Q6_K vẫn chạy `q6gemm8`. Tắt bằng `LLMK_GPU_GEMM_R=0`.

**Mục 4.**
- `part_rows` chạy một block cho mỗi (token, head, đoạn split-K). 8 head dùng chung một head KV nên mỗi hàng K và V bị nạp 8 lần.
- `part_rows8` (`gen_attn.py`, file `attn_group.ptx`) chạy một block cho (token, head KV, đoạn) và tính cả 8 head. Mỗi lane giữ q của 8 head trong thanh ghi, mỗi hàng K/V nạp một lần.
- Phép tính của từng head giữ nguyên:
  - QK: `fma` theo j, rồi cây bfly (ba bước đầu là butterfly chuyển vị cho 8 head);
  - max và tổng exp: cùng cách chia vị trí cho luồng và cùng cây chia đôi;
  - PV: `fma` theo vị trí tăng dần (nạp V 4 vị trí một lần, cộng vẫn theo thứ tự).
- Điểm số của đoạn nằm trong bộ nhớ chia sẻ, tối đa 1.024 vị trí mỗi head. Host chỉ chọn kernel này khi mọi đoạn vừa chỗ (`attention_metadata` trả cỡ đoạn lớn nhất), còn không thì về `part_rows`. Decode vẫn dùng `part_rows`.
- Test `grouped_attention_matches_part_rows_bits` so cả bảng partial lẫn đầu ra sau `merge_rows` trên dữ liệu ngẫu nhiên: hàng causal, hàng sparse, đoạn có số vị trí lẻ. Đảo hai bước bfly cuối thì test báo lỗi.
- Tắt bằng `LLMK_GPU_ATTN_GROUP=0`.

Kprof prefill (`LLMK_GPU_KERNEL_PROFILE=1`, cùng prompt; thời gian GPU theo event, ms):

| Kernel | Việc | `R2` | `R5` |
|---|---|---:|---:|
| `part_rows` → `part_rows8` | attention | 1.683 | 435 |
| `q4gemm8` → `q4gemmr` 8192×256 | HC up | 995 | 537 |
| `q4gemm8` → `q4gemmr` 260×8192 | HC down Q4 | 547 | 404 |
| `q6gemm8` 260×8192 | HC down Q6 | 176 | 173 |
| `mma_gu` + `mma_dn` + `dequant` + `mma_gath` | expert nóng | 1.410 | 1.526 |
| `mma_proj` | projection DeltaNet/attention | 648 | 627 |
| `gemv_rows` | | 415 | 403 |
| `recur_rows` | hồi quy DeltaNet | 258 | 252 |
| Tổng kernel | | 6.722 | 4.932 |
| Khoảng đo (span) | | 11.610 | 9.877 |

**Nghiệm thu `R5`.**
- Logits trùng từng byte với `P4` ở bốn cấu hình (`decode_cache_check.py --logits`, 8 bước, 2.048 slot):
  - văn bản thường `cc25de55`;
  - prompt lặp `b358d116`;
  - dense `4442ec8a`;
  - LRU 8 GiB `80d35a71`.
- `ref/prefill_check.ps1` (4.000 ID, 2.048 slot, ngưỡng 0,0005, `kl-r5`): KL tối đa 0,000412 so với Step B và 0,000456 so với từng token, top-1 8/8. Hai lượt lặp trùng ID và logits từng byte.
- 204 test đạt, 15 bỏ qua (P4: 201 và 14); fmt và Clippy `-D warnings` sạch.
- Máy chưa cài `pwsh`. Chạy script bằng `powershell.exe` với một bản chép thêm BOM UTF-8, nội dung giữ nguyên, vì PowerShell 5.1 đọc file không BOM theo bảng mã ANSI.

A/B ba cặp `P4`/`R5`, thứ tự đảo theo cặp, `bench --gpu --ctx 4352`, tok/s, trung vị (khoảng). Văn bản thường và prompt lặp sinh 256 token, LRU sinh 64 token. Log ở `ab5-docs`, `ab5-rep`, `ab5-lru`.

| Cấu hình | Bản | Prefill | Decode |
|---|---|---:|---:|
| Văn bản thường, RAM 24 GiB | P4 | 290,14 (282,56–296,79) | 37,79 (36,89–37,91) |
| | R5 | **388,63** (378,16–390,65) | 36,98 (36,90–37,87) |
| Prompt lặp, RAM 24 GiB | P4 | 325,70 (323,56–328,25) | 43,84 (43,36–44,18) |
| | R5 | **434,59** (434,50–436,96) | 44,05 (43,76–44,12) |
| LRU 8 GiB | P4 | 119,86 (117,21–123,08) | 9,61 (9,41–9,70) |
| | R5 | **130,53** (127,40–130,62) | 9,69 (9,15–9,89) |

Ghi chú về các lượt đo:
- Prefill tăng 34% ở văn bản thường, 33% ở prompt lặp, 9% ở LRU.
- Decode:
  - Prompt lặp: ID trùng cả sáu lượt, tỉ lệ R5/P4 là 1,006 (0,990–1,016). Decode không chậm đi.
  - Văn bản thường: tỉ lệ 0,979 (0,973–1,027). ID sinh lệch nhau từ token 64–249, kể cả P4 với chính nó, nên chữ sinh ra khác nhau và tỉ lệ trúng cache khác nhau. Không kết luận được decode từ prompt này.
  - LRU: ID lệch nhau từ bước 2, kể cả P4 với chính nó, khi không giới hạn slot (2.719 slot).
- Máy lúc đo: RAM trống 23,4–24,6 GB, ứng dụng khác dùng 613–658 MiB VRAM, CPU 1–15% trước mỗi lượt, không có FFmpeg.
- Binary (SHA-256, 16 ký tự đầu):
  - `R1` `fc31ae7c`;
  - `R2` `a0f21eb8`;
  - `R3` `a0689b41c5177bc6`;
  - `R4` `8b21f9241fec0690`;
  - `R5` `cddefc704913d923`.

Profile `R5` (lượt 2, 10,31 s): PLE 1.375 ms (gom hàng 608), HC 1.315, DeltaNet 1.959, attention 1.300 (chọn vị trí sparse 368), MoE 3.690 (vòng chép expert 2.990). Host đợi card 3.472 ms. Tổng kernel chỉ 4,93 s, nên card còn rảnh gần nửa thời gian.

## Vòng 5: ghim RAM chứa expert (`R7`)

Chủ dự án yêu cầu Claude và GPT 6.3 astra (mức high, chỉ đọc) cùng chọn giữa ghim RAM và đưa PLE lên card. Đề bài và trả lời: `gpt/prompt-18.md`, `gpt/plan-18.md`. Hai bên cùng chọn ghim RAM, vì cách này không đổi phép tính nên kiểm được bằng trùng byte.

Astra phản biện ba điểm, cả ba đều đúng khi đo:
- `pcie_upload_ms` gồm cả việc xếp kernel, nên không thể lấy 2,99 s trừ thời gian DMA lý tưởng làm lợi. Astra ước 0,6–1,15 s nếu ghim được hết.
- PLE chỉ có ở lớp 1, và SiLU sau convolution gọi `exp` 32,76 triệu lần. Phần PLE ngoài gom hàng chỉ còn 0,77 s, nên ước lợi 0,5–0,8 s của Claude là quá cao. PLE lên card xếp sau.
- Lỗi LRU của `R3` không lộ ở 24 GiB vì ở đó prefill không chạy đuôi 128 token và có bước làm nóng cuối. Kiểm: với `LLMK_PREFILL_TAIL=128` ở 24 GiB, `P4` cho `663d19c8`, `R3` cho `4a10f32f`, `R7` cho `663d19c8`.

**Đo trước khi sửa cache** (test `register_bandwidth`, bỏ qua mặc định):
- `cuMemHostRegister` nhận từng `Vec<u8>` 2,04 MB của cache dù địa chỉ không căn trang. Mỗi lần mất 72–91 µs: 1 GiB mất 38 ms, 8 GiB mất 337–382 ms. Huỷ đăng ký 8 GiB mất 443–490 ms.
- DMA đọc thẳng từ vùng đã đăng ký đạt 12,7 GB/s, bằng vùng `cuMemAllocHost`. Vài vòng đầu chỉ 1,7–9,5 GB/s.
- Vì vậy không cần đổi cache sang arena. `llmk-core` chỉ thêm `Session::preloaded_experts`, không phụ thuộc CUDA.

**Cài đặt.**
- `LLMK_GPU_PIN_RAM=<GiB>`, mặc định tắt. Lúc mở GPU, runtime đăng ký các expert đã preload theo thứ tự (lớp, expert) tới hết hạn mức. `upload_queued` thấy nguồn đã ghim thì gọi thẳng `cuMemcpyHtoDAsync`, bỏ bước chép sang buffer trung gian. Thứ tự stream và event giữ nguyên.
- Chế độ LRU không preload nên biến bị bỏ qua, có in một dòng báo. Astra chỉ ra buffer LRU có thể bị dùng lại trước khi DMA xong, nên bản này không ghim ở LRU.
- Driver từ chối đăng ký ở 15,05 GiB trên máy 32 GB (mã 2). Bản đầu ghim sát giới hạn, đến lớp 31 thì buffer ghim trung gian không cấp được nữa và prefill dừng với `CUDA_ERROR_OUT_OF_MEMORY`. Giờ sau khi đăng ký, runtime thử cấp 1 GiB bộ nhớ ghim; không được thì huỷ bớt từng 256 MiB. Kết quả: ghim 14,04 GiB, tức 7.393 trên 10.240 expert (lớp 0–28). Mười một lớp cuối chép như cũ.
- Huỷ đăng ký trong `Device::drop`, sau khi stream chép xong và trước khi huỷ stream. Decoder huỷ runtime GPU trước `Session`.

**`cuMemGetInfo` chặn host.** Lần đo đầu, ghim chỉ lợi 0,3 s. Bộ đếm mới (`ins_room_ms`, `ins_info_ms`, `ins_alloc_ms`, `ins_up_ms`, `ov_*_ms`) cho thấy thời gian chép giảm 2.029 → 591 ms, nhưng thời gian tìm chỗ trên card tăng 490 → 1.594 ms. Riêng `cuMemGetInfo` tăng 95 → 1.270 ms: trên WDDM lệnh này đợi các lệnh chép đang xếp. `make_room` gọi nó cho từng expert khi cache chưa đầy.

Sửa bằng `Device::mem_free_near`: khi VRAM còn dư hơn mức cần 256 MiB thì lấy số của lần hỏi trước trừ phần llmk đã cấp thêm; hỏi lại driver sau mỗi 1 GiB cấp thêm, và hỏi mọi lần khi đã gần ngưỡng. Số expert trên card sau prefill không đổi (2.302–2.304, như trước). `ins_info_ms` còn 25–28 ms khi tắt ghim và 173–208 ms khi bật.

Profile hai cặp xen kẽ (`r6f-prof`, bản `R6f` là `R7` chưa có chốt `expert_room`): vòng chép 3.107 / 2.913 → 2.058 / 1.917 ms, prefill 10,62 / 10,25 → 9,70 / 9,36 s.

**Chốt cho đường chồng (mục 5).** Astra nêu: khi cache VRAM nhỏ hơn số expert của một lớp, expert nào bị từ chối phụ thuộc thứ tự giữ, và `restamp_experts` không sửa được. Giờ `expert_room` chỉ cho đi đường chồng khi card chắc chứa đủ expert của lớp. Kiểm: với `LLMK_GPU_EXPERT_CAP=128` và `=300`, `R7` trùng byte `P4` (`a415e9f1`, `b1c98bef`), kể cả khi bật ghim.

**Nghiệm thu `R7`** (`acc-r7`, `acc-r7b`):
- Logits trùng byte `P4` ở bốn cấu hình, mỗi cấu hình chạy cả tắt và bật `LLMK_GPU_PIN_RAM=20` (tám lượt).
- 204 test đạt, 16 bỏ qua; fmt và Clippy `-D warnings` sạch. Không đổi phép tính nên không chạy lại KL.

A/B ba cặp, thứ tự đảo theo cặp, tok/s, trung vị (khoảng). Log ở `ab7-docs`, `ab7-rep`, `ab7-lru`.

| Cấu hình | Bản | Prefill | Decode |
|---|---|---:|---:|
| Văn bản thường, RAM 24 GiB | R5 | 380,79 (328,18–386,61) | 33,26 (31,81–37,51) |
| | R7 | 381,71 (371,90–390,32) | 36,97 (36,33–37,17) |
| | R7, ghim | **430,55** (419,54–434,94) | 37,95 (36,67–38,47) |
| Prompt lặp, RAM 24 GiB | R5 | 436,46 (433,54–436,50) | 43,96 (43,95–44,10) |
| | R7 | 431,94 (419,29–444,73) | 43,87 (43,54–44,08) |
| | R7, ghim | **476,39** (472,32–482,26) | 43,92 (43,67–43,98) |
| LRU 8 GiB | R5 | 125,79 (120,14–127,80) | 9,19 (8,94–9,43) |
| | R7 | 126,93 (126,66–132,44) | 9,72 (9,18–10,05) |

Ghi chú:
- Bật ghim, prefill tăng 13% ở văn bản thường (9,29 s cho 3.999 ID) và 10% ở prompt lặp (8,39 s). Tắt ghim, `R7` ngang `R5`. Decode không đổi: ở prompt lặp ID trùng cả chín lượt.
- Lượt `2-R5` văn bản thường bất thường (328 tok/s, decode 33). Ngay sau lượt đó RAM trống tụt từ 23,9 xuống 22,1 GB, không rõ ứng dụng nào. Hai lượt R5 còn lại là 380,79 và 386,61.
- **Chi phí lúc mở và đóng.** Đăng ký 14 GiB mất 1,3–2,2 s lúc mở, huỷ đăng ký mất thêm lúc thoát. Thời gian cả tiến trình `bench` vì vậy gần như không đổi: 46,0–46,6 s khi ghim so với 45,1–45,7 s không ghim ở văn bản thường. Ghim chỉ có lợi thật khi một tiến trình phục vụ nhiều prompt (`serve`) hoặc prompt dài hơn nhiều.
- RAM đã ghim không bị Windows đẩy ra đĩa cho tới khi llmk thoát. Vì hai lý do này biến giữ mặc định tắt.
- Máy lúc đo: RAM trống 22,1–24,7 GB, ứng dụng khác dùng 491–495 MiB VRAM, CPU 0–13%, không có FFmpeg.
- Binary: `R7` `9889ba82e923b5ba`. Các bản trung gian `R6`–`R6f` chỉ để tìm nguyên nhân; `R6` (`3d859d7546ec8f87`) là bản lỗi hết bộ nhớ ghim.

## Vòng 6: bàn lộ trình 1000 tok/s với astra

Đề bài và trả lời: `gpt/prompt-19.md`, `plan-19.md`, `prompt-20.md`, `plan-20.md` (GPT 6.3 astra, mức high, chỉ đọc). Hai bên chốt:

- **Cam kết 500 tok/s** (8,0 s), **600 tok/s có cơ sở** (6,67 s) sau khi xác minh lịch không đồng bộ. **1000 tok/s là mục tiêu nghiên cứu**: chỉ tuyên bố khả thi khi đo được tổng kernel khoảng 3 s, DMA gần như che hết, wall dưới 4 s và đạt tiêu chí chất lượng chủ dự án duyệt.
- Claude ban đầu ước 700–800. Astra chỉ ra bảng ngân sách của Claude cộng ra 2,90 s chứ không phải 3,90 s, MoE 0,6 s và PLE 0,25 s quá lạc quan. Claude nhận và dùng ngân sách của astra.

### Cận vật lý (4K văn bản thường)

| Thành phần | TFLOP | Cận ở 30,2 TFLOPS (MMA FP16 tích luỹ FP32) |
|---|---:|---:|
| Expert routed + shared | 9,06 | 0,30 s |
| HC | 2,70 | 0,09 s |
| Projection DeltaNet + attention | 10,23 | 0,34 s |
| Còn lại | ~1,8 | 0,06 s |
| **Tổng** | **~23,8** | **~0,79 s** |

Đỉnh FP32 CUDA core 15,1 TFLOPS. DMA: chép 18,9 GB expert mỗi prompt (cache VRAM chỉ chứa khoảng 2.300 trên 10.240 expert), cận 1,49 s ở 12,7 GB/s; nếu tải trước toàn bộ expert mỗi lớp thì 1,65 s. Kernel hiện tổng 5,04 s (kprof `R7` có ghim, `r7-kp`), nên muốn 1000 tok/s thì kernel phải giảm khoảng 40% và DMA phải chồng gần hết.

### Ngân sách (s, thời gian lộ trên đường găng)

| Pha | `R7` ghim | Mốc 600 | Mốc 1000 |
|---|---:|---:|---:|
| MoE (router, shared, routed) | 3,22 gồm chép | 1,55 | 0,96 |
| DMA expert chưa che | trong MoE | 0,55 | 0,18 |
| HC | 1,31 | 0,95 | 0,58 |
| DeltaNet | 1,67 | 1,10 | 0,72 |
| Attention | 1,29 | 0,90 | 0,64 |
| PLE và khởi tạo | 1,41 | 0,95 | 0,48 |
| Làm nóng cuối | 0,49 | 0,30 | 0,12 |
| Host khác | 0,07 | 0,30 | 0,22 |
| **Tổng** | **9,46** | **6,60** | **3,90** |

### Lộ trình bốn binary (thứ tự chốt R8 → R11 → R9 → R10)

| Bản | Việc | Lợi ước tính, đã trừ giao nhau |
|---|---|---:|
| R8 | Arena VRAM cho expert (bỏ `cuMemAlloc`/`cuMemGetInfo` mỗi expert), vùng tạm HC/combine bền (bỏ cấp–sync–giải phóng mỗi lần), đặt lại bộ đếm profile trước prefill | 0,20–0,45 |
| R11 | Grouped GEMM cho expert nóng: một launch cho nhiều expert, metadata gom một lần, giữ nguyên chuyển FP16 và thứ tự cộng | 0,25–0,55 |
| R9 | DeltaNet: beta/gate CPU song song và chồng với projection; gộp các lần đọc indexer của attention | 0,15–0,35 |
| R10 | Tải trước expert lớp sau vào hai nhóm slot trong ngân sách cache, event `ready`/`consumed` theo nhóm, tách tải vật lý khỏi cache LRU logic để giữ trùng byte | 0,30–0,60 |

Tổng 0,90–1,95 s: từ 9,29 s xuống 7,34–8,39 s, tức 477–545 tok/s (có ghim). Bốn bản đều giữ trùng byte với `R7`. Sau R10 mới tới PLE, giữ expert nóng cho decode ngay trong prefill, và metadata attention.

Ý bị bác hoặc hạ ưu tiên:
- Expert 1–3 token chạy CPU: chỉ bớt 1.050 expert, khoảng 169 ms DMA, và về 0 khi đã tải trước cả lớp.
- Bỏ làm nóng cuối: decode bắt đầu từ lớp 0, expert lớp 39 không thay được. Thay vào đó giữ sẵn ứng viên nóng mỗi lớp, ước bớt 0,15–0,35 s.
- DeltaNet dạng chunkwise (Yang và cộng sự 2024): `recur_rows` chỉ 252 ms.

Astra chỉ ra thêm: bộ đếm `sync_n`/`sync_ms` chưa được đặt lại trước prefill (dòng `prefill_batch` là lần gọi `profile_note()` đầu tiên của tiến trình), nên 1.574 lần đồng bộ gồm cả lúc mở GPU. Danh sách điểm host đợi card trong một lớp nằm ở `plan-19.md` mục 2.

### Phát hiện về KL và chất lượng

`ref/prefill_check.ps1` so bản tối ưu với lượt "exact" (từng token, cấu hình mặc định). Nhưng ở cấu hình mặc định, expert chạy CPU dùng activation lượng tử Q8_K, nên "exact" không phải tham chiếu chính xác. Tham chiếu mới: từng token với `LLMK_ACT_F32=1`, cache 2.048 slot (log `kl-ref`, `kl-r7-docs`, `kl-stage`).

KL(f32 ∥ đường) ở bước sinh 1:

| Prompt | exact mặc định (Q8) | Step B (stage 0) | `R7` | `R7` + `ACT_F32` |
|---|---:|---:|---:|---:|
| Lặp `v2_1213/ids_4000.txt` | 0,000572 | 0,000261 | **0,000028** | |
| Văn bản thường `docs_4000.txt` | 0,124 | 0,047 | 0,124 | 0,123 |

- Trên prompt lặp, `R7` rất gần tham chiếu. "Biên còn 0,000044" trước đây là do lấy lượt Q8 làm chuẩn; chính lượt đó vượt ngưỡng.
- Trên văn bản thường, mọi đường nhanh, kể cả đường từng token mặc định, lệch tham chiếu 0,05–0,12. Quét dense stage: 0,047 (stage 0), 0,082 (1), 0,096 (2–4), 0,093 (5), 0,124 (6–7). Sai lệch không cộng dồn theo stage.
- **Không phải do prompt nhạy.** Hai lượt FP32 chỉ khác cách chia expert CPU/GPU (`LLMK_GPU_EXPERT_CAP` 2.048 và 1.792) lệch nhau KL 0,000000, logit lệch tối đa 0,0004. Vậy 0,05–0,12 là sai số thật của các đường độ chính xác thấp (FP16 trong MMA, Q8_K trên CPU), bị khuếch đại qua 4.000 token. Mức này chưa làm đổi chữ sinh: cả 8 ID trùng tham chiếu.
- Mới đo kỹ một prompt văn bản thường. Astra đề xuất bốn phép chẩn đoán (`plan-20.md` mục 2): F32 lặp lại; quét độ dài tiền tố quanh biên 2.048; so trạng thái từng lớp để tìm lớp đầu tiên sai lệch tăng mạnh; khoá routing theo tham chiếu để xem có phải do chọn expert/block khác.

Quy trình nghiệm thu astra đề xuất (chờ chủ dự án duyệt):
- 12 prompt cố định (hai prompt chuẩn, ba văn bản thường khác chủ đề, hai mã nguồn, hai đa ngôn ngữ, một dữ liệu có cấu trúc, hai prompt biên sparse/lô), 32 bước, teacher forcing theo chuỗi của tham chiếu F32.
- Thay đổi trùng byte với `R7`: chỉ kiểm trùng byte như hiện nay.
- Thay đổi số học: vẫn chạy cổng hiện hành. Thêm quy tắc theo từng bước: nếu `R7` đạt 0,0005 so với F32 thì ứng viên phải đạt 0,0005; nếu `R7` đã vượt thì ứng viên không được vượt `R7` quá min(0,0005; 1% KL của `R7`), trung bình KL mỗi prompt không tăng, không thêm bước sai top-1.

**Quyết định (14/12/2026):** chủ dự án đồng ý chuẩn mới.
- Tham chiếu chất lượng chính là chạy từng token với `LLMK_ACT_F32=1`.
- Ngưỡng 0,0005 giữ nguyên ở các bước mà `R7` đạt.
- Ở các bước `R7` đã vượt, áp dụng tiêu chí "không xấu hơn" như trên.
- Thay đổi trùng byte với `R7` vẫn chỉ cần kiểm trùng byte.

Các câu hỏi đã đặt ra trước quyết định:
1. Lấy F32 từng token làm tham chiếu chất lượng chính, hay chỉ làm tham chiếu bổ sung.
2. Chấp nhận tiêu chí "không xấu hơn" cho các bước mà `R7` vốn đã vượt ngưỡng, hay giữ ngưỡng tuyệt đối trên toàn bộ tập kiểm. Nếu giữ tuyệt đối, mọi thay đổi FP16 mới (MMA cho HC, chuyển đổi DeltaNet) gần như không thể nghiệm thu trên văn bản thường, và 1000 tok/s không đạt được.
3. Tách mục tiêu tốc độ có ghim RAM (`serve`) khỏi mục tiêu mặc định không ghim.

## Vòng 7: `R8`, arena VRAM cho expert và vùng tạm bền

`R8` xong. Bản giữ là `R8g` (`f27dc9c618b1a9d8`). Logits trùng byte `R7` ở cả 14 cấu hình nghiệm thu. Prefill có ghim nhanh hơn `R7` 360 ms (trung vị ba cặp, khoảng 219–456 ms) trên văn bản thường, nằm trong khoảng ước 0,20–0,45 s của vòng 6. Decode không đổi.

Thiết kế do astra viết (`gpt/plan-21.md`), Claude cài và đo. Astra review bản đầu (`gpt/plan-22.md`), giữ arena nhưng chưa cho chốt khi chưa sửa hai lỗi P0.

### Bốn phần

- **R8a, đặt lại bộ đếm trước prefill.** `profile_drain` xả mọi bộ đếm ngay trước prefill và in dòng `LLMK_PROFILE prefill_before`. Lúc mở GPU có 609 lần đồng bộ; trước đây chúng bị cộng vào dòng `prefill_batch`.
- **R8b, vùng tạm `batch_tmp` bền cho `hc_batch` và `hcb_combine`.** Trước đây mỗi lần gọi cấp, đợi card, rồi giải phóng. Giờ vùng tạm chỉ lớn lên (cả prefill 4K chỉ lớn một lần, `hc_tmp_grow_n=1`) và được trả khi `DevBufs` huỷ. Khi lớn lên phải đợi card rồi mới trả vùng cũ, và huỷ graph G3 trước khi trả `hcb`/`comb` cũ.
- **R8c, arena VRAM cho expert** (`gpu/rt/arena.rs`, biến `LLMK_GPU_EXPERT_ARENA`, mặc định bật). Mỗi khối chứa tối đa 32 slot, cấp dần, không cấp quá trần slot. Ô trống được dùng lại theo bitmap. Thứ tự LRU logic giữ nguyên như `R7`: khi số slot là giới hạn, expert bị đẩy chuyển thẳng ô của nó cho expert mới. Khi thiếu VRAM, `evict_vram` trả theo thứ tự: khối rỗng, slot riêng cũ nhất, rồi cả khối có lần dùng gần nhất cũ nhất mà không có expert nào đang giữ. Expert lớn hơn một ô (không có ở model này) đi đường cấp riêng như cũ.
- **R8d, bỏ đồng bộ sau HC và sau combine** khi không có hàng `extra`. Khi có `extra`, combine vẫn đợi vì `cbuf` phía host còn được dùng.

### Sửa sau review của astra

- **P0.1:** chép expert lỗi mà đợi card cũng lỗi thì ô không được trả, vì DMA có thể còn ghi vào đó. Ô bị cách ly và runtime đánh dấu hỏng. Từ `R8i`, mọi lần nhận expert (kể cả khi trúng cache), `reset` và mọi lệnh của decoder sau đó báo lỗi.
- **P0.2:** caller chỉ thử lại khi lỗi là thiếu VRAM. Lỗi thiếu VRAM xảy ra sau khi đã xếp kernel thì không được thử lại, vì residual sẽ bị cộng hai lần. `no_retry` đổi mã lỗi thành 0 và giữ mã CUDA gốc trong thông báo.
- **P1:**
  - `evict_vram` đợi card trước khi trả bộ nhớ.
  - `try_free_ptr` chỉ cập nhật sổ cấp phát sau khi driver nhận lệnh.
  - `kp.py` đọc đúng dòng `prefill_batch`.
  - Thêm bộ đếm `ov_short_n`: số lớp mà đường chồng thiếu expert trên card.
  - Test LRU so hàm `lru_victim` của runtime với một oracle độc lập.
  - Arena chỉ bật khi cỡ expert trong catalog khớp với bố cục slot.

Test reset ở hạn mức 2.300 MiB còn lộ hai đường thiếu VRAM chưa đẩy expert để lấy chỗ: router theo lô và `moe_cold`. Cả hai làm prefill dừng với lỗi "vượt `LLMK_GPU_VRAM_LIMIT`". Giờ hai đường này cấp vùng tạm trước mọi launch; nếu thiếu VRAM thì đẩy expert rồi thử lại. `moe_cold` cấp scratch cho lần xếp lớn nhất trước lần xếp đầu, vì thử lại sau khi đã xếp một phần sẽ cộng hai lần vào kết quả.

### Phần lợi đến từ đâu

Profile một lượt mỗi bản (`r8g-prof`), văn bản thường, ghim 20 GiB, đơn vị ms:

| Bộ đếm | `R7` | `R8g` |
|---|---:|---:|
| Prefill | 9.290 | 8.870 |
| `sync_n` (chỉ prefill) | 965 | 846 |
| `hc_ms` | 1.340 | 105 |
| `moe_ms` | 3.128 | 3.516 |
| `ins_room_ms` | 575 | 285 |
| `ins_alloc_ms` | 214 | 26 |
| `ins_info_ms` | 180 | 66 |
| `ins_up_ms` | 612 | 615 |
| Làm nóng cuối | 505 | 418 |

`R7` báo `sync_n` 1.574; con số 965 có được sau khi trừ 609 lần đồng bộ lúc mở GPU (đo ở `R8a`). `hc_ms` giảm vì HC không còn đợi card. Phần đợi đó dồn sang lần đợi kế tiếp trong MoE, nên `moe_ms` tăng 388 ms. Lợi thật nằm ở phía nhận expert: tìm chỗ, cấp phát và hỏi bộ nhớ trống bớt khoảng 600 ms, trong đó một phần chạy chồng với card. Thời gian chép không đổi. Arena cấp 102 khối và không lần nào thiếu VRAM. Số lần launch giữ nguyên 52.780.

### A/B

Ba cặp, thứ tự đảo theo cặp, prefill tok/s, trung vị (khoảng). ΔT là thời gian prefill 3.999 ID của `R7` trừ của `R8g`, tính trong từng cặp. Log ở `ab8-*`, script `ab_r8.sh`, `abdt.py`.

| Cấu hình | `R7` | `R8g` | ΔT từng cặp (ms) |
|---|---:|---:|---|
| Văn bản thường, ghim | 460,96 (457,93–461,90) | 481,93 (472,87–483,13) | +456, +360, +219 |
| Văn bản thường | 425,56 (407,27–427,35) | 428,61 (413,02–435,79) | +137, +67, +181 |
| Prompt lặp, ghim | 517,27 (516,99–517,51) | 533,64 (533,02–536,55) | +237, +274, +233 |
| Prompt lặp (`ab8-rep2`) | 432,88 (432,48–445,50) | 444,45 (441,08–454,09) | +170, +249, +172 |
| LRU 8 GiB, 64 token | 127,97 (120,79–130,35) | 127,01 (122,56–127,19) | +1.666, −807, −1.379 |

- Decode: tỉ số trung vị `R8g`/`R7` từ 0,987 đến 1,007 ở bốn cấu hình RAM 24 GiB, nằm trong nhiễu.
- Lần chạy đầu của prompt lặp không ghim (`ab8-rep`) có lượt `1-R8` đo khi máy đang bận (CPU 42%, GPU 16% trước lượt chạy), cho 358,95 tok/s. Lượt chạy lại `ab8-rep2` không có lượt bất thường nào.
- LRU 8 GiB nhiễu hơn khác biệt cần đo, nên chưa kết luận được.

**Arena bật và tắt**, cùng `R8g`, có ghim, sáu cặp từ hai lần chạy (`ab8-arena-pin`, `ab8-arena-pin2`):
- ΔT (tắt trừ bật) lần lượt −128, +263, +266, +378 và −61 ms.
- Cặp thứ sáu bị loại: lượt tắt arena tụt xuống 359,53 tok/s mà không thấy tải lạ.
- Trung vị khoảng +265 ms. Arena là phần lớn của phần lợi; phần còn lại đến từ R8b và R8d.

Hai lần chạy này cho 416–450 tok/s, thấp hơn lượt `R8g` trong `ab8-docs-pin` (472–483) đo trước đó. Chỉ so trong từng cặp.

Máy lúc đo: RAM trống 22,2–24,8 GB; ứng dụng khác dùng 498–682 MiB VRAM; không có FFmpeg. CPU trước mỗi lượt 0–16%, trừ lượt bất thường đã nêu.

### Kiểm tra

Đã chạy trên `R8g`, log ở `verify-r8g/`:
- Ma trận logits (`accept_r8h.sh`) trùng byte `R7` 14/14: văn bản thường, prompt lặp, dense, LRU, trần 128 và 300 slot, `LLMK_PREFILL_TAIL=128`, mỗi cấu hình chạy cả tắt và bật ghim.
- `cargo test --workspace --release`: 211 đạt, 16 bỏ qua. fmt và Clippy `-D warnings` sạch.
- Test arena mới: bố cục và cỡ khối, dùng lại ô trống không chồng địa chỉ, từ chối trả ô hai lần, giữ LRU logic (so với oracle độc lập trên 12 trần slot), chọn khối thu hồi. Test GPU mới `batch_combine_reuses_workspace_bitwise` chạy sáu lần combine liên tiếp dùng chung vùng tạm, có và không có `extra`, và kết quả trùng từng bit với combine từng token.
- Test cần model:
  - reset (512 slot, G3 mức 3): 3/3.
  - etab mặc định, trần 64, hạn mức 2.300 MiB: cả ba đạt.
  - `gpu_matches_cpu` với `LLMK_ACT_F32=1`: 44/44, max |Δlogit| 0,00018.
- **Hạn mức 2.300 MiB, test reset:**
  - `reset_cycles_keep_gpu_memory_bounded` đạt.
  - `reset_cycles_cross_kv_boundaries` đạt mọi kiểm tra bộ nhớ (205–214 slot qua bốn vòng), và arena đã thu hồi khối thật (có dòng profile ghi `arena_reclaim_n=50`).
  - Phép so từng bit với decoder mới không đạt: token trùng, logits lệch ở mức làm tròn. Đây là giới hạn đã ghi trong [D3](D3.md). Bản tắt arena lệch ở cùng chỗ.

### Giới hạn

- Lượt `bench` ở hạn mức 2.300 và 3.000 MiB không lần nào phải thu hồi khối: arena dừng lớn khi hết VRAM, và các vùng tạm sau đó vẫn đủ chỗ. Đường thu hồi mới chỉ được thử qua test reset và test đơn vị.
- Ở hạn mức 2.300 MiB, prefill mất 103–107 s vì chỉ khoảng 44 expert nằm trên card. Bật hay tắt arena đều vậy.
- Còn khoảng 285 ms `ins_room_ms`. Astra đề xuất R8e: chỉ mục LRU riêng cho expert rảnh để bỏ việc quét toàn bộ slot mỗi lần đẩy, ước lợi 60–150 ms. Cần đo thời gian quét trước khi làm.

Binary trong `$HOME/llmk-opt/v3_1213`:
- `R8a`–`R8d`: bốn bước của R8.
- `R8` (`09569fac01353fd4`): đã sửa theo review của astra.
- `R8f` (`b3fa66e95ee10e71`): thêm sửa router theo lô.
- `R8g`: bản giữ, thêm sửa `moe_cold`.

Các lượt kiểm tra trung gian nằm ở `acc-r8`, `acc-r8f`, `acc-r8g`, `verify-r8`, `verify-r8f`.

## Vòng 8: `R8i` khép đường lỗi, `R11` gom expert nóng

Astra review `R8g` (`gpt/plan-23.md`) và chọn R11 trước R8e. `R8i` sửa các lỗi review chỉ ra, logits không đổi. `R11` chạy expert nóng theo nhóm ba. Trên cùng binary, bật nhóm làm prefill văn bản thường có ghim nhanh hơn khoảng 140 ms (+1,5%), thấp hơn dự báo 0,20–0,45 s. Astra review `R11` ở vòng 10 (`gpt/plan-24.md`); bản giữ là `R11d`, đã sửa theo review.

### `R8i`: sửa sau review

- **P0, combine treo bị thử lại.** `bind()` có thể lấy combine đang treo rồi gặp thiếu VRAM khi cấp phát, sau đó `rt::dev_alloc` thử lại và combine bị mất. Giờ `bind()` gọi `flush_combine` với `no_retry`, nên mọi đường cấp phát đều an toàn.
- **P1, runtime hỏng vẫn chạy tiếp.** Cờ `broken` giờ được kiểm cả khi expert trúng cache (`rebind_hit`), khi nhận expert, khi `reset`, và trước mọi lệnh của `GreedyDecoder` (`gpu::healthy`).
- **P1, `evict_vram` nuốt lỗi.** Hàm trả `Result` và luôn đợi card trước khi trả bộ nhớ, kể cả khi không có arena. Lỗi giải phóng slot riêng thì cách ly con trỏ và đánh dấu hỏng.
- **P1, thử lại sau launch.** `gemv_rows_dev`, `gemm_host` và phần chép KV của `attn_kv_reserve` đổi lỗi thiếu VRAM xảy ra sau launch thành `no_retry`. `release_batch_tmp` đợi card trước khi trả vùng tạm.
- **P2, bộ đếm.** `profile_drain` xả cả `ov_short`. Thêm `shared_mma_fallback_n` (router theo lô phải bỏ đường MMA của shared expert vì thiếu VRAM), `ins_scan_ms` (thời gian tìm nạn nhân LRU) và `ins_detach_ms`.

Chưa làm: `quarantined_bytes` trong `mem_stats`, và lần dò dấu vân tay cho lệch bit của test reset ở hạn mức 2.300 MiB.

Kiểm tra `R8i` (`7862d9d3def38c9d`, log `verify-r8i/`):
- Ma trận 14 cấu hình trùng byte `R7`. fmt và Clippy `-D warnings` sạch. `cargo test --workspace --release`: 211 đạt, 16 bỏ qua.
- Reset 512 slot G3 mức 3: 3/3. Ba lượt etab đạt. `gpu_matches_cpu`: 44/44, max |Δlogit| 0,00018.
- Reset ở hạn mức 2.300 MiB: phép so bit hỏng ở đúng chỗ như `R8g` (giới hạn của [D3](D3.md)).
- `bench` ở hạn mức 2.300 MiB: 111,9 s bật arena, 114,0 s tắt. Ở 3.000 MiB: 9,44 s và 9,26 s. Không lượt nào thu hồi khối.
- Profile văn bản thường có ghim: `ins_room_ms` 266, trong đó `ins_scan_ms` 156 và `ins_detach_ms` 9. Tính cả warm, thời gian quét là 156 + 71 = 227 ms.

### `R11`: thiết kế

Đường chồng của `R8g` chạy mỗi expert nóng riêng: ba lần giải lượng tử, gom hàng, gate/up, down, tối đa sáu launch mỗi expert. Docs 4K có 6.454 expert nóng, chiếm 38.724 trong 52.780 launch.

`R11` gom tối đa ba expert nóng liên tiếp có tổng hàng padded không quá 640. Mỗi nhóm có một lần giải lượng tử gate/up cho cả nhóm, một lần gom hàng, một lần gate/up, một lần giải lượng tử down, rồi down từng expert theo thứ tự cũ: 4 + G launch thay cho 6G. Down giữ nguyên kernel `mma_dn` và thứ tự `fma` vào hàng đầu ra, nên kết quả trùng từng bit với `R8g`. Đây là bước R11b của astra. R11c (down theo nhóm với tổng riêng phần rồi gộp theo thứ tự) để sau, nếu đáng làm.

Ba kernel mới `mma_deq_grp`, `mma_gath_grp`, `mma_gu_grp` nằm trong `gpu/moe_group.ptx`. `gpu/gen_moe_group.py` sinh chúng từ `dequant`, `mma_gath`, `mma_gu` trong `gemv.ptx` bằng các phép thay chữ, mỗi mẫu phải khớp đúng một lần. Script kiểm rằng mọi dòng số học và đọc/ghi bộ nhớ (`mma.`, `fma.`, `cvt.rn`, `ld.global`, `st.global`, ...) giống hệt kernel gốc.

Vùng làm việc nằm trong `batch_tmp`, vùng này rảnh giữa router và combine: 1 MiB metadata (ID token và trọng số của mọi expert ứng viên, tải một lần mỗi lớp), 6 ma trận FP16, `XH` và `H` cho 640 hàng, tổng 16.908.288 byte. Không đủ chỗ thì lớp đó chạy đường cũ (`group_skip`). Expert quá 640 hàng cũng chạy đường cũ (`group_legacy_n`).

Đường nhóm không dùng vùng `self.mma`. Để chuỗi cấp VRAM, và vì thế số expert vừa card, giống hệt `R8g`, runtime vẫn gọi `mma_reserve(m)` sau mỗi lần giữ expert, đúng chỗ `mma_layer` sẽ cấp.

Khác với spec của astra:
- Không có bảng tile hay bảng job trên card. Kernel chọn expert theo ranh giới hàng và tile truyền qua tham số (`rb1`, `rb2`, `t1`, `t2`), con trỏ trọng số cũng truyền qua tham số.
- Biến `LLMK_GPU_MOE_GROUP` là cỡ nhóm (0 hoặc 1 tắt, 2, 3, lớn hơn 3 tính là 3), thay cho chế độ 0/1/2 cộng cỡ nhóm. Mặc định 3, đặt trong `ffn.rs` `group_size` (giá trị mặc định trong registry `llmk-env` chỉ để hiển thị; một test giữ hai chỗ khớp nhau).
- `moe_group.ptx` nối vào module PTX chung trong `load_module`, không nạp module riêng.

Test GPU `moe_group_matches_mma_layer_bitwise` dùng chín expert Q4/Q6 trộn trên 700 token, danh sách token chồng nhau, và so từng bit với `mma_layer` từng expert theo cùng thứ tự ở sáu kịch bản: nhóm 3 + 2 + 1; 1 + 17 + 607 token (656 hàng padded, phải tách); 16 + 17 + 592 (vừa 640 hàng); metadata có khoảng trống (như `hold_expert` trả `None`); nhóm, expert 641 hàng chạy đường cũ, nhóm; và thứ tự đảo. Test kiểm thêm rằng đảo thứ tự làm kết quả khác, và các lần gọi sai (656 hàng, 641 hàng, vượt metadata, token ngoài lô) bị từ chối trước khi xếp lệnh. Thử đột biến đảo thứ tự down trong `moe_group_in` thì test báo lỗi, nên test thật sự chạy trên GPU.

### `R11`: kết quả

Profile `R11d`, văn bản thường, ghim 20 GiB, cùng `LLMK_GPU_EXPERT_CAP=2048`, mỗi chế độ một lượt (log `verify-r11d/prof-*.log`):

| | nhóm 0 | nhóm 3 | mặc định (2 lượt) |
|---|---:|---:|---:|
| Prefill (s) | 8,87 | 8,59 | 8,65 / 8,61 |
| `launch_n` | 52.780 | 31.945 | 31.945 |
| `ov_mma_ms` | 660,0 | 164,7 | 187,9 / 153,2 |

Nhóm: 1.632 nhóm ba, 418 nhóm hai, 375 nhóm một, 347 expert chạy đường cũ, không lớp nào bị bỏ. `ov_short_n` và `arena_reclaim_n` bằng 0. Số launch bớt đúng bằng 5J − 4Q = 20.835, với J = 6.107 expert chạy theo nhóm và Q = 2.425 nhóm.

Bản đầu của mục này so profile `R8i` với `R11a` (8,99 → 8,57 s). Phép so đó sai: lượt `R11a` đặt `LLMK_GPU_EXPERT_CAP=2048`, còn lượt `R8i` dùng cap tự động (2.719), nên PLE và warm đã chênh khoảng 325 ms. Astra phát hiện lỗi này.

Thời gian host xếp lệnh cho expert nóng giảm khoảng 0,5 s, nhưng đồng hồ chỉ giảm khoảng 0,14 s. Theo astra, nhóm j kết thúc lúc max(nhóm trước xong, host xếp xong, DMA trọng số xong) cộng thời gian tính. R11 chỉ rút ngắn phần host xếp, nên khi card hay DMA đang là chỗ chậm nhất thì đồng hồ không giảm tương ứng. Chưa đo được thời gian card của pha này thay đổi ra sao: grid khác có thể đổi occupancy và khoảng rỗi giữa kernel. Cần kprof cùng điều kiện (`plan-24.md` mục D4).

A/B ba cặp xen kẽ trên `R11a` (cùng đường chạy với `R11d` khi bật nhóm 3), prefill tok/s, trung vị (khoảng). ΔT là thời gian prefill của `R8i` trừ của `R11a` trong từng cặp. Log ở `ab11-*`, script `ab_r11a.sh`.

| Cấu hình | `R8i` | `R11a` | ΔT từng cặp (ms) |
|---|---:|---:|---|
| Văn bản thường, ghim | 449,54 (445,08–450,46) | 458,10 (452,52–465,97) | +295, +166, +148 |
| Văn bản thường | 395,28 (393,78–396,30) | 405,82 (389,95–410,78) | +420, −138, +237 |
| Prompt lặp, ghim | 500,21 (491,94–501,95) | 502,33 (500,83–516,64) | −18, +168, +254 |
| Prompt lặp | 450,95 (450,36–461,40) | 454,80 (452,33–462,90) | −126, +27, +241 |
| Cùng `R11a`, nhóm 0 với 3, văn bản thường, ghim | 444,23 (437,21–454,91) | 459,77 (443,86–461,31) | +93, +333, +137 |
| LRU 8 GiB, 64 token | 129,47 (127,89–135,67) | 134,31 (130,08–136,65) | +1.113, −1.267, +2.005 |

- Văn bản thường có ghim thắng cả ba cặp ở cả hai phép so. Phép so đáng tin nhất là cùng binary nhóm 0 với 3: ΔT trung vị +137 ms. Prompt lặp không ghim nằm trong nhiễu. LRU nhiễu hơn khác biệt cần đo.
- Decode không đổi theo thiết kế (ma trận trùng byte); tỉ số tok/s decode nằm trong nhiễu.
- Máy lúc đo: ứng dụng khác dùng khoảng 580–620 MiB VRAM, không có FFmpeg, GPU rỗi trước lượt chạy.
- Các số tuyệt đối thấp hơn lượt `R8g` ở vòng 7 (481,93 tok/s). Chỉ so trong từng cặp.

### `R11`: kiểm tra

Trên `R11a` (`0664fe6d178f6415`, log `verify-r11a/`):
- Ma trận 14 cấu hình trùng byte `R7` với nhóm 3 (`acc-r11a-g3`) và nhóm 2 (`acc-r11a-g2`).
- fmt và Clippy `-D warnings` sạch. `cargo test --workspace --release`: 212 đạt, 16 bỏ qua.
- Bật nhóm 3: reset 512 slot G3 mức 3 3/3, etab mặc định và hạn mức 2.300 MiB đạt, `gpu_matches_cpu` 44/44 với max |Δlogit| 0,00018.
- Reset ở cấu hình mặc định (2.719 slot): `reset_cycles_cross_kv_boundaries` lệch bit tại chỉ số 496643. Tắt nhóm, hoặc tắt arena, cũng lệch đúng chỗ đó, nên lỗi không do R11 gây ra. Các lượt reset trước đây đều chạy 512 slot cố định. Số slot mặc định không cố định chính sách expert, nên lệch này thuộc giới hạn đã ghi ở [D3](D3.md).

`R11b` (`081461506d5213c0`) định bật mặc định bằng cách đổi giá trị trong registry `llmk-env`. Astra chỉ ra giá trị đó chỉ để hiển thị: `parse()` trả `None` khi chưa đặt biến, nên `R11b` vẫn mặc định tắt nhóm, và ma trận `acc-r11b` chỉ kiểm lại đường cũ. Không dùng `R11b`.

### `R11d`: sửa sau review vòng 10

- **A1 (P0), mặc định thật vẫn là 0.** Sửa trong `group_size` như trên.
- **A2 (P1), metadata thiếu kiểm biên.** `moe_group_begin` nhận số token của lô và từ chối token ngoài lô. `MoeGroup` mang thêm số cặp đã chép (`entries`). `moe_group_run` kiểm `at + m` không vượt `entries`, `m` không quá 640, và cộng hàng có kiểm tràn.
- **A4 (P2), sức khỏe runtime.** `moe_group_run`, `mma_reserve` và `moe_mma` gọi `ensure_healthy`. Expert không được giữ mà sắp chạy trên card giờ là lỗi runtime, không còn là `debug_assert`.
- **C2 (P1), lỗi trả `batch_tmp` bị nuốt.** `release_batch_tmp` dùng `try_free_ptr`. Lỗi thì con trỏ vào `lost`, runtime đánh dấu hỏng và lỗi được trả về. Lối ra thành công của lô gọi `DevBufs::finish`, nên lỗi dọn dẹp dừng lô, kể cả trước `chunk_heads`.
- **C3 (P1), rollback upload dùng `free_ptr` không kiểm.** `release_backing` dùng chung chính sách với `evict_key`.

Chưa làm: A3 (lỗi nạp một kernel nhóm làm hỏng cả lúc mở GPU, dù đã tắt nhóm; chấp nhận được khi chỉ chạy trên RTX 4060), A5 (nhóm có thể đợi bản chép của expert sau; không sai logits, cần đo trước), `--check` cho `gen_moe_group.py`, `generation` cho `batch_tmp`, dấu vân tay cho test reset.

Kiểm tra `R11d` (`2e681889b32c2733`, log `verify-r11d/`):
- Không đặt biến nào, ma trận 14 cấu hình trùng byte `R7` (`acc-r11d`), và profile cho thấy đường nhóm chạy thật (`group_3=1632`, `launch_n=31945`).
- fmt và Clippy `-D warnings` sạch. `cargo test --workspace --release`: 214 đạt, 16 bỏ qua.
- Reset 512 slot G3 mức 3 3/3, etab mặc định và hạn mức 2.300 MiB đạt, `gpu_matches_cpu` 44/44.

### Việc kế tiếp sau vòng 8

Astra đổi thứ tự thành R8e → R9 → R10 → xem lại R11c, vì thời gian quét LRU đo được (227–349 ms tính cả warm) lớn hơn mức 150 ms ghi trước đó, còn R11c chỉ bớt được tối đa 1.632–3.682 launch (12–27 ms host).

| Thứ tự | Bước | Lợi dự kiến, docs 4K có ghim |
|---|---|---:|
| 1 | R8e, chỉ mục LRU cho expert rảnh | 60–180 ms |
| 2 | R9, chồng beta/gate DeltaNet với projection | 100–300 ms |
| 3 | R10, tải trước expert lớp sau | 200–700 ms |
| 4 | R11c, down theo nhóm | 0–100 ms |

Đặc tả R8e nằm ở `gpt/plan-24.md` mục F.

## Vòng 9: R8e, M0, P1b, thử HC FP16 và đổi cổng KL (15/12/2026)

### R8e: giữ mặc định tắt

`LLMK_GPU_EXPERT_LRU_INDEX` mặc định `0`. Ở warm, chỉ mục LRU bớt 38,6 ms chọn slot nhưng thời gian chép tăng 38,2 ms, vì DMA mới là giới hạn. Decode prompt lặp chậm 1,6% vì `stamp_cached` gỡ rồi chèn lại cây rảnh ở mỗi lần trúng (khoảng 500 lần mỗi token). Hai số decode +4,5% và +3,1% ghi trước đây không dùng được: ID sinh lệch từ token 57/91 ngay cả giữa hai lượt cùng cấu hình. Lazy LRU của Neon đúng hướng nhưng diff không biên dịch; để sau.

### M0: kprof trên R8e

docs_4000, `--ram 24GiB`, cap 2.048, batch 4096, stage 7. Lượt sạch có ghim: prefill 8,75 s, span kernel 7,70 s, tổng kernel 4,87 s (card bận 63%). Lượt ghim đầu tiên bất thường (đăng ký ghim 12,25 s thay vì khoảng 2 s) nên bỏ. Mọi lượt có cùng `prefill_last_residual` và cùng 4.008 ID. Log `~/llmk-opt/v3_1213/m0/`.

| Nhóm kernel | ms |
|---|---:|
| MoE MMA (R11 bớt 232 ms so với tắt gom) | 1.422 |
| HC | 1.331 |
| Projection `mma_proj` | 662 |
| Attention (`part_rows8` 437) | 476 |
| `gemv_rows` (660 lần) | 405 |
| DeltaNet | 313 |

Không ghim thì thời gian chép tăng 1,5 s và kernel MoE chậm thêm 214 ms vì tranh băng thông với DMA.

### P1b: bỏ phần đệm 0 khi chép expert

Catalog cấp mỗi expert theo cỡ lớn nhất (Q6_K-down, 2.039.808 B), nên expert Q4_K-down ở 20 lớp kèm 270.336 B số 0 bị chép qua PCIe. Astra sửa `insert_expert` để chỉ chép ba ma trận thật; cỡ slot giữ nguyên. Claude thêm làm tròn slot staging lên bội 2 MiB để slot đã cấp cho Q4_K không phải cấp lại (kèm `copy_sync`) khi gặp Q6_K. Bộ đếm mới `pad_skip_mb` trong dòng `LLMK_PROFILE`.

- Bớt 1,56 GB PCIe mỗi prefill docs 4K (1,27 GB prefill, 0,28 GB warm); warm nhanh hơn khoảng 20 ms.
- Trùng byte 14/14; fmt, Clippy, 221 test đạt (16 bỏ qua). Binary `P1b.exe`, SHA `d7b5942b6a7ea44e`.
- A/B 4 cặp xen kẽ, docs có ghim: prefill trung vị R8e 452,8 (429,6–458,0), P1b 447,1 (442,4–462,0) tok/s; tỷ lệ từng cặp 0,989 / 0,976 / 1,018 / 1,030. Trong nhiễu: DMA đang bị che sau GPU. Giữ vì trùng byte và có ích khi GPU nhanh hơn.

### Khả thi 1.000 tok/s

Astra và Neon cùng trả lời ở `gpt/plan-28.md`, `gpt/neon-28.md`. Cận vật lý khoảng 1,6 s; cần giảm tổng kernel từ 4,87 s xuống 2,2–2,8 s và phần ngoài kernel từ khoảng 3,9 s xuống dưới 1,2 s. Cả hai cho rằng bắt buộc ghim RAM và phải đổi số học có kiểm KL.

| Mức ràng buộc | Astra | Neon |
|---|---|---|
| Giữ số học | 2%, tốt nhất 635–727 tok/s | 5–10%, 770–890 tok/s |
| Đổi số học qua cổng KL | 20%, 816–930 tok/s | 30–40%, 950–1.175 tok/s |
| Đổi thêm định dạng trọng số (không mất dữ liệu) | 30%, 851–976 tok/s | 55–65%, 1.110–1.330 tok/s |

Cả hai coi HC FP16 qua cổng KL là phép thử quyết định.

### Thử HC trên tensor core (chỉ trong bản sao `ws-neon`, chưa vào repo chính)

`LLMK_GPU_HC_MMA` (chỉ prefill theo lô, lúc đó mặc định 0, `=0` trùng byte R8e; nay mặc định 5 và Đợt dọn cờ 3 (21/12/2026, `docs/DON_CO_LLMK.md`) chỉ giữ 0, 5, 6–8). Đo trên docs_4000 và prompt lặp, 8 bước, so tham chiếu F32. Thời gian HC là kprof một lượt; R8e 1.334 ms.

| Chế độ | Cách tính | HC (ms) | Docs: bước trượt quy tắc cũ | Docs: KL trung bình | Lặp: KL lớn nhất |
|---|---|---:|---:|---:|---:|
| R8e | FP32 | 1.334 | | 0,0345 | 0,00030 |
| 1 | up FP16 | 914 | 5/8 | 0,0340 | 0,00066 |
| 2 | up+down FP16 | 842 | lệch top-1 bước 2 | | 0,00065 |
| 3 | up, activation hi+lo | 1.027 | 4/8 | 0,0263 | 0,00020 |
| 4 | up+down, activation hi+lo, split-K | 770 | 5/8 | 0,0338 | 0,00006 |
| 5 | như 4, tách cả trọng số | 1.009 | 5/8 | 0,0316 | 0,00012 |
| 6 | **FP32 thuần, chỉ đổi thứ tự cộng**, up+down | | 4/8 | 0,0348 | 0,00013 |
| 7 | như 6, chỉ up | | 5/8 | 0,0340 | 0,00052 |

Tách hi+lo theo Ootomo & Yokota (2022), tiếp nối cách tách số của Dekker và Ozaki. Giải lượng tử Q4_K/Q6_K sang FP16 không chính xác tuyệt đối (sai số tương đối tới 1/2049), nên chế độ 5 tách cả trọng số. Chế độ 6 cho kết quả xác định: chạy hai lần trùng byte. Mỗi tích giống hệt kernel cũ, chỉ đổi cách chia khối và cây cộng. Top-1 trùng tham chiếu ở mọi chế độ. Log `kl_hc.log`, `kl_hc2.log`, `kl_hc3.log`.

Kết luận: trên văn bản thường, quy tắc "không xấu hơn R7 quá min(0,0005; 1%)" theo từng bước thực chất đòi trùng byte. Phép tính FP32 không đổi độ chính xác, chỉ đổi thứ tự cộng, cũng trượt. KL bước 5 dao động 0,0095–0,027 chỉ vì thứ tự cộng. Theo KL trung bình, các chế độ hi+lo nằm trong hoặc dưới dải nhiễu FP32. Chế độ 4 vẫn cao hơn dải FP32 ở bước 5 và 8 (0,046 và 0,016 so với 0,027 và 0,012), nhưng dải mới đo từ hai mẫu.

### Quyết định (15/12/2026): đổi cổng KL

Chủ dự án đồng ý thay quy tắc theo từng bước ở trên bằng cổng dựa trên dải nhiễu:

- Tập kiểm 12 prompt × 32 bước, teacher forcing theo chuỗi của tham chiếu F32 (`LLMK_ACT_F32=1`, từng token), như `gpt/plan-20.md` mục 3. Chọn prompt trước, không đổi sau khi thấy kết quả ứng viên.
- Dải nhiễu: R7 và các biến thể FP32 chỉ đổi thứ tự cộng (chế độ 6, 7 và thêm 1–2 cách chia khác).
- Ứng viên đạt khi: không thêm bước sai top-1; KL trung bình mỗi prompt không vượt mức cao nhất của dải; ở từng bước, KL không vượt mức cao nhất của dải tại bước đó cộng một biên nhỏ, chốt khi dựng cổng.
- Thay đổi trùng byte với R7 vẫn chỉ cần kiểm trùng byte.

### Dựng cổng và chấm HC (astra, `gpt/plan-29.md`, `gpt/plan-30.md`)

12 prompt khoá SHA trong `~/llmk-opt/v3_1213/gate/prompts.txt`: docs, rep, ba văn bản thường (river, music, bread), hai đa ngôn ngữ (rail, gallery), hai mã nguồn (rust, python), một CSV, `sparse` (sinh qua vị trí 2.048), `batch` (hai lô 4.096 + 16). Cờ CLI mới `--force-ids` ép chuỗi ID của tham chiếu F32. Dải nhiễu gồm R8e và ba biến thể FP32 chỉ đổi thứ tự cộng (chế độ 6, 7, 8; 8 chia K của HC down 4 đoạn thay vì 8).

Ngưỡng astra khoá trước khi chấm (trần từng bước = max dải + 10%, trung bình prompt ≤ max dải, không thêm lỗi top-1 so với R8e) loại cả ba ứng viên, nhưng cũng loại chính các đối chứng FP32: khi bỏ riêng từng đối chứng ra chấm, 226/1.536 bước vượt trần và chế độ 6, 7, 8 thêm 4, 5, 8 lỗi top-1.

Chấm đối xứng (`gate_sym.py`): mỗi cấu hình chấm bằng cổng dựng từ ba đối chứng còn lại; ứng viên lấy trung bình bốn bộ ba.

| Cấu hình | Top-1 /384 | KL trung bình 12 prompt | Bước vượt trần | Prompt vượt trung bình | Lỗi top-1 mới |
|---|---:|---:|---:|---:|---:|
| Đối chứng R8e, 6, 7, 8 | 357–365 | 0,027–0,034 | 52–60 | 2–4 | 0–8 |
| HC 3 | 365 | 0,030 | 65 | 2,5 | 6 |
| HC 4 | 360 | 0,039 | 67 | 4,25 | 8 |
| HC 5 | 361 | 0,029 | 50 | 2,75 | 7 |

**Quyết định (15/12/2026):** chủ dự án đổi quy tắc cổng: ứng viên đạt khi mọi chỉ số chấm đối xứng nằm trong khoảng của các đối chứng FP32. Theo đó nhận **HC chế độ 5**; chế độ 3 và 4 trượt ở số bước vượt trần. HC 5 cắt khoảng 325 ms GPU ở HC (kprof); lợi wall chưa đo bằng A/B.

A/B 4 cặp xen kẽ trên repo chính (`MAIN32.exe`, docs_4000, có ghim, 256 token): HC 0 trung vị 496,1 tok/s (484,5–503,1), HC 5 526,7 (521,6–531,8); tỷ lệ từng cặp 1,073 / 1,050 / 1,093 / 1,042, bớt trung vị 469 ms mỗi prefill. Decode không đổi (42,9 và 42,8 tok/s). Mức nền lần này cao hơn A/B P1b (447–453) do trạng thái máy; chỉ so trong cặp. **Quyết định (15/12/2026): `LLMK_GPU_HC_MMA` mặc định 5.** Từ đây ma trận trùng byte của thay đổi khác phải chạy với cùng giá trị HC ở cả hai bên.

Chạy cổng trong một tiến trình (`gate.rs`, reset cache giữa các mục): chấm một cấu hình 12 prompt mất 102 s thay vì 422 s, logits trùng byte 384/384 với chạy riêng; trùng byte 14/14 khi không dùng cờ.

## Vòng 10: giữ warm, bớt đồng bộ, router nhiều token (astra, 15/12/2026)

Astra đo dòng thời gian từng lớp (`~/llmk-opt/v3_1213/host/timeT-summary.txt`) rồi thử bốn cờ, đều trùng byte. Bảng là A/B 4 cặp xen kẽ của astra trên docs_4000 có ghim, mọi bên HC 5, so với `MAIN32.exe`:

| Cờ | Việc | Prefill trung vị | So với nền |
|---|---|---:|---:|
| nền | | 539 | |
| `LLMK_GPU_KEEP_WARM` | giữ ứng viên warm trong cache khi prefill, warm cuối lô ngắn lại | 561 | +4,3% |
| + `LLMK_GPU_PREFETCH_NEXT` (R10) | tải trước expert lớp sau qua vùng riêng | 496 | −7,5%, **bỏ** |
| + `LLMK_GPU_BATCH_ASYNC` | `gbuf` sống suốt lô; đọc beta qua event, chồng với projection; metadata attention chép trên stream tính; combine sau MoE không đợi | 590 | +10,1% |
| + `LLMK_GPU_ROWS_TILE` | `gemv_rows` (router, indexer) 4 token × 4 hàng mỗi CTA, giữ 128 dãy cột và cây cộng FP32 nên trùng bit | 621 | +15,3% |

Ba cờ giữ lại bật mặc định. Tổ hợp ba cờ trùng byte 14/14 (HC 0).

Kiểm trên repo chính (`MAIN34.exe`, SHA `21843a5e4d4883cc`): fmt, Clippy sạch, 233 test đạt (17 bỏ qua), trùng byte 14/14 với HC 0. A/B 4 cặp so với `MAIN33.exe` (chỉ khác ba cờ, cả hai HC 5 mặc định): trung vị 530,0 (525,6–532,0) → **597,1 tok/s** (586,3–601,4); tỷ lệ từng cặp 1,142 / 1,135 / 1,106 / 1,116; bớt trung vị 838 ms. Decode không đổi (43,1 và 43,2 tok/s), ID sinh trùng.

## Việc tiếp theo

Danh sách dưới đây viết sau vòng 5. Vòng 6 đã chốt thứ tự R8 → R11 → R9 → R10 ở trên. R8 đã xong ở vòng 7; bước kế tiếp là R11 (có thể làm R8e trước nếu đo thấy thời gian quét đáng kể). Các mục chưa nằm trong bốn bản đó vẫn để tham khảo.

1. **Giảm chi phí mở của ghim RAM.** Đăng ký từng expert ngay lần đầu nó được chép (80 µs thay cho 200 µs chép), thay vì đăng ký hết lúc mở. Cần giữ phần chừa 1 GiB khi driver từ chối giữa chừng.
2. **DeltaNet: tính beta/gate trên CPU chồng với projection trên card** (0,15–0,40 s, giữ bit). `rt.rs` `delta_impl` hiện đọc `ba`, tính 3,84 triệu cặp sigmoid/softplus tuần tự rồi mới xếp projection.
3. **Gom hàng PLE trong lúc khởi tạo và chạy lớp 0** (0,12–0,25 s, giữ bit). PLE chỉ ở lớp 1 nên chỉ che được thời gian trước lớp đó.
4. **Dùng lại vùng tạm của HC và attention, bớt chặn ở bước chọn vị trí** (0,10–0,30 s). Phải vô hiệu graph G3 khi đổi địa chỉ.
5. **Chép trước expert của lớp sau** (0,20–0,55 s sau khi đã ghim). Dùng vùng tải trước tách khỏi cache LRU, chỉ nhận expert vào cache sau khi router xác nhận, để giữ trùng byte.
6. **PLE trên card** (0,35–0,60 s). Sigmoid và SiLU dùng `exp` của CRT, card không tái tạo đúng bit. Phải kiểm KL lại, biên chỉ còn 0,000044.

Astra đánh giá: chưa đủ lợi đã xác định để cam kết 600 tok/s nếu không có thêm một thay đổi lớn về kernel hoặc lịch thực thi. Phần expert nóng trên card (1,3–1,5 s) là nút nghẽn kế tiếp của MoE.
