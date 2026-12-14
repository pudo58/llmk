# llmk

Hybrid CPU + GPU (CUDA) inference runtime for Qwen4 MoE, written in Rust with no external crates. The planner decides what stays in RAM/VRAM before the decode graph runs. Current target: **Qwen4-35B-A3B Q4_K_M**, about **45.9 tok/s** greedy decode on an RTX 4060 8 GB + i5-13400F + 32 GB DDR4 (`--gpu`, 656 tokens bit-identical to the CPU path). This is not a llama.cpp clone; llama.cpp is only the external reference.

Runtime suy luận lai CPU + GPU (CUDA) cho Qwen4 MoE, viết bằng Rust, không dùng crate ngoài. Planner quyết định phần nào nằm trên RAM/VRAM trước khi chạy đồ thị decode. Forward thật nằm ở `llmk-qwen4` (`exp/` là đường Qwen4-35B-A3B thật, `block_group` là đường cấu hình thu nhỏ của mốc 6). `Session::step_token` trong `llmk-core` cố ý trả `ForwardPending`.

## Nền tảng

| Nền tảng | CPU | GPU (`--gpu`) |
| --- | --- | --- |
| Windows x86-64 | Có (AVX2/FMA, fallback scalar) | Có: CUDA Driver API nạp động từ `nvcuda.dll`, không cần CUDA toolkit; kernel là PTX viết tay nhúng trong binary |
| Linux x86-64 | Có | Chưa: backend GPU đang `#[cfg(windows)]`, `--gpu` trả lỗi |
| Linux aarch64 | Biên dịch được (CI `cargo check`), đường scalar | Chưa |

`--gpu` cần GPU NVIDIA kiến trúc Ampere trở lên (RTX 30xx/40xx, A-series tương ứng) vì PTX khai báo `.target sm_80`. Card cũ hơn (RTX 20xx, GTX 16xx) sẽ lỗi khi nạp module.

## Crate

| Crate | Vai trò |
| --- | --- |
| `llmk-env` | Registry biến môi trường `LLMK_*` |
| `llmk-core` | GGUF, planner, cache expert, probe băng thông |
| `llmk-cpu` | GEMV CPU, dot kiểu llama.cpp, pool luồng |
| `llmk-qwen4` | Đồ thị decode Qwen4, greedy, backend GPU (`src/gpu/`: `drv/` driver CUDA, `rt.rs` runtime, `gemv.ptx` kernel) |
| `llmk-cli` | Lệnh `llmk` |

## Lệnh

```text
llmk probe [--ssd-file-mib 1024]
llmk tensors --model MODEL
llmk plan --model MODEL --ram 24GiB [--state 256MiB] [--ssd-file-mib 1024] [--gpu]
llmk run --model MODEL --ids-file IDS --ctx 4096 --max-new 128 --ram 24GiB [--state 256MiB] [--gpu]
llmk bench --model MODEL --ids-file IDS --ctx 4096 --max-new 128 --ram 24GiB [--state 256MiB] [--json] [--gpu]
llmk tune --model MODEL --ids-file IDS --ctx 4096 --max-new 128 --ram 24GiB [--gpu] [--repeats 3] [--min-gain 3] [--try TÊN=GIÁ_TRỊ] [--tune-file FILE]
llmk serve --model MODEL --ctx 4096 --ram 24GiB [--state 256MiB] [--gpu]
```

`tune` ([D6](docs/D6.md)) đo vài cấu hình `LLMK_*` đang mặc định tắt bằng chính lệnh `bench`, chỉ nhận cấu hình sinh đúng ID và nhanh hơn mặc định ở mọi lượt, rồi lưu vào `MODEL.llmk-tune` theo card, driver, model và trần RAM. `run`/`bench` thêm `--tuned` để dùng cấu hình đó; biến `LLMK_*` bạn tự đặt luôn thắng giá trị tune.

`serve` ([D7](docs/D7.md)) mở model một lần rồi nhận từng dòng `gen MAX_NEW ID ID ...` trên stdin và trả `ok ID ...` trên stdout. Mỗi yêu cầu bắt đầu từ chuỗi rỗng; `stop` dừng yêu cầu đang chạy, `quit` thoát. Chỉ một chuỗi chạy tại một thời điểm.

`probe` in băng thông RAM một luồng và nhiều luồng, cùng đọc đĩa tuần tự và ngẫu nhiên. Planner dùng RAM nhiều luồng và tốc độ đọc ngẫu nhiên. File thử SSD mặc định 1 GiB. Chưa có tokenizer: `run`/`bench` nhận file token id (`--ids-file`).

## Build, test, bench

```text
cargo build --release
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
```

Test cần model thật hoặc GPU đều `#[ignore]` (CI chỉ chạy cấu hình thu nhỏ):

```text
# GPU khớp CPU (44/44 top-1), cần GPU + file GGUF
LLMK_GGUF=/path/Qwen4-35B-A3B-Q4_K_M.gguf LLMK_ACT_F32=1 cargo test --release -p llmk-qwen4 --test gpu_matches_cpu -- --ignored --nocapture
# 128 token greedy so với llama.cpp (tiêu chí khớp: ref/LLAMACPP_BASELINE.md)
LLMK_GGUF=/path/Qwen4-35B-A3B-Q4_K_M.gguf cargo test --release -p llmk-qwen4 --test llamacpp_greedy_128 -- --ignored --nocapture
# Bench decode trên GPU
LLMK_PROFILE=1 target/release/llmk bench --model /path/Qwen4-35B-A3B-Q4_K_M.gguf --ids-file ids.txt --ctx 4096 --max-new 256 --ram 24GiB --gpu
```

`crates/llmk-qwen4/src/gpu/gemv.ptx` có phần sinh bởi `gen_gemv2.py`. Sửa kernel v2 thì sửa script rồi chạy `python3 crates/llmk-qwen4/src/gpu/gen_gemv2.py`; CI kiểm tra `gemv.ptx` khớp script. File PTX và script luôn dùng LF (`.gitattributes`).

## Biến môi trường `LLMK_*`

Mặc định là cấu hình nhanh nhất đã đo; các biến dưới đây dùng để A/B, gỡ lỗi hoặc chạy test. Mọi biến khai báo một lần trong `crates/llmk-env`, và đó là nơi duy nhất đọc môi trường. Test `registry` của crate này báo lỗi khi bảng dưới lệch với code. Lệnh `llmk` cảnh báo ra stderr khi gặp tên `LLMK_*` lạ hoặc giá trị sai kiểu, rồi dùng mặc định.

| Biến | Mặc định | Tác dụng |
| --- | --- | --- |
| `LLMK_THREADS` | 3/4 số luồng logic | Số luồng decode CPU (cũng dùng cho `examples/gemv_bench`) |
| `LLMK_PROFILE` | tắt | Đặt (giá trị bất kỳ) để in thời gian từng phần mỗi token, kèm bộ đếm cache expert RAM (`ram_hit`, `ram_miss`, `ram_read_mib`, `ram_io_ms`, `ram_alloc_ms`, `ram_evict_ms`) |
| `LLMK_DIRECT_IO` | bật | Chỉ có tác dụng ở chế độ LRU: đọc expert không đệm (Windows `FILE_FLAG_NO_BUFFERING`, căn lề 4096 byte), để page cache không giữ thêm một bản expert ngoài `--ram`. `0`: đọc qua page cache như trước. Linux chưa hỗ trợ, luôn đọc có đệm |
| `LLMK_ACT_F32` | tắt | `1`: bỏ lượng tử hoá activation Q8_K, dùng f32 (chậm hơn; dùng để so hai bản build, bắt buộc cho `gpu_matches_cpu`) |
| `LLMK_FORCE_SCALAR` | tắt | `1`: tắt AVX2/FMA trên x86-64, chạy đường scalar |
| `LLMK_GPU_ROUTE` | bật | `0`: tắt route MoE trên card (L16), quay về chọn expert trên host |
| `LLMK_GPU_ATTN` | bật | `0`: tắt attention decode trên card (L11), quay về lõi CPU trùng bit |
| `LLMK_GPU_ATTN_SPARSE` | bật | Bước 3B: attention có indexer (> 2.048 vị trí) trên card: q/khoá indexer chạy GEMV trên card, host chọn khối, kernel `attn_gather` gom K/V được chọn rồi chạy `attn_part`/`attn_merge`. `0`: về lõi CPU. 4.000 token, 24 GiB: `attn_ms` 30,7 s → 14,2 s, prefill 98,2 s → 82,7 s (token sinh ra giống hệt; logits lệch nhẹ so với lõi CPU, KL ≤ 4e-4) |
| `LLMK_GPU_DENSE_STAGE` | `7` | [Prefill GPU theo lô](docs/PREFILL_GPU.md). `0` dùng đường Step B, `1–4` DeltaNet, `5` thêm attention, `6` thêm shared expert MMA, `7` giảm sao chép activation MoE. |
| `LLMK_GPU_DENSE_WINDOW` | `512` | Số hàng activation DeltaNet mỗi cửa sổ, từ 64 đến 4096, làm tròn lên bội 64. |
| `LLMK_GPU_DENSE_TILE` | `32x32` | `16x64` thử warp tile rộng hơn cho GEMM projection. |
| `LLMK_GPU_EXPERT_CAP` | tự động | Giới hạn trên số expert trong VRAM để so sánh khi dung lượng trống thay đổi. |
| `LLMK_GPU_DENSE_GEMM` | bật | Bước 7: prefill theo lô tính key/value PLE (`ple_key`, `ple_value`) của cả lô bằng GEMM `q4gemm8` trên card, phần gate/norm từng token và conv nhân quả chạy song song trên pool (cùng phép tính). `0`: PLE từng token như trước. 24 GiB `dense_ms` 2,00/7,41/14,65 s → 1,51/5,16/9,74 s, prefill 400/2.000/4.000 token 10,30/38,91/80,26 s → 9,86/36,29/74,30 s; token sinh ra giống hệt |
| `LLMK_GPU_HC_BATCH` | bật | Bước 8: prefill theo lô chạy HC (trước attention/DeltaNet ở lượt 1 của DeltaNet, và trước FFN ở mọi lớp) cho cả lô trong vài launch: kernel `hcb_rms`/`hcb_ss`/`hcb_mix` + GEMM `q4gemm8`/`q6gemm8`, khối 256 token, residual từng token qua bảng con trỏ. `0`: HC từng token như trước. Token sinh ra giống hệt |
| `LLMK_GPU_IDX_BATCH` | bật | Bước 9: prefill theo lô, lớp attention: HC trước khối của cả lô theo lô (`hc_batch`), và với attention có indexer thì q/khoá indexer của các token quá `indexer_topk` vị trí tính trước cả lô trên card (GEMV từng token, một lần đợi), đưa vào `positions_q`. `0`: tắt phần indexer (HC attention theo lô theo `LLMK_GPU_HC_BATCH`). 4.000 token, 24 GiB: `attn_idx_ms` 5,24 s → 2,17 s; token sinh ra giống hệt |
| `LLMK_GPU_G3` | `0` | [G3 khi decode](docs/DECODE_G3.md). `1` gộp convolution, SiLU, L2 của DeltaNet, `2` chạy HC bằng CUDA Graph, `3` bật cả hai. Thử nghiệm trên Windows. |
| `LLMK_GPU_G4` | `0` | [G4 khi decode greedy](docs/DECODE_G4.md). `1` chọn top-1 trên GPU, `2` chuẩn bị thêm embedding và PLE cho một token dự đoán. Windows, tắt khi profile hoặc ghi logits. |
| `LLMK_VERIFY` | `0` | [D5](docs/D5.md): số token đoán trước tối đa mỗi lượt khi decode greedy trên GPU (1–14). Token đoán bằng n-gram, chạy cùng token hiện tại trong một lượt theo lô và chỉ được nhận khi trùng kết quả greedy của LM head; đoán sai thì khôi phục chuỗi rồi chạy lại từng token. `0` tắt |
| `LLMK_GPU_G2` | `2` | [Sparse attention khi decode](docs/DECODE_G2.md). `0` gom K/V như cũ, `1` đọc KV trực tiếp, `2` thêm đọc sớm indexer và chọn block song song với Q/K/V. |
| `LLMK_GPU_G1` | tự động | [G1 khi decode](docs/DECODE_G1.md). `1` lọc expert theo lớp và chép sớm, `2` thêm dự đoán lớp kế, `0` dùng chính sách cũ. Mặc định `1` sau prefill có làm nóng cache nếu chưa đặt `LLMK_GPU_ADMIT`. |
| `LLMK_GPU_INSERT` | `2` | Số expert miss mỗi lớp được chép lên VRAM mỗi token |
| `LLMK_GPU_ADMIT` | `16` | Cửa sổ (token) của bộ lọc nhận expert: expert miss chỉ được chép lên card nếu đã miss trong N token gần nhất; `0` nhận mọi expert miss |
| `LLMK_PREFILL_BATCH` | `4096` | Prefill theo lớp: mỗi lô tối đa N token prompt đi qua từng lớp (HC, DeltaNet/attention vẫn theo thứ tự token), expert trượt của cả lô gom theo expert, mỗi expert đọc từ cache RAM và chép lên card nhiều nhất một lần mỗi lớp. Mặc định cả prompt (tới 4096 token) là một lô; activation lô lớn thiếu VRAM thì tạm gỡ expert LRU trên card, trả lại sức chứa khi giải phóng. `0`/`1`: nạp từng token như trước. Token sinh ra giống hệt (hash 656 token không đổi) |
| `LLMK_PREFILL_TAIL` | tự chọn | Số token cuối prompt vẫn nạp từng token khi prefill theo lô. Không đặt: `0` khi cache RAM giữ được ít nhất nửa số expert (24/20/16 GiB, cache card được làm nóng bằng `LLMK_PREFILL_WARM`), `128` khi RAM nhỏ hơn (vd. 8 GiB: đuôi để lại thứ tự LRU RAM tốt hơn cho decode) |
| `LLMK_PREFILL_WARM` | `128` | Khi không có đuôi: đếm tần suất (lớp, expert) router chọn trong N token cuối của lô prefill, rồi chép số slot card expert nóng nhất lên VRAM (nguội trước, nóng nhất vào sau cùng = đầu MRU) từ cache RAM, không đọc SSD. `0`: tắt |
| `LLMK_PREFILL_WARM_RAM` | `1` | Trước khi làm nóng card, đưa expert của cửa sổ về đầu LRU cache RAM theo lần dùng gần nhất (đọc SSD phần còn thiếu), sau đó đẩy expert đã lên card xuống cuối LRU RAM. `0`: tắt |
| `LLMK_LOGITS_DUMP` | — | Đường dẫn file: ghi logits f32 (LE) của mỗi bước sinh nối tiếp vào file. Dùng cho `ref/prefill_check.ps1` (Bước 6): so prefill mặc định với prefill chính xác từng token (`LLMK_PREFILL_BATCH=1`) theo top-1, max \|Δlogit\|, KL và chuỗi greedy |
| `LLMK_PREFILL_GPU` | bật | Prefill theo lô: chép expert trượt của lớp lên VRAM và tính trên card thay vì CPU. `0`: tính trên CPU |
| `LLMK_PREFILL_GEMM` | tắt | `1`: prefill theo lô gom các token dùng cùng một expert trượt rồi chạy kernel nhiều vector `q4gemm8`/`q6gemm8` (mỗi khối lượng tử đọc một lần cho 8 token, từng vector trùng từng bit với `q4gemv2`/`q6gemv2`) một lần mỗi expert. Trên RTX 4060 chậm hơn 2–5% vì prefill bị giới hạn bởi việc chép expert lên card qua PCIe, nên mặc định tắt |
| `LLMK_PREFILL_DEFER` | bật | Prefill theo lô: router MoE của từng token không đợi card; kết quả router + HC chép sang ô trên card và đọc một lần mỗi lớp. `0`: đợi từng token như trước. Token sinh ra giống hệt |
| `LLMK_GPU_DELTANET` | bật | Prefill theo lô: DeltaNet hai lượt trên card. Lượt 1 tính HC + `ba` cho cả lô, đọc `ba`/`inject` một lần mỗi lớp; lượt 2 chạy qkv/conv/L2/GDN/proj từng token không readback. `0`: tắt. Token sinh ra giống hệt. Bật mặc định từ Bước 3 (cả prompt một lô): 24 GiB `linear_ms` 2,85 s → 1,02 s (400 token), 14,3 s → 5,1 s (2.000), 28,6 s → 10,3 s (4.000); prefill 400/2.000/4.000 token 10,03/38,80/99,77 s → 9,68/37,34/96,79 s; 16 GiB DIO 23,26 → 25,11 tok/s, 8 GiB DIO 17,21 → 17,41 tok/s (đo liền nhau) |
| `LLMK_PAR_READ` | 4 | Số luồng (mỗi luồng một handle, giới hạn 1–16) đọc song song các expert trượt RAM của một lô (`with_experts`, `with_experts_stream`), khi lô có từ 2 expert trở lên (kể cả decode). `1`: đọc tuần tự như cũ. Cùng byte, cùng slot LRU, token sinh ra giống hệt |
| `LLMK_READ_GAP` / `LLMK_READ_RUN` | 1 / 16 | Khi đọc lô: xếp expert trượt theo (lớp, ID), gộp các expert cùng lớp có ID cách nhau không quá `GAP` (và cả đoạn trải không quá `RUN` ID) thành một lần đọc mỗi phần gate/up/down. Giá trị giới hạn 1–256 |
| `LLMK_PREFILL_STREAM` | bật | Prefill theo lô: expert trượt RAM của một lớp đọc song song ở nền (theo thứ tự lớp, ID) trong lúc expert đã đọc xong được chép lên card ngay; cùng slot LRU, cùng byte, token sinh ra giống hệt. `0`: đọc xong cả lớp rồi mới chép |
| `LLMK_GPU_KERNEL_PROFILE` | tắt | `1`: đo thời gian GPU từng kernel bằng cặp cuEvent (thêm đồng bộ, không dùng khi đo tốc độ) |
| `LLMK_GPU_MEM` | tắt | `1`: in dòng `LLMK_GPU_MEM` ở mỗi mốc pha (mở model, cấp vùng prefill, đỉnh prefill, sau prefill, sau làm nóng, sau decode, reset) gồm VRAM trống, phần llmk đang giữ và đỉnh của pha, chia theo trọng số, expert, trạng thái chuỗi, scratch và vùng tạm, cùng số slot, số lần cấp phát, RSS và RAM trống. Xem [D3](docs/D3.md). Không dùng khi đo tốc độ |
| `LLMK_GPU_VRAM_LIMIT` | tắt | Hạn mức (MiB) cho tổng bộ nhớ device llmk được cấp, kể cả trọng số ghim. Vượt hạn mức thì lời cấp phát trả lỗi thiếu VRAM như driver. Dùng để thử đường thiếu VRAM và giữ cùng sức chứa khi A/B |
| `LLMK_PREFILL_ARENA` | bật | D3: residual và đầu ra MoE của lô prefill nằm trong một khối device thay vì một lần cấp phát mỗi token. `0`: cấp từng token như trước |
| `LLMK_GPU_MOE_ROUTE_BATCH` | bật | Bước A2: prefill theo lô chạy router và shared expert của cả lô trên card. `0`: router từng token |
| `LLMK_GPU_MOE_COMB_BATCH` | bật | Bước A: prefill theo lô combine MoE của cả lô trong một launch (`hcb_comb`). `0`: combine từng token |
| `LLMK_GPU_MOE_MMA` | bật | Bước B: expert trượt được nhiều token của lô dùng thì chạy GEMM FP16 Tensor Core trên card. `0`: về đường từng token của Bước A2 |
| `LLMK_GPU_MOE_MMA_MIN` | `16` | Số token tối thiểu của lô dùng chung một expert trượt để expert đó đi đường `LLMK_GPU_MOE_MMA` |
| `LLMK_TIMING` | tắt | `1`: in thêm thời gian nạp model, TTFT và phân vị p50/p95 mỗi token từ token thứ hai |
| `LLMK_PLAN` | tắt | `1`: in [kế hoạch thực thi](docs/D2.md) từng lớp ra stderr khi mở model |
| `LLMK_GGUF` | — | Đường dẫn GGUF cho các test `#[ignore]` (`gpu_matches_cpu`, `llamacpp_greedy_128`) |
| `LLMK_QWEN4_GGUF` | — | Như `LLMK_GGUF`, được ưu tiên trong `llamacpp_greedy_128` và test cấu hình `exp` |
| `LLMK_RAM` | 24 GiB | Ngân sách RAM (byte) cho các test model thật |

## Hiệu năng

Máy đo: i5-13400F, RAM 32 GB (31,8 GiB dùng được), RTX 4060 8 GB (PCIe Gen4 x8), Windows 11 Pro. Model `Qwen4-35B-A3B-Q4_K_M.gguf` nặng 36.078.191.840 byte (33,60 GiB), **lớn hơn RAM vật lý**. Lệnh `llmk`: `bench --ctx 4096 --max-new 256 --gpu`, prompt 399 token + sinh 256 token, xoá mọi biến `LLMK_*` rồi đặt `LLMK_PROFILE=1`. Prefill mặc định theo lô (`LLMK_PREFILL_BATCH=4096`): ở 24/20/16 GiB cả prompt đi một lô rồi làm nóng cache card (`LLMK_PREFILL_WARM`), ở 8 GiB vẫn một lô 271 token + 128 token đuôi (số đo bảng dưới là bản `6bf40dd`; bản Bước 1+2 xem commit kế). Mọi lần chạy `llmk` đều ra 656 token trùng từng byte (hash `BB-48-08-02-5A-F8`). Số đo bản `6bf40dd`, ngày 2026-12-12/13.

### `llmk` với ngân sách RAM nhỏ hơn model

| `--ram` | Chế độ planner (slot expert RAM) | Prefill tok/s | Decode tok/s | Đọc RAM khi decode (MiB/tok) | Standby List trước → sau (đỉnh), GiB |
| --- | --- | ---: | ---: | ---: | --- |
| 24 GiB | Preload, 10.240 expert = 19,45 GiB | **39,59** | **45,87** | 0 | 1,09 → 1,07 (10,93) |
| 20 GiB | LRU, 9.598 | 24,32 | **41,27** | 2,38 | 1,72 → 1,73 (3,20) |
| 20 GiB, `LLMK_DIRECT_IO=0` | LRU, 9.598 | 25,49 | 39,74 | 2,38 | 1,73 → **8,03** (11,19) |
| 16 GiB | LRU, 7.493 | **24,75** | **41,43** | 2,38 | 0,32 → 0,33 (1,80) |
| 8 GiB | LRU, 3.282 | 18,91 | **34,83** | 6,24 | 0,33 → 0,35 (1,83) |

Các dòng LRU dùng Direct I/O mặc định trừ dòng ghi rõ `LLMK_DIRECT_IO=0`. Standby List (page cache của Windows) lấy từ `Win32_PerfRawData_PerfOS_Memory`; "Đọc RAM khi decode" là `ram_read_mib` trung bình trên 256 token sinh.

- 20 GiB vẫn ở chế độ LRU (9.598/10.240 expert), nên gần như ngang 16 GiB: lô đầu 271 token trượt cả 5.834 expert vì cache lạnh. Ngưỡng planner chuyển sang Preload nằm giữa 20 và 24 GiB.
- Direct I/O giữ Standby List gần như không đổi ở LRU (20/16/8 GiB). Tắt Direct I/O ở 20 GiB giúp prefill nhích 24,32 → 25,49 tok/s nhờ page cache, nhưng Standby List tăng lên 8,03 GiB (đỉnh 11,19) và decode giảm 41,27 → 39,74 tok/s.
- VRAM cache expert là LRU (2.817 slot theo planner, thực tế 2.719), ghim 1,52 GiB; khoảng 20 expert miss VRAM mỗi token chạy trên CPU, `moe_wait` khoảng 5,9 ms.
- Các bước tối ưu prefill LRU (Direct I/O, cùng phiên đo): đọc song song + gộp expert liền nhau (`LLMK_PAR_READ`) đưa 16 GiB 18,23 → 22,41 tok/s, 8 GiB 15,87 → 17,50; chép lên card chồng với đọc SSD (`LLMK_PREFILL_STREAM`) đưa tiếp 16 GiB 21,43 → **24,75**, 8 GiB 17,47 → **18,91**. 24 GiB (Preload) gần như không đổi.

### So với llama.cpp

llama.cpp bản dựng sẵn **b13171** (commit `88405c1af`, CUDA 12.4) vì bản `d521ac5` có sẵn trên máy chỉ dựng cho CPU. Lệnh: `llama-bench -m <cùng file GGUF> -p 400 -n 256 -ngl 99`, chế độ nạp mặc định (mmap).

| Cấu hình | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| `-ot exps=CPU -t 6` | 146,00 | 26,86 |
| `-ncmoe 36 -t 6` | 248,77 | 29,82 |
| `-ncmoe 32 -t 6` | 303,19 | 33,41 |
| **`-ncmoe 28 -t 10`** | 106,32 | **35,91** |
| `-ncmoe 28 -t 10 -lm none` / `-lm dio` | 124,62 / 126,12 | 34,61 / 35,78 |
| **`-ncmoe 28 -t 10 -p 0 -n 256 -d 400`** (decode sau prompt 400 token, tương đương `llmk`) | — | **29,14** |
| `-ncmoe 27` / `26` / `25` / `22` / `20`, `-t 6` | 42–58 | 16,62 / 19,56 / 17,35 / 13,70 / 11,52 |

- Với `-ncmoe <= 27`, VRAM 8 GB tràn sang RAM hệ thống và tốc độ sụt mạnh. Ở `-ncmoe 28`, prefill dao động 106–305 tok/s vì nằm sát trần VRAM; decode ở 28–30 ổn định.
- So decode sau prompt: `llmk` 45,87 tok/s ở 24 GiB (**+57%**), 41,43 ở 16 GiB (**+42%**) và 34,83 ở 8 GiB (**+20%**), so với llama.cpp 29,14 tok/s. So với llama.cpp decode từ context rỗng (35,91 tok/s), `llmk` ở 24 GiB nhanh hơn khoảng 28%.
- **llama.cpp vẫn thắng rõ ở prefill** (106–305 tok/s theo batch, so với 18,9–39,6 tok/s của `llmk`). Prefill của `llmk` đã theo lô nhưng vẫn tính từng token bằng kernel GEMV (kernel nhiều vector `LLMK_PREFILL_GEMM` mặc định tắt), và ở LRU còn bị giới hạn bởi đọc SSD + chép expert lên card qua PCIe.
- Lưu ý khi so: `llama-bench` đặt context bằng độ dài bài test chứ không phải 4096; llama.cpp không có trần RAM, dùng mmap dựa vào page cache; định dạng lượng tử activation khác nhau.

### Giới hạn hiện tại của nhánh thiếu RAM

- **Prefill LRU vẫn chậm hơn Preload nhiều** (18,9–24,8 so với 39,6 tok/s): lô đầu phải đọc ~11,35 GB expert từ SSD (khoảng 7,1–7,5 s đọc ở 16/8 GiB), cộng phần chép lên card chưa chồng hết với đọc.
- **Decode LRU chậm hơn Preload**: 41,3–41,4 tok/s ở 16/20 GiB (1,22 expert trượt RAM/token) và 34,83 ở 8 GiB (3,21 expert/token), so với 45,87 ở Preload.
- Không có Direct I/O, page cache Windows làm RAM dùng thật lớn hơn `--ram` (xem dòng 20 GiB `LLMK_DIRECT_IO=0`); vì vậy Direct I/O mặc định bật ở chế độ LRU. Linux chưa hỗ trợ Direct I/O.


### Prefill dài (Bước 3A, attention có indexer)

Ngữ cảnh quá 2048 vị trí (`indexer.top_k`), lớp attention có nén chạy lõi CPU với indexer chọn khối. Khoá indexer của từng khối nén đã đủ (trung bình, RMS, RoPE) giờ được tính một lần và giữ trong `ExpState::idx_blk`, điểm các khối chấm song song trên pool; phép tính giữ nguyên nên token sinh ra trùng từng byte. Đo 24 GiB, `--ctx 4352 --max-new 16`, prompt lặp từ prompt 399 token: 4.000 token prefill 140,4 s → 99,8 s (`attn_ms` 69,2 s → 31,6 s), 2.000 và 400 token không đổi (≤ 2048 vị trí đi lõi card). `LLMK_PROFILE=1` in thêm `attn_idx_ms` / `attn_cpu_ms` trên dòng `prefill_batch`.

## Tài liệu

- Hiện hành: [`docs/CONG_THUC_TOKEN_GPU.md`](docs/CONG_THUC_TOKEN_GPU.md) (đường GPU, nhật ký tối ưu L1–L17), [`docs/KE_HOACH_KERNEL_RUST.md`](docs/KE_HOACH_KERNEL_RUST.md), [`docs/KE_HOACH_FORWARD.md`](docs/KE_HOACH_FORWARD.md), các định lý `docs/DINH_LY_*.md`.
- Lưu trữ (thiết kế ban đầu C17/Linux/Qwen3, không còn khớp mã): `docs/THIET_KE_KERNEL_LINUX.md`, `docs/KE_HOACH_KERNEL_MOE_80B.md`, `docs/llm_kernel_ides.md`.
- Fixture và baseline llama.cpp nằm trong `ref/`.

## Giấy phép

MIT, xem [`LICENSE`](LICENSE).
