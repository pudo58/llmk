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

Để so logits trên cùng lịch sử, thêm `--force-ids FILE` vào `run` hoặc `bench` và đặt `LLMK_LOGITS_DUMP` tới tệp mới. FILE chứa đúng `--max-new` ID thập phân cách nhau bằng khoảng trắng. Bước đầu nhận ID cuối prompt. Mỗi bước tính logits rồi nối ID ép vào kết quả và dùng nó cho bước kế. Vì vậy `token_ids` chứa prompt và chuỗi ép. Khi chấm top-1, lấy argmax từ từng hàng logits. Chế độ này tắt G4 và VERIFY.

Để chấm nhiều prompt trong một tiến trình, chạy `llmk bench --model MODEL --gate-list jobs.tsv --ctx 4352 --max-new 32 --ram 24GiB --gpu --json`. Mỗi dòng UTF-8 gồm ba đường dẫn cách nhau bằng tab theo thứ tự tệp ID prompt, tệp ID ép và tệp dump mới. Đường dẫn tương đối tính từ thư mục chạy lệnh. Bỏ dòng trắng. Không đặt `LLMK_LOGITS_DUMP` hoặc thêm `--ids-file`, `--force-ids`. Mỗi mục in một dòng JSON theo thứ tự danh sách và ghi logits f32 little-endian. Lệnh dừng khi gặp lỗi, kể cả khi tệp đích đã tồn tại. Bỏ kết quả dở dang nếu lệnh lỗi.

Giữa các mục, decoder đặt lại chuỗi và bỏ cache expert động trong VRAM và RAM. Trọng số đã preload vẫn ở nguyên trong RAM. Cờ thử nghiệm `--gate-warm` giữ cả cache expert động như `serve`, có thể đổi nơi tính expert và làm lệch logits.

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
| `LLMK_GPU_PLE_OVERLAP` | bật | Lô dài có lớp đầu không dùng PLE, đọc bảng PLE song song với lớp đầu. Không dùng trong verify. Đặt 0 để đọc trước như cũ. |
| `LLMK_GPU_VEC_ASYNC` | bật | Khi đang có vùng tạm prefill, xếp chép vector norm, conv và shared gate lên stream tính qua arena host. Không đợi từng vector. Đặt 0 để chép đồng bộ như cũ. |
| `LLMK_GPU_PLE_READ` | 48 | Số luồng tạm (2–64) khi gom từ 16.384 hàng thiếu, gồm PLE lô dài. 0 giữ nhóm LLMK_ROW_READ. |
| `LLMK_GPU_INDEX_POOL` | bật | Trong attention theo lô dài, chuẩn hoá từng hàng truy vấn indexer trên cùng luồng CPU tính điểm hàng đó. Đặt 0 để chuẩn hoá tuần tự như cũ. |
| `LLMK_GPU_ROPE_REUSE` | bật | Dùng chung bảng imRoPE giữa các lớp attention trong cùng lô, kiểm tra lại vị trí đầu mỗi lần. Đặt 0 để tính lại mỗi lớp. |
| `LLMK_GPU_KV_TAKE` | bật | Lô attention đầu từ 2.048 token dùng trực tiếp hai vector kết quả làm cache K và V trên CPU, chừa chỗ cho decode. Đặt 0 để chép như cũ. |
| `LLMK_GPU_SHARED_DMA` | bật | Lô từ 1.024 token có đủ vùng tạm HC và shared MMA đọc router trước shared. Ở dense stage 7, cho DMA expert đã chọn chạy song song với shared khi tính trượt trên card và tắt PREFILL_GEMM. Đặt 0 để đọc router sau shared như cũ. |
| `LLMK_GPU_STAGE_THREADS` | `4` | Số luồng riêng cho chép expert chưa ghim vào vòng 16 bộ đệm lúc prefill có mốc DMA cố định. Từ 2 đến 8; đặt 0 để dùng pool cũ. |
| `LLMK_GPU_KEEP_WARM` | bật | Giữ ứng viên warm trên card khi lô cuối chạy router theo lô, preload đủ RAM và tập warm đã phủ hết cache. Không dùng với đuôi từng token. Đặt 0 để giữ thứ tự LRU cũ trong lô. |
| `LLMK_GPU_BATCH_ASYNC` | bật | Giữ gbuf suốt lô, chép metadata attention trên stream tính và đọc beta sớm để CPU tính gate trong lúc GPU chiếu QKV. Đặt 0 để đồng bộ như cũ. |
| `LLMK_GPU_ROWS_TILE` | bật | Router và indexer prefill 2.048 cột tính 4 token × 4 hàng mỗi CTA. Giữ thứ tự FMA và cây cộng FP32. Đặt 0 để dùng gemv_rows. |
| `LLMK_GPU_ATTN_SPARSE` | bật | Bước 3B: attention có indexer (> 2.048 vị trí) trên card: q/khoá indexer chạy GEMV trên card, host chọn khối, kernel `attn_gather` gom K/V được chọn rồi chạy `attn_part`/`attn_merge`. `0`: về lõi CPU. 4.000 token, 24 GiB: `attn_ms` 30,7 s → 14,2 s, prefill 98,2 s → 82,7 s (token sinh ra giống hệt; logits lệch nhẹ so với lõi CPU, KL ≤ 4e-4) |
| `LLMK_GPU_DENSE_STAGE` | `7` | [Prefill GPU theo lô](docs/PREFILL_GPU.md). `0` dùng đường Step B, `1–4` DeltaNet, `5` thêm attention, `6` thêm shared expert MMA, `7` giảm sao chép activation MoE. |
| `LLMK_GPU_DENSE_WINDOW` | `512` | Số hàng activation DeltaNet mỗi cửa sổ, từ 64 đến 4096, làm tròn lên bội 64. |
| `LLMK_GPU_DENSE_TILE` | `32x32` | `16x64` thử warp tile rộng hơn cho GEMM projection. |
| `LLMK_GPU_PROJ_TILE` | bật | `0` quay về `mma_proj` cũ. Họ kernel MMA projection chia khối dùng shared memory, `cp.async` nhiều tầng và `ldmatrix` (trùng từng bit với `mma_proj`/`mma_proj_wide`/`mma_proj_acc`/`mma_proj_splitk`). |
| `LLMK_GPU_EXPERT_CAP` | tự động | Giới hạn trên số expert trong VRAM để so sánh khi dung lượng trống thay đổi. |
| `LLMK_GPU_EXPERT_ARENA` | bật | Cấp VRAM cho expert theo khối tới 32 expert. Khi số slot là giới hạn, expert vẫn được đẩy theo LRU như trước; khi thiếu VRAM thì trả cả khối. Đặt `0` để cấp riêng từng expert. |
| `LLMK_GPU_DENSE_GEMM` | bật | Bước 7: prefill theo lô tính key/value PLE (`ple_key`, `ple_value`) của cả lô bằng GEMM `q4gemm8` trên card, phần gate/norm từng token và conv nhân quả chạy song song trên pool (cùng phép tính). `0`: PLE từng token như trước. 24 GiB `dense_ms` 2,00/7,41/14,65 s → 1,51/5,16/9,74 s, prefill 400/2.000/4.000 token 10,30/38,91/80,26 s → 9,86/36,29/74,30 s; token sinh ra giống hệt |
| `LLMK_GPU_HC_BATCH` | bật | Bước 8: prefill theo lô chạy HC (trước attention/DeltaNet ở lượt 1 của DeltaNet, và trước FFN ở mọi lớp) cho cả lô trong vài launch: kernel `hcb_rms`/`hcb_ss`/`hcb_mix` + GEMM `q4gemm8`/`q6gemm8`, khối 256 token, residual từng token qua bảng con trỏ. `0`: HC từng token như trước. Token sinh ra giống hệt |
| `LLMK_GPU_HC_MMA` | `5` | Prefill theo lô (`hc_batch`), mặc định `5` từ 15/12/2026 (qua cổng KL v2, +6,2% prefill docs_4000 có ghim): `0` giữ `q4gemmr`/`q6gemm8` FP32; `1` chuyển HC up (`8192×256`) sang FP16 Tensor Core đơn tích lũy FP32; `2` chuyển cả HC up và `rank` hàng đầu của HC down (`256×8192`), giữ `hc` hàng `inject` ở FP32; `3` tách activation FP16 hi+lo cho up (2 MMA theo Ootomo & Yokota 2022 / Dekker-Ozaki, tỷ lệ phần thấp `2^11`), down giữ FP32; `4` như `3` cho cả up và down (down chia K 8 đoạn tất định, `inject` giữ FP32); `5` như `4` và tách cả trọng số `W = W_hi + 2^-11·W_lo` (3 MMA: `W_hi·x_hi + W_hi·x_lo + W_lo·x_hi`); `6` đối chứng FP32 thuần trên CUDA core chỉ đổi thứ tự cộng (`q4gemm_sk`/`q6gemm_sk`, chia K liền đoạn + đổi cây reduce) cho cả HC up và toàn bộ `260` hàng HC down (gồm cả `inject`); `7` như `6` nhưng chỉ HC up (down giữ `q4gemmr`/`q6gemm8`). Chế độ 8 như 6 với HC down chia 4 đoạn K thay vì 8. Rơi về FP32 mặc định khi thiếu VRAM hoặc hình dạng không hỗ trợ (`hc_mma_n`, `hc_mma_fallback_n` trong `LLMK_PROFILE`). |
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
| `LLMK_ROW_READ` | 16 | Số luồng (mỗi luồng một handle, giới hạn 1–64) đọc song song các hàng bảng gather còn thiếu trong row cache: bảng PLE n-gram 14 GB (16 hàng mỗi token) và embedding. Hàng PLE và embedding của cả lô prefill, lượt kiểm và lượt nạp lại D5 gom một lần, khử trùng, đọc theo offset tăng dần; decode gom 16 hàng PLE của token trong một lần. Luồng tạo một lần rồi dùng lại, luôn đọc qua page cache (kể cả khi cache expert LRU đọc không đệm). `1`: đọc tuần tự. Cùng byte. Xem `docs/PLE_GOM.md` |
| `LLMK_PREFILL_STREAM` | bật | Prefill theo lô: expert trượt RAM của một lớp đọc song song ở nền (theo thứ tự lớp, ID) trong lúc expert đã đọc xong được chép lên card ngay; cùng slot LRU, cùng byte, token sinh ra giống hệt. `0`: đọc xong cả lớp rồi mới chép |
| `LLMK_GPU_KERNEL_PROFILE` | tắt | `1`: đo thời gian GPU từng kernel bằng cặp cuEvent (thêm đồng bộ, không dùng khi đo tốc độ) |
| `LLMK_GPU_MEM` | tắt | `1`: in dòng `LLMK_GPU_MEM` ở mỗi mốc pha (mở model, cấp vùng prefill, đỉnh prefill, sau prefill, sau làm nóng, sau decode, reset) gồm VRAM trống, phần llmk đang giữ và đỉnh của pha, chia theo trọng số, expert, trạng thái chuỗi, scratch và vùng tạm, cùng số slot, số lần cấp phát, RSS và RAM trống. Xem [D3](docs/D3.md). Không dùng khi đo tốc độ |
| `LLMK_GPU_VRAM_LIMIT` | tắt | Hạn mức (MiB) cho tổng bộ nhớ device llmk được cấp, kể cả trọng số ghim. Vượt hạn mức thì lời cấp phát trả lỗi thiếu VRAM như driver. Dùng để thử đường thiếu VRAM và giữ cùng sức chứa khi A/B |
| `LLMK_GPU_PIN_RAM` | tắt | Số GiB RAM chứa expert được ghim (`cuMemHostRegister`) để card đọc thẳng khi prefill, không qua bước CPU chép sang vùng đệm. Chỉ có tác dụng khi expert được nạp hết vào RAM (preload); chế độ LRU bỏ qua. RAM đã ghim không bị Windows đẩy ra đĩa cho tới khi llmk thoát. Driver tự giới hạn tổng bộ nhớ ghim (khoảng 15 GiB trên máy 32 GB); phần vượt giới hạn chép như cũ. Logits không đổi. |
| `LLMK_PREFILL_ARENA` | bật | D3: residual và đầu ra MoE của lô prefill nằm trong một khối device thay vì một lần cấp phát mỗi token. `0`: cấp từng token như trước |
| `LLMK_GPU_MOE_ROUTE_BATCH` | bật | Bước A2: prefill theo lô chạy router và shared expert của cả lô trên card. `0`: router từng token |
| `LLMK_GPU_MOE_COMB_BATCH` | bật | Bước A: prefill theo lô combine MoE của cả lô trong một launch (`hcb_comb`). `0`: combine từng token |
| `LLMK_GPU_MOE_MMA` | bật | Bước B: expert trượt được nhiều token của lô dùng thì chạy GEMM FP16 Tensor Core trên card. `0`: về đường từng token của Bước A2 |
| `LLMK_GPU_MOE_MMA_MIN` | `16` | Số token tối thiểu của lô dùng chung một expert trượt để expert đó đi đường `LLMK_GPU_MOE_MMA` |
| `LLMK_GPU_EXPERT_LRU_INDEX` | `0` | Cache expert trên card: `1` chọn expert bị đẩy bằng chỉ mục các expert rảnh theo lần dùng gần nhất, thay cho quét cả cache mỗi lần trượt. Cùng nạn nhân với cách quét nên cùng byte. `2`: như `1`, và quét thêm để so mỗi lần (chỉ để kiểm). Xem `docs/PREFILL_1000.md` |
| `LLMK_GPU_MOE_GROUP` | `3` | Prefill theo lô, đường `LLMK_GPU_MOE_OVERLAP`: số expert nóng tối đa (2 hoặc 3) chạy chung một lần giải lượng tử, gom hàng và gate/up; down vẫn từng expert theo thứ tự cũ nên cùng byte. Dùng vùng tạm HC của lô, không cấp thêm VRAM. `0` hoặc `1`: từng expert như trước. Xem `docs/PREFILL_1000.md` |
| `LLMK_GPU_MOE_COLD` | bật | Prefill theo lô: expert trượt còn lại (dưới `LLMK_GPU_MOE_MMA_MIN` token) của mọi token trong lớp xếp chung vài lần launch, ghi thẳng vào đầu ra của từng token. Cùng kernel và thứ tự cộng với đường từng token nên cùng byte. `0`: mỗi token một lần xếp như trước. Xem `docs/PREFILL_1000.md` |
| `LLMK_GPU_MOE_OVERLAP` | bật | Prefill theo lô: chép expert trượt nguội của lớp trước, xếp chúng một lần, rồi chép expert nóng theo thứ tự và xếp GEMM của từng expert ngay khi nó lên card, để card tính trong lúc CPU chép expert kế. Cùng thứ tự cộng nên cùng byte. Cần `LLMK_GPU_MOE_COLD` và `LLMK_GPU_MOE_MMA`. `0`: chép hết rồi mới tính |
| `LLMK_GPU_GEMM_R` | bật | GEMM Q4_K nhiều vector của prefill theo lô (HC và các GEMM `q4gemm8` khác) chạy `q4gemmr`: mỗi warp 4 hàng × 8 vector, x nạp một lần cho 4 hàng. Cùng thứ tự cộng với `q4gemv2` nên cùng byte. `0`: về `q4gemm8` |
| `LLMK_GPU_ATTN_GROUP` | bật | Attention prefill theo lô chạy `part_rows8`: một block cho cả 8 head dùng chung một head KV, mỗi hàng K/V nạp một lần. Cùng thứ tự cộng với `part_rows` nên cùng byte. Chỉ dùng khi mọi đoạn split-K có tối đa 1.024 vị trí. `0`: về `part_rows` |
| `LLMK_GPU_ATTN_FAST` | bật | `0` quay về `part_rows8`. Kernel attention prefill nhanh `part_rows8_fast` (trùng từng bit với `part_rows`/`part_rows8`) khi đoạn tối đa 320 vị trí: nạp `Q` và bảng chỉ số vào shared memory, tăng occupancy và pipeline đọc `K`/`V`. |
| `LLMK_GPU_RECUR_FAST` | bật | `0` quay về `recur_rows`. Kernel hồi quy DeltaNet prefill nhanh `recur_rows_fast` (trùng từng bit với `recur_rows`): sub-warp 4 luồng × 2 kênh giữ `K` trong thanh ghi (giữ nguyên cây cộng butterfly 16→8→4→2→1), 32 kênh/CTA và nạp hợp tác `Q`/`K`/`V`/`g`/`beta` 3 tầng × 4 token bằng `cp.async`. |
| `LLMK_GPU_MOE_FAST` | bật | `0` quay về `dequant`, `mma_deq_grp`, `mma_gu`, `mma_gu_grp`, `mma_dn`. Họ kernel MoE prefill nhanh `moe_fast.ptx`, trùng từng bit với các kernel cũ: giải lượng tử Q4_K/Q6_K 1 warp mỗi khối, ghi `v4.u32`; MMA chia khối dùng `cp.async` 3 tầng, swizzle XOR và `ldmatrix.x4`, giữ đúng thứ tự K |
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
