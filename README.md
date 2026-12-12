# llmk

Hybrid CPU + GPU (CUDA) inference runtime for Qwen4 MoE, written in Rust with no external crates. The planner decides what stays in RAM/VRAM before the decode graph runs. Current target: **Qwen4-35B-A3B Q4_K_M**, about **46.3 tok/s** greedy decode on an RTX 4060 8 GB + i5-13400F + 32 GB DDR4 (`--gpu`, 656 tokens bit-identical to the CPU path). This is not a llama.cpp clone; llama.cpp is only the external reference.

Runtime suy luận lai CPU + GPU (CUDA) cho Qwen4 MoE, viết bằng Rust, không dùng crate ngoài. Planner quyết định phần nào nằm trên RAM/VRAM trước khi chạy đồ thị decode. Forward thật nằm ở `llmk-qwen4` (`exp/` là đường Qwen4-35B-A3B thật, `block_group` là đường cấu hình thu nhỏ của mốc 6). `Session::step_token` trong `llmk-core` cố ý trả `ForwardPending`.

## Nền tảng

| Nền tảng | CPU | GPU (`--gpu`) |
| --- | --- | --- |
| Windows x86-64 | Có (AVX2/FMA, fallback scalar) | Có: CUDA Driver API nạp động từ `nvcuda.dll`, không cần CUDA toolkit; kernel là PTX viết tay nhúng trong binary |
| Linux x86-64 | Có | Chưa: backend GPU đang `#[cfg(windows)]`, `--gpu` trả lỗi |
| Linux aarch64 | Biên dịch được (CI `cargo check`), đường scalar | Chưa |

## Crate

| Crate | Vai trò |
| --- | --- |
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
```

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

Mặc định là cấu hình nhanh nhất đã đo; các biến dưới đây dùng để A/B, gỡ lỗi hoặc chạy test.

| Biến | Mặc định | Tác dụng |
| --- | --- | --- |
| `LLMK_THREADS` | 3/4 số luồng logic | Số luồng decode CPU (cũng dùng cho `examples/gemv_bench`) |
| `LLMK_PROFILE` | tắt | Đặt (giá trị bất kỳ) để in thời gian từng phần mỗi token |
| `LLMK_ACT_F32` | tắt | `1`: bỏ lượng tử hoá activation Q8_K, dùng f32 (chậm hơn; dùng để so hai bản build, bắt buộc cho `gpu_matches_cpu`) |
| `LLMK_FORCE_SCALAR` | tắt | `1`: tắt AVX2/FMA trên x86-64, chạy đường scalar |
| `LLMK_GPU_ROUTE` | bật | `0`: tắt route MoE trên card (L16), quay về chọn expert trên host |
| `LLMK_GPU_ATTN` | bật | `0`: tắt attention decode trên card (L11), quay về lõi CPU trùng bit |
| `LLMK_GPU_INSERT` | `2` | Số expert miss mỗi lớp được chép lên VRAM mỗi token |
| `LLMK_GPU_ADMIT` | `16` | Cửa sổ (token) của bộ lọc nhận expert: expert miss chỉ được chép lên card nếu đã miss trong N token gần nhất; `0` nhận mọi expert miss |
| `LLMK_GPU_KERNEL_PROFILE` | tắt | `1`: đo thời gian GPU từng kernel bằng cặp cuEvent (thêm đồng bộ, không dùng khi đo tốc độ) |
| `LLMK_GGUF` | — | Đường dẫn GGUF cho các test `#[ignore]` (`gpu_matches_cpu`, `llamacpp_greedy_128`) |
| `LLMK_QWEN4_GGUF` | — | Như `LLMK_GGUF`, được ưu tiên trong `llamacpp_greedy_128` và test cấu hình `exp` |
| `LLMK_RAM` | 24 GiB | Ngân sách RAM (byte) cho các test model thật |

## Tài liệu

- Hiện hành: [`docs/CONG_THUC_TOKEN_GPU.md`](docs/CONG_THUC_TOKEN_GPU.md) (đường GPU, nhật ký tối ưu L1–L17), [`docs/KE_HOACH_KERNEL_RUST.md`](docs/KE_HOACH_KERNEL_RUST.md), [`docs/KE_HOACH_FORWARD.md`](docs/KE_HOACH_FORWARD.md), các định lý `docs/DINH_LY_*.md`.
- Lưu trữ (thiết kế ban đầu C17/Linux/Qwen3, không còn khớp mã): `docs/THIET_KE_KERNEL_LINUX.md`, `docs/KE_HOACH_KERNEL_MOE_80B.md`, `docs/llm_kernel_ides.md`.
- Fixture và baseline llama.cpp nằm trong `ref/`.

## Giấy phép

MIT, xem [`LICENSE`](LICENSE).
