<div align="center">

# LLM Kernel

**Chạy model MoE 35B lớn hơn cả RAM của máy, trên một card đồ hoạ phổ thông 8 GB.**

Runtime suy luận lai CPU + CUDA cho Qwen4 MoE và Qwen3.5/3.6 MoE, viết bằng Rust, không dùng crate ngoài nào.

[![CI](https://github.com/pudo58/llmk/actions/workflows/ci.yml/badge.svg)](https://github.com/pudo58/llmk/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.98.1](https://img.shields.io/badge/rust-1.98.1-orange.svg?logo=rust)](rust-toolchain.toml)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.lock)
[![CUDA sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76B900.svg?logo=nvidia)](#nền-tảng)

[English](README.md) · **Tiếng Việt** · [简体中文](README.zh-CN.md)

</div>

---

## Điểm chính

- **Lập kế hoạch trước khi chạy.** Trước khi chạy đồ thị decode, planner dựa trên kích thước tensor, ngân sách RAM và VRAM trống để quyết định trọng số nào nằm trên VRAM, nằm trong RAM hay đọc từ SSD. `llmk plan` còn ước lượng tốc độ từ băng thông RAM và SSD đo được. Model 33,6 GiB chạy được trên máy 32 GB.
- **Không cần CUDA toolkit.** Backend GPU nạp CUDA Driver API lúc chạy, từ `nvcuda.dll` trên Windows và `libcuda.so.1` trên Linux. Mọi kernel là PTX viết tay, nhúng trong binary.
- **So với bản trước.** Trên Qwen4, mỗi bước tối ưu chỉ được nhận khi dump logits trùng từng byte với bản trước. Số ít bước cố ý đổi cách làm tròn (HC bằng FP16 Tensor Core khi prefill, `LLMK_GPU_HC_MMA`) phải qua cổng KL trước.
- **Không phụ thuộc ngoài.** Workspace gồm bảy crate, không lấy gì từ crates.io. Đọc GGUF, GEMV lượng tử, pool luồng và lớp gọi CUDA đều nằm trong repo.
- **Chạy được khi thiếu RAM.** Khi ngân sách RAM nhỏ hơn model, expert đi qua cache LRU, đọc SSD song song bằng Direct I/O. Với ngân sách 8 GiB, decode sau prompt 399 token vẫn đạt 34,8 tok/s.

## Model hỗ trợ

Model chọn theo `general.architecture` trong tệp GGUF; architecture khác bị từ chối khi mở model.

| Architecture | Model | Trạng thái |
| --- | --- | --- |
| `qwen4exp` | Qwen4-35B-A3B (HC, PLE, indexer attention thưa) | Mục tiêu chính: đường CPU và toàn bộ đường GPU, mọi số đo bên dưới |
| `qwen35moe` | Qwen3.5/3.6-35B-A3B (một luồng residual, trọng số dense Q8_0) | Đường CPU, prefill theo lô và decode trên GPU ([`docs/QWEN35_PREFILL.md`](docs/QWEN35_PREFILL.md)) |

`qwen35moe` chạy chung code với Qwen4: một luồng residual được coi là HC một luồng, không trộn. Trên GPU, trọng số dense Q8_0 giữ nguyên dạng Q8_0. Logits đường GPU không trùng bit với đường CPU của nó. Lúc thêm đường GPU, top-1 cưỡng bức so với llama.cpp b13171 là 93/96 trên ba prompt dài (đường CPU 92/96) và 95/96 trên ba prompt ngắn (đường CPU 96/96, bước lệch là một ca gần hoà). Attention đầy đủ của nó chỉ chạy trên GPU trong 16.384 vị trí đầu. Quá mốc đó attention về CPU, prefill và decode chậm đi vài lần. Qwen4 không có giới hạn này.

## Hiệu năng

Máy đo: i5-13400F, RAM DDR4 32 GB, RTX 4060 8 GB (PCIe Gen4 x8), Windows 11 Pro. Model `Qwen4-35B-A3B-Q4_K_M.gguf` nặng 33,60 GiB, lớn hơn RAM vật lý.

| Tác vụ | LLM Kernel | llama.cpp b13171 |
| --- | ---: | ---: |
| Decode sau prompt 400 token, ngân sách 24 GiB | **45,87 tok/s** | 29,14 tok/s |
| Decode, ngân sách RAM 8 GiB | **34,83 tok/s** | — |
| Prefill, prompt 3.999 token | **1.074 tok/s** | chưa đo ở độ dài này |

- **Decode:** đo ở commit `6bf40dd` (12/12/2026). llama.cpp chạy `llama-bench -p 0 -n 256 -d 400 -ncmoe 28 -t 10`, cấu hình nhanh nhất của nó trên card này.
- **Prefill:** trung vị 3 cặp chạy xen kẽ ở commit `155baa6` (`prompts/docs_4000.txt`, `--ctx 4352`, cấu hình mặc định, ghim 16 GiB RAM expert như `LLMK_GPU_PIN_RAM=auto` làm khi còn ít nhất 2 GiB RAM trống; không ghim thì chậm hơn khoảng 5–8%). Các commit tách code sau đó lệch không quá khoảng 1% khi đo theo cặp. Nhật ký tối ưu ở [`docs/PREFILL_1200.md`](docs/PREFILL_1200.md).
- **Qwen3.6-35B-A3B** (`Qwen3.6-35B-A3B-Q4_K_M.gguf`, cùng máy và prompt, chạy xen kẽ theo cặp): prefill **1.317 tok/s** (`155baa6`), decode 27,8 tok/s (`7032a81`, 5 cặp), so với 14,4 và 11,6 tok/s khi chỉ chạy CPU. Xem [`docs/QWEN35_PREFILL.md`](docs/QWEN35_PREFILL.md).
- Bảng đầy đủ: [Benchmark chi tiết](README.md#detailed-benchmarks) (tiếng Anh).

## Bắt đầu nhanh

**Cần:** Rust 1.98.1 (ghim trong `rust-toolchain.toml`). Muốn dùng `--gpu` thì cần Windows hoặc Linux x86-64, driver NVIDIA và card kiến trúc Ampere trở lên (RTX 30xx/40xx).

```bash
git clone https://github.com/pudo58/llmk
cd llmk
cargo build --release

# Đo băng thông RAM và SSD mà planner dùng
target/release/llmk probe

# Xem từng tensor sẽ nằm ở đâu với ngân sách RAM 24 GiB
target/release/llmk plan --model Qwen4-35B-A3B-Q4_K_M.gguf --ram 24GiB --gpu

# Sinh 128 token từ prompt dạng token id
target/release/llmk run --model Qwen4-35B-A3B-Q4_K_M.gguf --ids-file prompt.ids \
    --ctx 4096 --max-new 128 --ram 24GiB --gpu

# Dùng prompt UTF-8 hoặc lưu ID để dùng lại
model=Qwen4-35B-A3B-Q4_K_M.gguf
target/release/llmk tokenize --model "$model" --prompt "Xin chào" > greeting.ids
target/release/llmk detokenize --model "$model" --ids-file greeting.ids > greeting.txt
target/release/llmk run --model "$model" --prompt "Xin chào" --ctx 4096 --max-new 32 --ram 24GiB
target/release/llmk run --chat --model "$model" --prompt "Xin chào" --thinking off --ctx 4096 --max-new 128 --ram 24GiB
target/release/llmk bench --model "$model" --prompt-file greeting.txt --ctx 4096 --max-new 32 --ram 24GiB
```

> [!NOTE]
> `run`, `bench` và `tune` nhận văn bản qua `--prompt` hoặc `--prompt-file`, hoặc nhận ID thập phân cách nhau bằng khoảng trắng qua `--ids-file`. Tokenizer hỗ trợ GGUF `gpt2` với `pre=qwen4` hoặc `pre=qwen35`. `tune` mã hoá văn bản một lần rồi dùng lại ID cho mọi lượt đo. `serve` nhận văn bản và ID qua stdin. `--gate-list` vẫn chỉ nhận ID. File ID có thể là UTF-8 hoặc UTF-16 có BOM, như PowerShell 5.1 ghi ra.
>
> Văn bản raw mặc định là literal: `<|im_start|>` được mã hoá như chữ thường. Tự viết ChatML thì thêm `--special all`. Văn bản không được chuẩn hoá NFC, nên dấu tiếng Việt dạng tổ hợp (ví dụ chép từ macOS) tốn nhiều token hơn.

`run`, `bench`, `tune` và `tokenize` nhận `--chat` với prompt văn bản cho một lượt Qwen4 hoặc Qwen3.6. `--system TEXT` thêm một lượt system riêng. Chat luôn mã hoá cả hai nội dung theo literal và từ chối `--special`. Thinking mặc định bật. Chỉ Qwen4 cho đổi `--effort high` sang `low` hoặc `xhigh` khi bật thinking.

`run --chat` ẩn đến hết thẻ `</think>` đầu tiên trong phần mới sinh. Dùng `--show-thinking` để xem phần suy luận hoặc `--thinking off` để tắt. `--json` giữ toàn bộ `token_ids` và tách `thinking` khỏi `text`.

## Lệnh

```text
PROMPT = (--ids-file IDS | --prompt TEXT | --prompt-file FILE)

llmk probe  [--ssd-file-mib 1024]
llmk tensors --model MODEL
llmk plan   --model MODEL --ram 24GiB [--ctx 4096] [--state 256MiB] [--ssd-file-mib 1024] [--gpu]
llmk tokenize --model MODEL (--prompt TEXT | --prompt-file FILE) [--special literal|user|all | --chat] [--json]
llmk detokenize --model MODEL --ids-file IDS [--show-special] [--strict]
llmk run    --model MODEL PROMPT --ctx 4096 --max-new 128 --ram 24GiB [--state 256MiB] [--gpu]
llmk bench  --model MODEL PROMPT --ctx 4096 --max-new 128 --ram 24GiB [--state 256MiB] [--json] [--gpu]
llmk bench  --model MODEL --gate-list FILE --ctx 4352 --max-new 32 --ram 24GiB [--gpu] [--gate-warm]
llmk tune   --model MODEL PROMPT --ctx 4096 --max-new 128 --ram 24GiB [--gpu] [--repeats 3] [--min-gain 3] [--try TÊN=GIÁ_TRỊ] [--tune-file FILE]
llmk serve  --model MODEL --ctx 4096 --ram 24GiB [--state 256MiB] [--gpu]
```

| Lệnh | Việc làm |
| --- | --- |
| `probe` | Đo băng thông RAM một luồng và nhiều luồng, cùng tốc độ đọc đĩa tuần tự và ngẫu nhiên. Phép đo SSD ghi một tệp tạm, mặc định 1 GiB. |
| `plan` | In kế hoạch đặt tensor cho `--ctx` (mặc định 4096), không chạy model. Ước lượng tốc độ dùng băng thông RAM nhiều luồng và tốc độ đọc ngẫu nhiên trên chính tệp model. Phần VRAM chưa gồm KV trên card. |
| `tokenize` / `detokenize` | Chuyển văn bản thành một dòng ID, hoặc giải tệp ID ngược ra văn bản UTF-8. |
| `run` / `bench` | Sinh greedy. Với đầu vào văn bản, `run` in dần phần mới sinh và dừng ở EOS đầu tiên; với `--ids-file` thì in mọi ID, mỗi dòng một ID. Dùng `--output ids` để xem toàn dãy ID hoặc `--json` để xem cả hai. `bench` luôn sinh đủ `--max-new`, in JSON toàn dãy trên stdout và thời gian trên stderr. Thêm `--tuned` để dùng cấu hình đã lưu. |
| `tune` | Đo vài tuỳ chọn `LLMK_*` đang tắt mặc định ([D6](docs/D6.md)). Chỉ giữ tuỳ chọn sinh đúng ID trong một lượt kiểm ngắn, decode nhanh hơn mặc định ở mọi lượt và không làm prefill chậm quá 10%, rồi lưu vào `MODEL.llmk-tune` theo card, driver, model và ngân sách RAM. Biến bạn tự đặt luôn thắng. |
| `serve` | Mở model một lần và in `ready`. Gửi từng dòng qua stdin. Mỗi yêu cầu bắt đầu từ chuỗi rỗng và nhận một dòng stdout theo thứ tự gửi ([D7](docs/D7.md)). |

```text
gen MAX_NEW ID ID ...        -> ok ID ... | full ID ... | stopped ID ... | err LÝ DO
text MAX_NEW PAYLOAD         -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err LÝ DO
chat MAX_NEW on|off PAYLOAD  -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err LÝ DO
```

`full` nghĩa là hết ctx trước khi đủ `MAX_NEW`. `text` và `chat` dừng ở EOS, `gen` luôn chạy đủ `MAX_NEW`. Thời gian in ra stderr: hãy đọc hoặc chuyển hướng nó.

Với `text` và `chat`, dùng một dấu cách ASCII giữa các trường. Mọi khoảng trắng còn lại thuộc payload. Hai chiều dùng `\n`, `\r`, `\t` và `\\`. `text` mã hoá literal. `chat` nhận một lượt user với thinking bật (`on`, mức high) hoặc tắt (`off`). Cả hai hiển thị như `run` mặc định. `stop` dừng các yêu cầu đã gửi đang chạy hoặc xếp hàng. `quit` thoát.

Cách so logits (`--force-ids`, `--gate-list`) xem [README tiếng Anh](README.md#commands).

## Nền tảng

| Nền tảng | CPU | GPU (`--gpu`) |
| --- | --- | --- |
| Windows x86-64 | ✅ AVX2/FMA, có đường scalar dự phòng | ✅ CUDA Driver API nạp từ `nvcuda.dll`, không cần toolkit |
| Linux x86-64 | ✅ | ✅ CUDA Driver API nạp từ `libcuda.so.1`; đã chạy trên RTX 4090 và L40 ([`docs/DECODE_FLOW.md`](docs/DECODE_FLOW.md)) |
| Linux aarch64 | ✅ Biên dịch được (CI chạy `cargo check`), đường scalar | ⚠️ Biên dịch được, chưa chạy |

PTX khai báo `.target sm_80`, nên `--gpu` cần GPU NVIDIA từ Ampere trở lên. Card cũ hơn (RTX 20xx, GTX 16xx) sẽ lỗi khi nạp module.

## Kiến trúc

| Crate | Vai trò |
| --- | --- |
| `llmk-env` | Registry biến `LLMK_*`, nơi duy nhất đọc môi trường |
| `llmk-consts` | Mọi hằng số cấp module, gồm chỉ số kernel GPU |
| `llmk-core` | GGUF, planner, cache expert, đo băng thông |
| `llmk-cpu` | GEMV CPU, tích vô hướng kiểu llama.cpp, pool luồng |
| `llmk-decoder` | Đồ thị Qwen4 và Qwen3.5/3.6 MoE, greedy và backend GPU (`src/gpu/`: `drv/` driver CUDA, `rt.rs` runtime, kernel PTX) |
| `llmk-tok` | Tokenizer GGUF trên CPU, mã hoá và giải mã UTF-8 |
| `llmk-cli` | Lệnh `llmk` |

Forward thật nằm ở `llmk-decoder`: `exp/` là đường Qwen4-35B-A3B, dùng chung cho `qwen35moe`, `block_group` là cấu hình thu nhỏ của mốc 6. `Session::step_token` trong `llmk-core` cố ý trả `ForwardPending`.

## Build và test

```bash
cargo build --release
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo check --workspace --target aarch64-unknown-linux-gnu
python -X utf8 ref/limits.py   # giới hạn code, CI kiểm
```

Test cần model thật đều `#[ignore]`; CI chỉ chạy cấu hình thu nhỏ. Test kernel GPU chạy cùng bộ test thường và tự bỏ qua khi máy không có CUDA; đặt `LLMK_TEST_GPU=1` để việc bỏ qua thành lỗi. Lệnh chạy chúng xem [README tiếng Anh](README.md#build-and-test).

PTX do các script Python cạnh nó trong `crates/llmk-decoder/src/gpu/` sinh ra (ví dụ một phần `gemv.ptx` từ `gen_gemv2.py`, `plain.ptx` từ `gen_plain.py`). Sửa kernel thì sửa script rồi chạy lại. CI sinh lại `gemv.ptx`, `hc_split.ptx`, `hc_reord.ptx` và báo lỗi nếu khác. Kernel mới lấy chỉ số kế tiếp trong `llmk_consts::decoder::gpu::kernel` và thêm tên vào `KERNEL_NAMES`.

## Cấu hình

Mặc định là cấu hình nhanh nhất đã đo. Các biến `LLMK_*` dùng để A/B, gỡ lỗi và chạy test; bảng đầy đủ nằm trong [README.md](README.md#configuration). Mọi biến khai báo một lần trong `crates/llmk-env`.

## Tài liệu

Phần lớn tài liệu thiết kế viết bằng tiếng Việt:

- **Hiện hành:**
  - [`docs/CONG_THUC_TOKEN_GPU.md`](docs/CONG_THUC_TOKEN_GPU.md): đường GPU, nhật ký tối ưu L1–L17
  - [`docs/PREFILL_1200.md`](docs/PREFILL_1200.md): nhật ký tối ưu prefill
  - [`docs/QWEN35_PREFILL.md`](docs/QWEN35_PREFILL.md): Qwen3.5/3.6 MoE trên đường GPU
  - [`docs/REFACTOR_V3.md`](docs/REFACTOR_V3.md): cấu trúc code
  - [`docs/KE_HOACH_KERNEL_RUST.md`](docs/KE_HOACH_KERNEL_RUST.md) và [`docs/KE_HOACH_FORWARD.md`](docs/KE_HOACH_FORWARD.md)
  - các định lý `docs/DINH_LY_*.md`
- **Lưu trữ** (thiết kế C17/Linux/Qwen3 ban đầu, không còn khớp code): `docs/THIET_KE_KERNEL_LINUX.md`, `docs/KE_HOACH_KERNEL_MOE_80B.md`, `docs/llm_kernel_ides.md`.

## Đóng góp

CI kiểm các quy tắc trong [`docs/QUY_TAC_CODE.md`](docs/QUY_TAC_CODE.md):

- **Giới hạn cỡ:** mỗi file `.rs`/`.py` tối đa 650 dòng, mỗi kiểu tối đa 25 method.
- **Hằng số:** hằng số cấp module chỉ nằm trong `llmk-consts`.
- **Biến môi trường:** biến `LLMK_*` chỉ đọc qua `llmk-env`. Biến mới thì thêm một dòng vào bảng trong `README.md`.

Chạy `python -X utf8 ref/limits.py` trước khi gửi thay đổi; lệnh phải báo 0 vi phạm. Thay đổi về hiệu năng phải giữ logits trùng từng byte và kèm A/B theo cặp (trung vị và khoảng, không lấy lượt nhanh nhất).

LLM Kernel là bản hiện thực độc lập. llama.cpp chỉ là mốc tham chiếu bên ngoài về độ đúng và tốc độ.

## Giấy phép

[MIT](LICENSE) © 2026 Thọ Lã Văn (pudo58)
