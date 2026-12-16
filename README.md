<div align="center">

# LLM Kernel

**Run a 35B-parameter MoE model larger than your RAM on a single 8 GB consumer GPU.**

A hybrid CPU + CUDA inference runtime for Qwen4 MoE, written in Rust with zero external crates.

[![CI](https://github.com/pudo58/llmk/actions/workflows/ci.yml/badge.svg)](https://github.com/pudo58/llmk/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.98.1](https://img.shields.io/badge/rust-1.98.1-orange.svg?logo=rust)](rust-toolchain.toml)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.lock)
[![CUDA sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76B900.svg?logo=nvidia)](#platform-support)

**English** · [Tiếng Việt](README.vi.md) · [简体中文](README.zh-CN.md)

</div>

---

## Why LLM Kernel

- **Planner first.** Before the decode graph runs, a planner uses measured RAM and SSD bandwidth to decide which weights live in VRAM, which stay in RAM and which are streamed from SSD. The 33.6 GiB model runs on a 32 GB machine.
- **No CUDA toolkit.** The GPU backend loads the CUDA Driver API from `nvcuda.dll` at runtime. All kernels are hand-written PTX embedded in the binary.
- **Bit-exact by design.** The GPU path reproduces the CPU path token for token. Every optimization is accepted only when the logits dumps stay byte-identical.
- **Zero dependencies.** The workspace has six crates and nothing from crates.io: GGUF parsing, quantized GEMV, thread pool and CUDA bindings are all in-tree.
- **Low-RAM mode.** With a RAM budget below the model size, experts go through an LRU cache with Direct I/O and parallel SSD reads. It still decodes at 34.8 tok/s with an 8 GiB budget.

## Performance

Measured on an i5-13400F, 32 GB DDR4, RTX 4060 8 GB (PCIe Gen4 x8) and Windows 11 Pro, using `Qwen4-35B-A3B-Q4_K_M.gguf` (33.60 GiB). This file is larger than physical RAM.

| Workload | LLM Kernel | llama.cpp b13171 |
| --- | ---: | ---: |
| Decode after a 400-token prompt, 24 GiB budget | **45.87 tok/s** | 29.14 tok/s |
| Decode, 8 GiB RAM budget | **34.83 tok/s** | — |
| Prefill, 3,999-token prompt | **976.8 tok/s** | not measured at this length |

- **Decode:** measured at commit `6bf40dd` (2026-12-12). llama.cpp ran `llama-bench -p 0 -n 256 -d 400 -ncmoe 28 -t 10`, its best setting on this card.
- **Prefill:** median of 5 interleaved runs on 2026-12-16 (`prompts/docs_4000.txt`, `--ctx 4352`, default settings, with 16 GiB of expert RAM pinned as `LLMK_GPU_PIN_RAM=auto` does when at least 2 GiB of RAM is free; without pinning it is about 5–8% slower). The optimization log is in [`docs/PREFILL_1200.md`](docs/PREFILL_1200.md).
- Full tables are in [Detailed benchmarks](#detailed-benchmarks).

## Quick start

**Requirements:** Rust 1.98.1 (pinned in `rust-toolchain.toml`). For `--gpu`: Windows x86-64, an NVIDIA driver and an Ampere or newer GPU (RTX 30xx/40xx).

```bash
git clone https://github.com/pudo58/llmk
cd llmk
cargo build --release

# Measure RAM and SSD bandwidth used by the planner
target/release/llmk probe

# Show where every tensor will live for a 24 GiB RAM budget
target/release/llmk plan --model Qwen4-35B-A3B-Q4_K_M.gguf --ram 24GiB --gpu

# Generate 128 tokens from a prompt given as token ids
target/release/llmk run --model Qwen4-35B-A3B-Q4_K_M.gguf --ids-file prompt.ids \
    --ctx 4096 --max-new 128 --ram 24GiB --gpu
```

> [!NOTE]
> There is no tokenizer yet. `run`, `bench` and `serve` take token ids: a text file of whitespace-separated decimal ids.

## Commands

```text
llmk probe  [--ssd-file-mib 1024]
llmk tensors --model MODEL
llmk plan   --model MODEL --ram 24GiB [--state 256MiB] [--ssd-file-mib 1024] [--gpu]
llmk run    --model MODEL --ids-file IDS --ctx 4096 --max-new 128 --ram 24GiB [--state 256MiB] [--gpu]
llmk bench  --model MODEL --ids-file IDS --ctx 4096 --max-new 128 --ram 24GiB [--state 256MiB] [--json] [--gpu]
llmk tune   --model MODEL --ids-file IDS --ctx 4096 --max-new 128 --ram 24GiB [--gpu] [--repeats 3] [--min-gain 3] [--try NAME=VALUE] [--tune-file FILE]
llmk serve  --model MODEL --ctx 4096 --ram 24GiB [--state 256MiB] [--gpu]
```

| Command | What it does |
| --- | --- |
| `probe` | Measures single- and multi-thread RAM bandwidth plus sequential and random disk reads. The planner uses multi-thread RAM bandwidth and random-read speed. The SSD test file is 1 GiB by default. |
| `plan` | Prints the placement plan without running the model. |
| `run` / `bench` | Generate greedily from a token-id file. `bench --json` prints one JSON line with timings. Add `--tuned` to use the settings saved by `tune`. |
| `tune` | Benchmarks some `LLMK_*` options that are off by default ([D6](docs/D6.md)). It keeps a setting only if it produces the same ids and beats the default in every run, then saves it to `MODEL.llmk-tune` keyed by GPU, driver, model and RAM budget. Variables you set yourself always win. |
| `serve` | Loads the model once, reads `gen MAX_NEW ID ID ...` lines on stdin and answers `ok ID ...` on stdout ([D7](docs/D7.md)). Each request starts from an empty sequence; `stop` cancels the running request and `quit` exits. One sequence runs at a time. |

<details>
<summary><b>Comparing logits</b></summary>

- **One history:** to compare logits on a fixed history, add `--force-ids FILE` to `run` or `bench` and set `LLMK_LOGITS_DUMP` to a new file. FILE holds exactly `--max-new` decimal ids. The first step takes the last prompt id. Each step computes logits, then appends the forced id and feeds it to the next step, so `token_ids` contains the prompt plus the forced ids. For top-1 scoring, take the argmax of each logits row. This mode disables G4 and VERIFY.
- **Many prompts in one process:** run `llmk bench --model MODEL --gate-list jobs.tsv --ctx 4352 --max-new 32 --ram 24GiB --gpu --json`.
  - Each UTF-8 line of `jobs.tsv` has three tab-separated paths: prompt ids, forced ids and a new dump file. Relative paths are resolved from the working directory, and blank lines are skipped.
  - Do not set `LLMK_LOGITS_DUMP`, `--ids-file` or `--force-ids` in this mode.
  - Each job prints one JSON line in list order and writes little-endian f32 logits. The command stops on the first error, including an existing target file; discard partial output in that case.
  - Between jobs the decoder resets the sequence and drops the dynamic expert caches in VRAM and RAM. Preloaded weights stay in RAM. The experimental `--gate-warm` flag keeps the dynamic caches like `serve` does; this can move experts between devices and change the logits.

</details>

## Platform support

| Platform | CPU | GPU (`--gpu`) |
| --- | --- | --- |
| Windows x86-64 | ✅ AVX2/FMA with scalar fallback | ✅ CUDA Driver API loaded from `nvcuda.dll`, no toolkit needed |
| Linux x86-64 | ✅ | ❌ The GPU backend is `#[cfg(windows)]`; `--gpu` returns an error |
| Linux aarch64 | ✅ Builds (CI runs `cargo check`), scalar path | ❌ |

The PTX targets `sm_80`, so `--gpu` needs an Ampere or newer NVIDIA GPU. Older cards (RTX 20xx, GTX 16xx) fail when the module is loaded.

## Architecture

```text
                 ┌────────────┐
  GGUF file ───► │ llmk-core  │  GGUF reader, planner, expert cache, bandwidth probe
                 └─────┬──────┘
                       │ placement plan (VRAM / RAM / SSD)
                 ┌─────▼──────┐     ┌────────────┐
                 │ llmk-qwen4 │ ──► │ CUDA (PTX) │  Qwen4 forward, prefill and decode
                 └─────┬──────┘     └────────────┘
                       │ CPU path
                 ┌─────▼──────┐
                 │  llmk-cpu  │  quantized GEMV, thread pool
                 └────────────┘
```

| Crate | Role |
| --- | --- |
| `llmk-env` | Registry of the `LLMK_*` environment variables; the only place that reads the environment |
| `llmk-consts` | All module-level constants, including GPU kernel indices |
| `llmk-core` | GGUF, planner, expert cache, bandwidth probe |
| `llmk-cpu` | CPU GEMV, llama.cpp-style dot products, thread pool |
| `llmk-qwen4` | Qwen4 graph, greedy sampling and the GPU backend (`src/gpu/`: `drv/` CUDA driver, `rt.rs` runtime, PTX kernels) |
| `llmk-cli` | The `llmk` command |

The real forward pass lives in `llmk-qwen4`: `exp/` is the Qwen4-35B-A3B path and `block_group` is the scaled-down configuration from milestone 6. `Session::step_token` in `llmk-core` deliberately returns `ForwardPending`.

## Build and test

```bash
cargo build --release
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
python -X utf8 ref/limits.py   # code limits enforced by CI
```

Tests that need the real model or a GPU are `#[ignore]`; CI runs only the scaled-down configuration.

```bash
# GPU matches CPU (44/44 top-1); needs a GPU and the GGUF file
LLMK_GGUF=/path/Qwen4-35B-A3B-Q4_K_M.gguf LLMK_ACT_F32=1 \
  cargo test --release -p llmk-qwen4 --test gpu_matches_cpu -- --ignored --nocapture

# 128 greedy tokens against llama.cpp (criteria: ref/LLAMACPP_BASELINE.md)
LLMK_GGUF=/path/Qwen4-35B-A3B-Q4_K_M.gguf \
  cargo test --release -p llmk-qwen4 --test llamacpp_greedy_128 -- --ignored --nocapture

# GPU decode benchmark with per-phase timings
LLMK_PROFILE=1 target/release/llmk bench --model /path/Qwen4-35B-A3B-Q4_K_M.gguf \
  --ids-file ids.txt --ctx 4096 --max-new 256 --ram 24GiB --gpu
```

Part of `crates/llmk-qwen4/src/gpu/gemv.ptx` is generated by `gen_gemv2.py`. To change a v2 kernel, edit the script and run `python3 crates/llmk-qwen4/src/gpu/gen_gemv2.py`. CI checks that the PTX matches its generator. PTX files and generators always use LF line endings (`.gitattributes`).

## Detailed benchmarks

### RAM budget below the model size

Settings: commit `6bf40dd` (2026-12-12/13), `bench --ctx 4096 --max-new 256 --gpu`, a 399-token prompt plus 256 generated tokens. All `LLMK_*` variables were cleared, then `LLMK_PROFILE=1` was set. Every run produced the same 656 tokens (hash `BB-48-08-02-5A-F8`). Prefill numbers in this table predate the prefill rewrite; see [Performance](#performance) for current prefill.

| `--ram` | Planner mode (RAM expert slots) | Prefill tok/s | Decode tok/s | RAM read during decode (MiB/token) | Standby List before → after (peak), GiB |
| --- | --- | ---: | ---: | ---: | --- |
| 24 GiB | Preload, 10,240 experts = 19.45 GiB | 39.59 | **45.87** | 0 | 1.09 → 1.07 (10.93) |
| 20 GiB | LRU, 9,598 | 24.32 | **41.27** | 2.38 | 1.72 → 1.73 (3.20) |
| 20 GiB, `LLMK_DIRECT_IO=0` | LRU, 9,598 | 25.49 | 39.74 | 2.38 | 1.73 → **8.03** (11.19) |
| 16 GiB | LRU, 7,493 | 24.75 | **41.43** | 2.38 | 0.32 → 0.33 (1.80) |
| 8 GiB | LRU, 3,282 | 18.91 | **34.83** | 6.24 | 0.33 → 0.35 (1.83) |

- LRU rows use Direct I/O, the default, except the row marked `LLMK_DIRECT_IO=0`. The Standby List (the Windows page cache) comes from `Win32_PerfRawData_PerfOS_Memory`.
- 20 GiB is still in LRU mode, so it behaves almost like 16 GiB. The planner switches to Preload somewhere between 20 and 24 GiB.
- Direct I/O keeps the Standby List flat. Turning it off at 20 GiB speeds prefill up a little (24.32 → 25.49 tok/s) through the page cache, but the Standby List grows to 8.03 GiB and decode drops to 39.74 tok/s.
- The VRAM expert cache is an LRU of 2,719 slots (1.52 GiB pinned). About 20 experts per token miss VRAM and run on the CPU.

### Against llama.cpp

llama.cpp prebuilt **b13171** (commit `88405c1af`, CUDA 12.4), same GGUF file, `llama-bench -p 400 -n 256 -ngl 99`, default mmap loading.

| Configuration | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| `-ot exps=CPU -t 6` | 146.00 | 26.86 |
| `-ncmoe 36 -t 6` | 248.77 | 29.82 |
| `-ncmoe 32 -t 6` | 303.19 | 33.41 |
| **`-ncmoe 28 -t 10`** | 106.32 | **35.91** |
| `-ncmoe 28 -t 10 -lm none` / `-lm dio` | 124.62 / 126.12 | 34.61 / 35.78 |
| **`-ncmoe 28 -t 10 -p 0 -n 256 -d 400`** (decode after a 400-token prompt, same as `llmk`) | — | **29.14** |
| `-ncmoe 27` / `26` / `25` / `22` / `20`, `-t 6` | 42–58 | 16.62 / 19.56 / 17.35 / 13.70 / 11.52 |

- With `-ncmoe <= 27`, the 8 GB of VRAM spills into system RAM and speed collapses.
- **Decode after a prompt:** LLM Kernel is **+57%** at 24 GiB (45.87 vs 29.14 tok/s), +42% at 16 GiB and +20% at 8 GiB. Against llama.cpp decoding from an empty context (35.91 tok/s), it is about 28% faster at 24 GiB.
- **Caveats:** `llama-bench` sets the context to the test length rather than 4096. llama.cpp has no RAM cap and relies on the page cache through mmap. The two runtimes quantize activations differently.

### Known limits of the low-RAM path

- **LRU prefill** must read about 11.35 GB of experts from SSD on the first batch; the upload to the GPU does not fully overlap with the reads.
- **LRU decode** is slower than Preload: 41.3–41.4 tok/s at 16/20 GiB (1.22 RAM misses per token) and 34.83 at 8 GiB (3.21 per token).
- Without Direct I/O, the Windows page cache makes real RAM use exceed `--ram`, which is why Direct I/O is on by default in LRU mode. Linux has no Direct I/O support yet.

## Configuration

The defaults are the fastest measured configuration. The `LLMK_*` variables below exist for A/B testing, debugging and tests.

- Every variable is declared once in `crates/llmk-env`, which is the only code that reads the environment.
- The crate's `registry` test fails if this table and the code disagree.
- `llmk` warns on stderr about unknown `LLMK_*` names or values of the wrong type, then uses the default.

<details>
<summary><b>Environment variables (<code>LLMK_*</code>)</b>. Descriptions are maintained in Vietnamese.</summary>

| Variable | Default | Effect |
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
| `LLMK_GPU_PLE_PARTS` | 2 | Khi gom PLE song song với lớp đầu, chia lô thành chừng này đoạn (tối đa 8): đoạn sau đang gom thì PLE lớp 1 của đoạn trước đã tính. Trùng bit. Đặt 1 để tính PLE cả lô sau khi gom xong như cũ. |
| `LLMK_GPU_INDEX_POOL` | bật | Trong attention theo lô dài, chuẩn hoá từng hàng truy vấn indexer trên cùng luồng CPU tính điểm hàng đó. Đặt 0 để chuẩn hoá tuần tự như cũ. |
| `LLMK_GPU_ROPE_REUSE` | bật | Dùng chung bảng imRoPE giữa các lớp attention trong cùng lô, kiểm tra lại vị trí đầu mỗi lần. Đặt 0 để tính lại mỗi lớp. |
| `LLMK_GPU_KV_TAKE` | bật | Lô attention đầu từ 2.048 token dùng trực tiếp hai vector kết quả làm cache K và V trên CPU, chừa chỗ cho decode. Đặt 0 để chép như cũ. |
| `LLMK_GPU_SHARED_DMA` | bật | Lô từ 1.024 token có đủ vùng tạm HC và shared MMA đọc router trước shared. Ở dense stage 7, cho DMA expert đã chọn chạy song song với shared khi tính trượt trên card và tắt PREFILL_GEMM. Đặt 0 để đọc router sau shared như cũ. |
| `LLMK_GPU_PREFETCH` | bật | Prefill theo lô từ 1.024 token: cuối MoE mỗi lớp, luồng phụ chép expert lớp kế (đã nằm trong RAM, card chưa có) vào một vùng VRAM riêng trong lúc card tính attention lớp kế. Sổ cache không đổi; tới MoE, expert được chép từ vùng đó sang ô của nó thay vì từ RAM. Thiếu VRAM cho vùng thì bỏ qua, không đẩy expert khỏi cache. Luồng phụ chép vào bộ đệm ghim bằng `LLMK_GPU_STAGE_THREADS` luồng. Đặt 0 để tắt. |
| `LLMK_GPU_PREFETCH_MAX` | 128 | Số expert tối đa chép trước mỗi lớp, theo thứ tự ID. Phần còn lại đi đường cũ lúc MoE, chồng lên lúc card tính phần đã có. |
| `LLMK_GPU_PREFETCH_LATE` | bật | Mỗi expert chép trước có event riêng; MoE chỉ đợi DMA của đúng expert nó nạp và chỉ đợi luồng chép trước xong sau đường trượt. `0` đợi luồng chép trước xếp xong trước đường trượt. |
| `LLMK_GPU_PREFETCH_RING` | 4 | Số lệnh chép trước được chờ cùng lúc trên stream riêng (2–16). Ít thì lệnh chép nhỏ của attention ít phải xếp sau. |
| `LLMK_GPU_STAGE_NT` | bật | Chép expert chưa ghim vào bộ đệm ghim bằng lệnh ghi bỏ qua cache (`movntdq`), bớt lưu lượng RAM. Byte chép không đổi. Đặt 0 để dùng `memcpy` thường. |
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
| `LLMK_GPU_PIN_RAM` | auto | Ghim RAM chứa expert (`cuMemHostRegister`) để card đọc thẳng khi prefill, không qua bước CPU chép sang vùng đệm. Chỉ có tác dụng khi expert được nạp hết vào RAM (preload); chế độ LRU, thường gặp ở máy ít RAM, bỏ qua. `auto` ghim tối đa nửa RAM vật lý, và không ghim nếu lúc đó RAM trống dưới 2 GiB; phần không ghim Windows vẫn đẩy ra đĩa được khi ứng dụng khác cần. Đặt số GiB để chọn mức, `0` để tắt. RAM đã ghim không bị đẩy ra đĩa cho tới khi llmk thoát. Driver tự giới hạn tổng bộ nhớ ghim (khoảng 15 GiB trên máy 32 GB); phần vượt giới hạn chép như cũ. Logits không đổi. |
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
| `LLMK_GPU_ATTN_SPLIT` | bật | `0` xếp attention prefill của lớp một lần sau indexer. Khi bật, các hàng chưa cần indexer chọn block (dưới `top-k` vị trí) lên card trước, card chạy trong lúc CPU chấm điểm các hàng còn lại. Thứ tự kernel không đổi nên logits trùng bit. |
| `LLMK_GPU_RECUR_FAST` | bật | `0` quay về `recur_rows`. Kernel hồi quy DeltaNet prefill nhanh `recur_rows_fast` (trùng từng bit với `recur_rows`): sub-warp 4 luồng × 2 kênh giữ `K` trong thanh ghi (giữ nguyên cây cộng butterfly 16→8→4→2→1), 32 kênh/CTA và nạp hợp tác `Q`/`K`/`V`/`g`/`beta` 3 tầng × 4 token bằng `cp.async`. |
| `LLMK_GPU_MOE_FAST` | bật | `0` quay về `dequant`, `mma_deq_grp`, `mma_gu`, `mma_gu_grp`, `mma_dn`. Họ kernel MoE prefill nhanh `moe_fast.ptx`, trùng từng bit với các kernel cũ: giải lượng tử Q4_K/Q6_K 1 warp mỗi khối, ghi `v4.u32`; MMA chia khối dùng `cp.async` 3 tầng, swizzle XOR và `ldmatrix.x4`, giữ đúng thứ tự K |
| `LLMK_TIMING` | tắt | `1`: in thêm thời gian nạp model, TTFT và phân vị p50/p95 mỗi token từ token thứ hai |
| `LLMK_PLAN` | tắt | `1`: in [kế hoạch thực thi](docs/D2.md) từng lớp ra stderr khi mở model |
| `LLMK_GGUF` | — | Đường dẫn GGUF cho các test `#[ignore]` (`gpu_matches_cpu`, `llamacpp_greedy_128`) |
| `LLMK_QWEN4_GGUF` | — | Như `LLMK_GGUF`, được ưu tiên trong `llamacpp_greedy_128` và test cấu hình `exp` |
| `LLMK_RAM` | 24 GiB | Ngân sách RAM (byte) cho các test model thật |

</details>

## Documentation

- **Current:**
  - [`docs/CONG_THUC_TOKEN_GPU.md`](docs/CONG_THUC_TOKEN_GPU.md): the GPU path and the L1–L17 optimization log
  - [`docs/PREFILL_1200.md`](docs/PREFILL_1200.md): prefill optimization log
  - [`docs/REFACTOR_V3.md`](docs/REFACTOR_V3.md): code layout
  - [`docs/KE_HOACH_KERNEL_RUST.md`](docs/KE_HOACH_KERNEL_RUST.md) and [`docs/KE_HOACH_FORWARD.md`](docs/KE_HOACH_FORWARD.md)
  - `docs/DINH_LY_*.md`: the cost theorems
- **Archived:** the original C17/Linux/Qwen3 design, which no longer matches the code: `docs/THIET_KE_KERNEL_LINUX.md`, `docs/KE_HOACH_KERNEL_MOE_80B.md`, `docs/llm_kernel_ides.md`.
- llama.cpp fixtures and baselines live in `ref/`.

Most design documents are written in Vietnamese.

## Contributing

Contributions are welcome. CI enforces the rules in [`docs/QUY_TAC_CODE.md`](docs/QUY_TAC_CODE.md):

- **Size limits:** at most 650 lines per `.rs`/`.py` file and at most 25 methods per type.
- **Constants:** module-level constants live only in `llmk-consts`.
- **Environment:** `LLMK_*` variables are read only through `llmk-env`. A new variable also gets a row in the table above.

Run `python -X utf8 ref/limits.py` before sending a change; it must report zero violations. Performance changes must keep logits byte-identical and should include paired A/B runs (medians and ranges, not best runs).

LLM Kernel is an independent implementation. llama.cpp serves only as an external reference for correctness and speed.

## License

[MIT](LICENSE) © 2026 Thọ Lã Văn (pudo58)
