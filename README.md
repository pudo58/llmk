<div align="center">

# LLM Kernel

**Run a 35B-parameter MoE model larger than your RAM on a single 8 GB consumer GPU.**

A hybrid CPU + CUDA inference runtime for Qwen4 MoE and Qwen3.5/3.6 MoE, written in Rust with zero external crates.

[![CI](https://github.com/pudo58/llmk/actions/workflows/ci.yml/badge.svg)](https://github.com/pudo58/llmk/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.98.1](https://img.shields.io/badge/rust-1.98.1-orange.svg?logo=rust)](rust-toolchain.toml)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.lock)
[![CUDA sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76B900.svg?logo=nvidia)](#platform-support)

**English** · [Tiếng Việt](README.vi.md) · [简体中文](README.zh-CN.md)

</div>

---

## Why LLM Kernel

- **Planner first.** Before the decode graph runs, a planner decides from tensor sizes, the RAM budget and free VRAM which weights live in VRAM, which stay in RAM and which are streamed from SSD. `llmk plan` also estimates speed from measured RAM and SSD bandwidth. The 33.6 GiB model runs on a 32 GB machine.
- **No CUDA toolkit.** The GPU backend loads the CUDA Driver API at runtime, from `nvcuda.dll` on Windows and `libcuda.so.1` on Linux. All kernels are hand-written PTX embedded in the binary.
- **Checked against the previous build.** On Qwen4 an optimization is accepted only when the logits dumps stay byte-identical to the previous build. The few that change rounding on purpose (FP16 Tensor Core HC in prefill, `LLMK_GPU_HC_MMA`) must first pass a KL gate.
- **Zero dependencies.** The workspace has seven crates and nothing from crates.io: GGUF parsing, quantized GEMV, thread pool and CUDA bindings are all in-tree.
- **Long documents.** Qwen4 reads up to 400,000 tokens on an 8 GB card with 32 GB of RAM (`--ctx 400000`). Past 16,384 tokens the KV cache moves to 8-bit rows in RAM, and the card holds only the blocks that attention picks. `llmk api` saves what it has read to disk, so the same document opens in seconds next time ([how it works](docs/NGU_CANH_DAI.md), in Vietnamese).
- **Low-RAM mode.** With a RAM budget below the model size, experts go through an LRU cache with Direct I/O and parallel SSD reads. With an 8 GiB budget it still decodes at 34.8 tok/s after a 399-token prompt.

## Supported models

The model is chosen by `general.architecture` in the GGUF file; any other architecture is rejected when the model is opened.

| Architecture | Model | Status |
| --- | --- | --- |
| `qwen4exp` | Qwen4-35B-A3B (HC, PLE, sparse-attention indexer) | Main target: CPU path and full GPU path, all benchmarks below |
| `qwen35moe` | Qwen3.5/3.6-35B-A3B (single residual stream, Q8_0 dense weights) | CPU path, batched prefill and decode on the GPU ([`docs/QWEN35_PREFILL.md`](docs/QWEN35_PREFILL.md)) |

`qwen35moe` runs through the same code as Qwen4: its single residual stream is treated as HC with one stream and no mixing. On the GPU its Q8_0 dense weights stay in Q8_0. Its GPU logits are not bit-identical to its CPU path. When the GPU path was added, teacher-forced top-1 agreement with llama.cpp b13171 was 93/96 on three long prompts (CPU path 92/96) and 95/96 on three short ones (CPU path 96/96, the one miss a near-tie). Its full attention runs on the GPU for the first 16,384 positions only. Beyond that attention moves to the CPU, and both prefill and decode become several times slower. Qwen4 has no such limit.

## Performance

Measured on an i5-13400F, 32 GB DDR4, RTX 4060 8 GB (PCIe Gen4 x8) and Windows 11 Pro, using `Qwen4-35B-A3B-Q4_K_M.gguf` (33.60 GiB). This file is larger than physical RAM.

| Workload | LLM Kernel | llama.cpp b13171 |
| --- | ---: | ---: |
| Decode after a 400-token prompt, 24 GiB budget | **45.87 tok/s** | 29.14 tok/s |
| Decode after a 3,999-token prompt, 22 GiB budget | **48.8 tok/s** | — |
| Decode, short chat prompt, 22 GiB budget | **52.6 tok/s** | — |
| Decode, 8 GiB RAM budget | **34.83 tok/s** | — |
| Prefill, 3,999-token prompt | **1,307 tok/s** | not measured at this length |

- **Decode:** the two 22 GiB rows are medians of 5 and 3 interleaved pairs on 2026-12-23, with 256 and 300 generated tokens ([`docs/DECODE_FLOW.md`](docs/DECODE_FLOW.md)). The other rows were measured at commit `6bf40dd` (2026-12-12). llama.cpp ran `llama-bench -p 0 -n 256 -d 400 -ncmoe 28 -t 10`, its best setting on this card.
- **Prefill:** median of 5 interleaved pairs on 2026-12-23 (`prompts/docs_4000.txt`, `--ctx 4352`, `--ram 22GiB`, default settings, with 14 GiB of expert RAM pinned as `LLMK_GPU_PIN_RAM=auto` does when at least 2 GiB of RAM is free; without pinning it is about 8% slower). The optimization log is in [`docs/PREFILL_1200.md`](docs/PREFILL_1200.md).
- **Opening the model:** 4–5 s from launch to the first token of a short chat prompt, SSD included (26 s before 2026-12-23). llmk starts answering while the model is still loading: the experts the prompt needs are read first, the rest follows in the background ([`docs/MO_MODEL.md`](docs/MO_MODEL.md), in Vietnamese).
- **Qwen3.6-35B-A3B** (`Qwen3.6-35B-A3B-Q4_K_M.gguf`, same machine and prompt, interleaved paired runs): prefill **1,317 tok/s** (`155baa6`) and decode 27.8 tok/s (`7032a81`, 5 pairs), against 14.4 and 11.6 tok/s on the CPU-only path. See [`docs/QWEN35_PREFILL.md`](docs/QWEN35_PREFILL.md).
- Full tables are in [Detailed benchmarks](#detailed-benchmarks).

## Quick start

**Requirements:** Rust 1.98.1 (pinned in `rust-toolchain.toml`). For `--gpu`: Windows or Linux x86-64, an NVIDIA driver and an Ampere or newer GPU (RTX 30xx/40xx).

```bash
git clone https://github.com/pudo58/llmk
cd llmk
cargo build --release

# Point it at a model. llmk picks the GPU, RAM budget and context for this machine.
target/release/llmk run --chat --model Qwen4-35B-A3B-Q4_K_M.gguf --prompt "Xin chào"

# Show what it would pick, without running the model
target/release/llmk plan --model Qwen4-35B-A3B-Q4_K_M.gguf

# Measure RAM and SSD bandwidth
target/release/llmk probe

# Or set everything by hand
target/release/llmk plan --model Qwen4-35B-A3B-Q4_K_M.gguf --ram 24GiB --gpu

# Generate 128 tokens from a prompt given as token ids
target/release/llmk run --model Qwen4-35B-A3B-Q4_K_M.gguf --ids-file prompt.ids \
    --ctx 4096 --max-new 128 --ram 24GiB --gpu

# Use a UTF-8 prompt or save its IDs for reuse
model=Qwen4-35B-A3B-Q4_K_M.gguf
target/release/llmk tokenize --model "$model" --prompt "Xin chào" > greeting.ids
target/release/llmk detokenize --model "$model" --ids-file greeting.ids > greeting.txt
target/release/llmk run --model "$model" --prompt "Xin chào" --ctx 4096 --max-new 32 --ram 24GiB
target/release/llmk run --chat --model "$model" --prompt "Xin chào" --thinking off --ctx 4096 --max-new 128 --ram 24GiB
target/release/llmk bench --model "$model" --prompt-file greeting.txt --ctx 4096 --max-new 32 --ram 24GiB
```

> [!NOTE]
> `run`, `bench` and `tune` accept raw text via `--prompt` or `--prompt-file`, or whitespace-separated decimal IDs via `--ids-file`. The GGUF tokenizer supports `gpt2` with `pre=qwen4` or `pre=qwen35`. `tune` encodes text once and reuses the IDs for every measurement. `serve` accepts text and IDs on stdin. `--gate-list` still requires IDs. ID files may be UTF-8 or UTF-16 with a BOM, as PowerShell 5.1 writes them.
>
> Raw text is literal by default: `<|im_start|>` is encoded as plain characters. If you write ChatML yourself, add `--special all`. Text is not NFC-normalized, so decomposed accents (for example copied from macOS) produce more tokens.

`run`, `bench`, `tune` and `tokenize` accept `--chat` with a text prompt for one Qwen4 or Qwen3.6 turn. `--system TEXT` adds a separate message. Chat treats both messages as literal text and rejects `--special`. Thinking defaults to `on`. Only Qwen4 can change `--effort high` to `low` or `xhigh` while thinking is on.

`run --chat` hides everything through the first generated `</think>`. Use `--show-thinking` to see the reasoning or `--thinking off` to skip it. `--json` keeps all `token_ids` and separates `thinking` from `text`.

## Commands

```text
PROMPT  = (--ids-file IDS | --prompt TEXT | --prompt-file FILE)
MACHINE = [--ram 24GiB|auto] [--gpu | --cpu]

llmk probe  [--ssd-file-mib 1024]
llmk tensors --model MODEL
llmk plan   --model MODEL [--ctx 4096] [--state 256MiB] [--ssd-file-mib 1024] [MACHINE]
llmk tokenize --model MODEL (--prompt TEXT | --prompt-file FILE) [--special literal|user|all | --chat] [--json]
llmk detokenize --model MODEL --ids-file IDS [--show-special] [--strict]
llmk run    --model MODEL PROMPT [--ctx 4096] [--max-new 128] [--state 256MiB] [MACHINE]
llmk bench  --model MODEL PROMPT [--ctx 4096] [--max-new 128] [--state 256MiB] [--json] [MACHINE]
llmk bench  --model MODEL --gate-list FILE --ctx 4352 --max-new 32 --ram 24GiB [--gpu] [--gate-warm]
llmk tune   --model MODEL PROMPT [--ctx 4096] [--max-new 128] [MACHINE] [--repeats 3] [--min-gain 3] [--try NAME=VALUE] [--tune-file FILE]
llmk serve  --model MODEL [--ctx N] [--state 256MiB] [MACHINE]
llmk api    --model MODEL [--port 8080] [--ctx N] [--thinking on|off] [--effort xhigh|high|low] [--state 256MiB] [MACHINE]
```

Anything you leave out is chosen for the machine ([details](docs/TU_CHON_CAU_HINH.md), in Vietnamese). llmk uses the GPU if it can hold the model's resident weights, takes the smallest RAM budget that preloads every expert, falls back to an LRU cache when RAM is short, and sizes the context to the prompt. It prints its choices and warns when freeing RAM would help. If you set `--ram` to a number, add `--gpu` to use the card.

| Command | What it does |
| --- | --- |
| `probe` | Measures single- and multi-thread RAM bandwidth plus sequential and random disk reads. The SSD test writes a temporary 1 GiB file by default. |
| `plan` | Prints the placement plan for `--ctx` (4096 by default) without running the model. Its speed estimate uses multi-thread RAM bandwidth and random reads of the model file itself. The VRAM section does not include the KV cache on the card. |
| `tokenize` / `detokenize` | Turn text into one line of IDs, or an ID file back into UTF-8 text. |
| `run` / `bench` | Generate greedily. With text input, `run` prints new text as it is generated and stops at the first EOS; with `--ids-file` it prints every ID, one per line. Use `--output ids` for all IDs or `--json` for both. `bench` always generates `--max-new` tokens, writes all IDs as JSON to stdout and timings to stderr. Add `--tuned` to use saved settings. |
| `tune` | Benchmarks some non-default `LLMK_*` options ([D6](docs/D6.md)). It keeps a setting only if it produces the same ids in a short check, decodes faster than the default in every run and does not slow prefill by more than 10%, then saves it to `MODEL.llmk-tune` keyed by GPU, driver, model and RAM budget. Runs that let llmk pick the RAM budget apply a matching entry automatically. Variables you set yourself always win. |
| `serve` | Loads the model once and prints `ready`. Send one request per line on stdin. Each starts from an empty sequence and gets one stdout line in order ([D7](docs/D7.md)). |
| `api` | Opens a chat page at `http://127.0.0.1:8080` and serves an OpenAI-compatible chat API at `/v1`, streaming or whole, for this machine only. Up to four answers are written at once, taking turns. The chat page reads what you type before you press send, so answers start in about 0.2 s. Multi-turn chat works on Qwen4 and Qwen3.6, tool calls on Qwen4 ([API](docs/API.md), in Vietnamese). |

```text
gen MAX_NEW ID ID ...        -> ok ID ... | full ID ... | stopped ID ... | err REASON
text MAX_NEW PAYLOAD         -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err REASON
chat MAX_NEW on|off PAYLOAD  -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err REASON
```

`full` means the context filled up before `MAX_NEW`. `text` and `chat` stop at EOS, `gen` always runs to `MAX_NEW`. Timings go to stderr: read it or redirect it.

For `text` and `chat`, separate fields with one ASCII space. All remaining spaces belong to the payload. Use `\n`, `\r`, `\t` and `\\` in both directions. `text` encodes literal input. `chat` takes one user message with thinking on (high) or off. Both show only the answer as in `run`. `stop` cancels earlier running and queued requests. `quit` exits.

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
| Linux x86-64 | ✅ | ✅ CUDA Driver API loaded from `libcuda.so.1`; run on RTX 4090 and L40 ([`docs/DECODE_FLOW.md`](docs/DECODE_FLOW.md)) |
| Linux aarch64 | ✅ Builds (CI runs `cargo check`), scalar path | ⚠️ Builds, not run |

On Linux in a container (Docker, RunPod), the RAM probe caps `/proc/meminfo` by the cgroup memory limit, so `--ram` budgets match the pod rather than the host. Linux has no Direct I/O yet, so expert reads go through the page cache.

The PTX targets `sm_80`, so `--gpu` needs an Ampere or newer NVIDIA GPU. Older cards (RTX 20xx, GTX 16xx) fail when the module is loaded.

## Architecture

```text
                 ┌────────────┐
  GGUF file ───► │ llmk-core  │  GGUF reader, planner, expert cache, bandwidth probe
                 └─────┬──────┘
                       ├─────► llmk-tok   text ↔ token IDs for the CLI
                       │ placement plan (VRAM / RAM / SSD)
                 ┌─────▼──────┐     ┌────────────┐
                 │ llmk-decoder │ ──► │ CUDA (PTX) │  Qwen4 / Qwen3.5-3.6 forward, prefill, decode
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
| `llmk-decoder` | Qwen4 and Qwen3.5/3.6 MoE graph, greedy sampling and the GPU backend (`src/gpu/`: `drv/` CUDA driver, `rt.rs` runtime, PTX kernels) |
| `llmk-tok` | CPU tokenizer for GGUF, UTF-8 encoding and decoding |
| `llmk-cli` | The `llmk` command |

The real forward pass lives in `llmk-decoder`: `exp/` is the Qwen4-35B-A3B path, also used for `qwen35moe`, and `block_group` is the scaled-down configuration from milestone 6. `Session::step_token` in `llmk-core` deliberately returns `ForwardPending`.

## Build and test

```bash
cargo build --release
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo check --workspace --target aarch64-unknown-linux-gnu
python -X utf8 ref/limits.py   # code limits enforced by CI
```

`python -X utf8 ref/check.py` runs all of this plus the tests that need a card and the real model, and compares logits byte for byte with stored hashes ([guide](docs/KIEM_TRA.md), in Vietnamese). It takes about 15 minutes on an RTX 4060.

Tests that need the real model are `#[ignore]`; CI runs only the scaled-down configuration. The GPU kernel tests run with the normal suite and skip themselves when the machine has no CUDA device. Set `LLMK_TEST_GPU=1` to turn a skip into a failure.

```bash
# GPU matches CPU (44/44 top-1); needs a GPU and the GGUF file
LLMK_GGUF=/path/Qwen4-35B-A3B-Q4_K_M.gguf LLMK_ACT_F32=1 \
  cargo test --release -p llmk-decoder --test gpu_matches_cpu -- --ignored --nocapture

# 128 greedy tokens against llama.cpp (criteria: ref/LLAMACPP_BASELINE.md)
LLMK_GGUF=/path/Qwen4-35B-A3B-Q4_K_M.gguf \
  cargo test --release -p llmk-decoder --test llamacpp_greedy_128 -- --ignored --nocapture

# GPU decode benchmark with per-phase timings
LLMK_PROFILE=1 target/release/llmk bench --model /path/Qwen4-35B-A3B-Q4_K_M.gguf \
  --ids-file ids.txt --ctx 4096 --max-new 256 --ram 24GiB --gpu
```

PTX files are generated by the Python scripts next to them in `crates/llmk-decoder/src/gpu/`: for example part of `gemv.ptx` by `gen_gemv2.py`, `plain.ptx` (the silu-gated DeltaNet kernels of `qwen35moe`) by `gen_plain.py`. To change a kernel, edit its script and rerun it. CI reruns every generator and fails if a `.ptx` file differs. A new kernel takes the next index in `llmk_consts::decoder::gpu::kernel` and is added to `KERNEL_NAMES`. PTX files and `gen_gemv2.py` always use LF line endings (`.gitattributes`).

## Detailed benchmarks

### RAM budget below the model size

Settings: commit `6bf40dd` (2026-12-12/13), `bench --ctx 4096 --max-new 256 --gpu`, a 399-token prompt plus 256 generated tokens. All `LLMK_*` variables were cleared, then `LLMK_PROFILE=1` was set. Every run produced the same 656 tokens (hash `BB-48-08-02-5A-F8`). Prefill numbers in this table predate the prefill rewrite; see [Performance](#performance) for current prefill.

| `--ram` | Planner mode (RAM expert slots) | Prefill tok/s | Decode tok/s | RAM read during decode (MiB/token) | Standby List before → after (peak), GiB |
| --- | --- | ---: | ---: | ---: | --- |
| 24 GiB | Preload, 10,240 experts = 19.45 GiB | 39.59 | **45.87** | 0 | 1.09 → 1.07 (10.93) |
| 20 GiB | LRU, 9,598 | 24.32 | **41.27** | 2.38 | 1.72 → 1.73 (3.20) |
| 20 GiB, page cache (no Direct I/O) | LRU, 9,598 | 25.49 | 39.74 | 2.38 | 1.73 → **8.03** (11.19) |
| 16 GiB | LRU, 7,493 | 24.75 | **41.43** | 2.38 | 0.32 → 0.33 (1.80) |
| 8 GiB | LRU, 3,282 | 18.91 | **34.83** | 6.24 | 0.33 → 0.35 (1.83) |

- LRU rows use Direct I/O, except the page-cache row, measured before the switch that turned Direct I/O off was removed. It shows why LRU reads bypass the page cache. The Standby List (the Windows page cache) comes from `Win32_PerfRawData_PerfOS_Memory`.
- 20 GiB is still in LRU mode, so it behaves almost like 16 GiB. The planner switches to Preload somewhere between 20 and 24 GiB.
- Since 2026-12-22 Preload needs 21 GiB, and with `--gpu` the process uses about 3 GB less RAM than the budget suggests, because the host copy of the GPU weights is mapped from the file. On a 32 GB machine use `--ram 22GiB` and keep a few GB free: when Windows runs out of RAM, decode can drop below half speed ([`docs/D3.md`](docs/D3.md)).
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
| `LLMK_PROFILE` | tắt | Đặt (giá trị bất kỳ) để in thời gian từng phần mỗi token. GPU báo số lần chờ DMA (`copy_wait_n`), số lần DMA chưa xong (`copy_wait_pending_n`) và tổng thời gian chờ trên stream tính (`copy_stall_ms`, tối đa 64 lần chưa xong mỗi token hoặc lô). Kèm bộ đếm cache expert RAM (`ram_hit`, `ram_miss`, `ram_read_mib`, `ram_io_ms`, `ram_alloc_ms`, `ram_evict_ms`) |
| `LLMK_ACT_F32` | tắt | `1`: bỏ lượng tử hoá activation Q8_K, dùng f32 (chậm hơn; dùng để so hai bản build, bắt buộc cho `gpu_matches_cpu`) |
| `LLMK_FORCE_SCALAR` | tắt | `1`: tắt AVX2/FMA trên x86-64, chạy đường scalar |
| `LLMK_GPU_ROUTE` | bật | `0`: tắt route MoE trên card (L16), quay về chọn expert trên host |
| `LLMK_GPU_ATTN` | bật | `0`: tắt attention decode trên card (L11), quay về lõi CPU trùng bit |
| `LLMK_GPU_PLE_READ` | 48 | Số luồng tạm (2–256) đọc hàng PLE của lô prefill dài: đọc nền ngay từ đầu prefill khi thiếu từ 4.096 hàng. Lượt gom không có đọc nền dùng tối đa 64 luồng, từ 16.384 hàng thiếu. Dưới 2 thì giữ nhóm `LLMK_ROW_READ`. |
| `LLMK_GPU_PREFETCH_MAX` | 128 | Chỉ dùng khi prefill không nạp trước được cả lớp vào cache card (LRU RAM, có đuôi từng token, cache card nhỏ): số expert tối đa chép trước mỗi lớp, theo thứ tự ID. Phần còn lại đi đường cũ lúc MoE, chồng lên lúc card tính phần đã có. |
| `LLMK_GPU_PREFETCH_RING` | 4 | Số lệnh chép trước từ RAM chưa ghim được chờ cùng lúc (2–16); mỗi lệnh giữ một buffer ghim. RAM đã ghim thì chờ tối đa 64 MiB, không theo số này. |
| `LLMK_GPU_ATTN_SPARSE` | bật | Bước 3B: attention có indexer (> 2.048 vị trí) trên card: q/khoá indexer chạy GEMV trên card, host chọn khối, kernel `attn_gather` gom K/V được chọn rồi chạy `attn_part`/`attn_merge`. `0`: về lõi CPU. 4.000 token, 24 GiB: `attn_ms` 30,7 s → 14,2 s, prefill 98,2 s → 82,7 s (token sinh ra giống hệt; logits lệch nhẹ so với lõi CPU, KL ≤ 4e-4) |
| `LLMK_GPU_DENSE_STAGE` | `7` | [Prefill GPU theo lô](docs/PREFILL_GPU.md). `0` dùng đường Step B; giá trị khác là `7`: DeltaNet, attention, shared expert MMA và activation MoE theo lô trên card. |
| `LLMK_GPU_DENSE_WINDOW` | `512` | Số hàng activation DeltaNet mỗi cửa sổ, từ 64 đến 4096, làm tròn lên bội 64. |
| `LLMK_GPU_EXPERT_CAP` | tự động | Giới hạn trên số expert trong VRAM để so sánh khi dung lượng trống thay đổi. |
| `LLMK_GPU_DENSE_GEMM` | bật | Bước 7: prefill theo lô tính key/value PLE (`ple_key`, `ple_value`) của cả lô bằng GEMM `q4gemm8` trên card, phần gate/norm từng token và conv nhân quả chạy song song trên pool (cùng phép tính). `0`: PLE từng token như trước. 24 GiB `dense_ms` 2,00/7,41/14,65 s → 1,51/5,16/9,74 s, prefill 400/2.000/4.000 token 10,30/38,91/80,26 s → 9,86/36,29/74,30 s; token sinh ra giống hệt |
| `LLMK_GPU_HC_BATCH` | bật | Bước 8: prefill theo lô chạy HC (trước attention/DeltaNet ở lượt 1 của DeltaNet, và trước FFN ở mọi lớp) cho cả lô trong vài launch: kernel `hcb_rms`/`hcb_ss`/`hcb_mix` + GEMM `q4gemm8`/`q6gemm8`, khối 256 token, residual từng token qua bảng con trỏ. `0`: HC từng token như trước. Token sinh ra giống hệt |
| `LLMK_GPU_HC_MMA` | `5` | Prefill theo lô (`hc_batch`), mặc định `5` từ 15/12/2026 (qua cổng KL v2, +6,2% prefill docs_4000 có ghim): `0` giữ `q4gemmr`/`q6gemm8` FP32; `5` chạy HC up và `rank` hàng đầu của HC down bằng FP16 Tensor Core, tách activation và trọng số thành hi+lo (3 MMA `W_hi·x_hi + W_hi·x_lo + W_lo·x_hi`, tỷ lệ phần thấp `2^11`, theo Ootomo & Yokota 2022 / Dekker-Ozaki), down chia K 8 đoạn tất định, `hc` hàng `inject` giữ FP32; `6` đối chứng FP32 thuần trên CUDA core chỉ đổi thứ tự cộng (`q4gemm_sk`/`q6gemm_sk`) cho HC up và cả `260` hàng HC down; `7` như `6` nhưng chỉ HC up; `8` như `6` với HC down chia 4 đoạn K. Giá trị khác dùng `5`. Rơi về FP32 khi thiếu VRAM hoặc hình dạng không hỗ trợ (`hc_mma_n`, `hc_mma_fallback_n` trong `LLMK_PROFILE`). |
| `LLMK_GPU_IDX_BATCH` | bật | Bước 9: prefill theo lô, lớp attention: HC trước khối của cả lô theo lô (`hc_batch`), và với attention có indexer thì q/khoá indexer của các token quá `indexer_topk` vị trí tính trước cả lô trên card (GEMV từng token, một lần đợi), đưa vào `positions_q`. `0`: tắt phần indexer (HC attention theo lô theo `LLMK_GPU_HC_BATCH`). 4.000 token, 24 GiB: `attn_idx_ms` 5,24 s → 2,17 s; token sinh ra giống hệt |
| `LLMK_GPU_G3` | `1` | [G3 khi decode](docs/DECODE_G3.md). `1` gói kernel của token tiếp sức vào CUDA Graph ([băng ghi](docs/DECODE_FLOW.md)); `0` tắt. `3` bật thêm graph cho HC và gộp convolution, SiLU, L2 của DeltaNet ở đường thường (thử nghiệm trên Windows). |
| `LLMK_GPU_G4` | `2` | [G4 khi decode greedy](docs/DECODE_G4.md): chọn token trên GPU. `2` chấm thô LM head bằng [bản phác 2 bit](docs/CHON_TOKEN_BAN_PHAC.md) rồi chấm thật các hàng còn cơ hội đứng đầu. `1` chấm thật mọi hàng. `0` tải cả logits về CPU. Tự tắt khi profile hoặc ghi logits. |
| `LLMK_GPU_FLOW` | tự chọn | [Decode chạy liền](docs/DECODE_FLOW.md): xếp lệnh của mọi lớp trong một token mà không đợi card ở từng lớp. Không đặt: *tiếp sức*, CPU tính expert trượt và trao đổi với card qua RAM ghim trong lúc card chạy (cần mọi expert trong RAM); card đủ expert cũng đi đường này nhưng CPU chỉ chọn khối cho attention. `1`: chỉ DeltaNet và attention chạy liền, MoE đợi host. `0`: đợi host ở từng lớp như trước. `2`: MoE chạy liền dù card thiếu expert, expert trượt thì token báo lỗi, chỉ để kiểm |
| `LLMK_RELAY_STALL` | tắt | Chỉ để kiểm: ở token tiếp sức thứ N, CPU ngừng 4 giây, để thử đường nạp lại chuỗi |
| `LLMK_VERIFY_ORACLE` | tắt | Tệp ID greedy sau prompt, chỉ để đo D5 với `LLMK_VERIFY=N` trên GPU. Ghi ID thập phân cách nhau bằng khoảng trắng. Dùng vị trí đã sinh dù chuỗi lệch, hết ID thì ngừng đoán. |
| `LLMK_VERIFY_WRONG` | tắt | Vị trí `j` (từ 0), chỉ để đo rewind và replay với oracle. Mỗi lượt có vị trí này thì thay ID tương ứng bằng `(id+1) % vocab`. |
| `LLMK_ROUTE_TRACE` | tắt | Tệp mới, chỉ để đo router GPU khi decode. Mỗi dòng `step layer id0 … id7 hitmask` theo hệ thập phân, bước và lớp từ 0. Bit i bằng 1 khi ô i trúng cache card. D5 chỉ ghi các bước được nhận, bỏ replay. Đọc bằng `python -X utf8 -I ref/route_union.py trace.txt`. |
| `LLMK_VERIFY` | tự động | [D5](docs/D5.md): số token đoán trước tối đa mỗi lượt khi decode greedy trên GPU (1–14). Token đoán bằng n-gram, chạy cùng token hiện tại trong một lượt theo lô và chỉ được nhận khi trùng kết quả greedy của LM head; đoán sai thì giữ trạng thái sau hàng nhận cuối nếu đủ chỗ, nếu cần sẽ nạp lại phần đã nhận. Tự động: 6 khi card không chứa hết expert, 0 khi chứa hết. Chỉ đoán khi model đang chép nguyên một đoạn của context. `0` tắt |
| `LLMK_MTP_PROBE` | tắt | [MTP](docs/MTP.md): chỉ Qwen4, đường CPU. Nạp thêm lớp MTP `blk.40` và ở mỗi bước in dòng `mtp_probe` gồm greedy của model chính và token lớp MTP đoán theo từng cách nối, để đo tỉ lệ trùng. Không đổi đầu ra của model chính |
| `LLMK_MTP_PROBE_DEPTH` | 1 | Chỉ với `LLMK_MTP_PROBE=1`, chỉ để đo. Đoán tự hồi tiếp 1–3 bước theo A, in ID và biên logit trong `mtp_chain` cho [ref/mtp_chain.py](ref/mtp_chain.py) |
| `LLMK_MTP_PROBE_KV0` | tắt | Chỉ với `LLMK_MTP_PROBE=1`, chỉ để đo. Đặt `1` để dựng thêm hàng KV lớp 40 từ token đầu prompt với H ban đầu bằng 0, căn nhóm nén 4 từ vị trí 0 |
| `LLMK_GPU_G1` | tự động | [G1 khi decode](docs/DECODE_G1.md). `1` lọc expert theo lớp và chép sớm, `0` và giá trị khác dùng chính sách cũ. Mặc định `1` sau prefill có làm nóng cache nếu chưa đặt `LLMK_GPU_ADMIT`. |
| `LLMK_GPU_INSERT` | `2` | Số expert miss mỗi lớp được chép lên VRAM mỗi token |
| `LLMK_GPU_ADMIT` | `16` | Cửa sổ (token) của bộ lọc nhận expert: expert miss chỉ được chép lên card nếu đã miss trong N token gần nhất; `0` nhận mọi expert miss |
| `LLMK_PREFILL_BATCH` | `4096` | Prefill theo lớp: mỗi lô tối đa N token prompt đi qua từng lớp (HC, DeltaNet/attention vẫn theo thứ tự token), expert trượt của cả lô gom theo expert, mỗi expert đọc từ cache RAM và chép lên card nhiều nhất một lần mỗi lớp. Mặc định cả prompt (tới 4096 token) là một lô; activation lô lớn thiếu VRAM thì tạm gỡ expert LRU trên card, trả lại sức chứa khi giải phóng. `0`/`1`: nạp từng token như trước. Token sinh ra giống hệt (hash 656 token không đổi) |
| `LLMK_PREFILL_TAIL` | tự chọn | Số token cuối prompt vẫn nạp từng token khi prefill theo lô. Không đặt: `0` khi cache RAM giữ được ít nhất nửa số expert (24/20/16 GiB, cache card được làm nóng bằng `LLMK_PREFILL_WARM`), `128` khi RAM nhỏ hơn (vd. 8 GiB: đuôi để lại thứ tự LRU RAM tốt hơn cho decode) |
| `LLMK_PREFILL_WARM` | `128` | Khi không có đuôi: đếm tần suất (lớp, expert) router chọn trong N token cuối của lô prefill, rồi chép số slot card expert nóng nhất lên VRAM (nguội trước, nóng nhất vào sau cùng = đầu MRU) từ cache RAM, không đọc SSD. `0`: tắt |
| `LLMK_LOGITS_DUMP` | — | Đường dẫn file: ghi logits f32 (LE) của mỗi bước sinh nối tiếp vào file. Dùng cho `ref/prefill_check.ps1` (Bước 6): so prefill mặc định với prefill chính xác từng token (`LLMK_PREFILL_BATCH=1`) theo top-1, max \|Δlogit\|, KL và chuỗi greedy |
| `LLMK_PREFILL_GPU` | bật | Prefill theo lô: chép expert trượt của lớp lên VRAM và tính trên card thay vì CPU. `0`: tính trên CPU |
| `LLMK_GPU_DELTANET` | bật | Prefill theo lô: DeltaNet hai lượt trên card. Lượt 1 tính HC + `ba` cho cả lô, đọc `ba`/`inject` một lần mỗi lớp; lượt 2 chạy qkv/conv/L2/GDN/proj từng token không readback. `0`: tắt. Token sinh ra giống hệt. Bật mặc định từ Bước 3 (cả prompt một lô): 24 GiB `linear_ms` 2,85 s → 1,02 s (400 token), 14,3 s → 5,1 s (2.000), 28,6 s → 10,3 s (4.000); prefill 400/2.000/4.000 token 10,03/38,80/99,77 s → 9,68/37,34/96,79 s; 16 GiB DIO 23,26 → 25,11 tok/s, 8 GiB DIO 17,21 → 17,41 tok/s (đo liền nhau) |
| `LLMK_LOAD_READ` | 4 | Số luồng (1–16) nạp nền expert vào RAM lúc mở model. Expert đang có người đợi luôn có 8 luồng riêng. Cùng byte. Xem [mở model nhanh](docs/MO_MODEL.md) |
| `LLMK_PAR_READ` | 4 | Số luồng (mỗi luồng một handle, giới hạn 1–16) đọc song song các expert trượt RAM của một lô (`with_experts`, `with_experts_stream`), khi lô có từ 2 expert trở lên (kể cả decode). `1`: đọc tuần tự như cũ. Cùng byte, cùng slot LRU, token sinh ra giống hệt |
| `LLMK_READ_GAP` / `LLMK_READ_RUN` | 1 / 16 | Khi đọc lô: xếp expert trượt theo (lớp, ID), gộp các expert cùng lớp có ID cách nhau không quá `GAP` (và cả đoạn trải không quá `RUN` ID) thành một lần đọc mỗi phần gate/up/down. Giá trị giới hạn 1–256 |
| `LLMK_ROW_READ` | 16 | Số luồng (mỗi luồng một handle, giới hạn 1–64) đọc song song các hàng bảng gather còn thiếu trong row cache: bảng PLE n-gram 14 GB (16 hàng mỗi token) và embedding. Hàng PLE và embedding của cả lô prefill, lượt kiểm và lượt nạp lại D5 gom một lần, khử trùng, đọc theo offset tăng dần; decode gom 16 hàng PLE của token trong một lần. Luồng tạo một lần rồi dùng lại, luôn đọc qua page cache (kể cả khi cache expert LRU đọc không đệm). `1`: đọc tuần tự. Cùng byte. Xem `docs/PLE_GOM.md` |
| `LLMK_GPU_KERNEL_PROFILE` | tắt | `1`: đo thời gian GPU từng kernel bằng cặp cuEvent (thêm đồng bộ, không dùng khi đo tốc độ) |
| `LLMK_GPU_MEM` | tắt | `1`: in dòng `LLMK_GPU_MEM` ở mỗi mốc pha (mở model, cấp vùng prefill, đỉnh prefill, sau prefill, sau làm nóng, sau decode, reset) gồm VRAM trống, phần llmk đang giữ và đỉnh của pha, chia theo trọng số, expert, trạng thái chuỗi, scratch và vùng tạm, cùng số slot, số lần cấp phát, RSS và RAM trống. Xem [D3](docs/D3.md). Không dùng khi đo tốc độ |
| `LLMK_GPU_VRAM_LIMIT` | tắt | Hạn mức (MiB) cho tổng bộ nhớ device llmk được cấp, kể cả trọng số ghim. Vượt hạn mức thì lời cấp phát trả lỗi thiếu VRAM như driver. Dùng để thử đường thiếu VRAM và giữ cùng sức chứa khi A/B. Với `LLMK_DETERMINISTIC=1` đây là ngân sách cố định, vùng từ 1 MiB tính tròn trang 2 MiB |
| `LLMK_HABIT` | cạnh model | [Nhớ thói quen](docs/THOI_QUEN.md): `llmk api` nhớ mỗi loại câu hỏi hay dùng expert nào trong `MODEL.llmk-habit`. Đặt đường dẫn khác để đổi chỗ lưu, `0` để tắt. |
| `LLMK_BOOKS` | cạnh model | `llmk api` lưu tài liệu dài đã đọc vào thư mục `MODEL.llmk-books` để lần sau mở lại không phải đọc ([ngữ cảnh dài](docs/NGU_CANH_DAI.md#lưu-tài-liệu-đã-đọc)). Đặt đường dẫn khác để đổi chỗ lưu, `0` để tắt. |
| `LLMK_LONG_CTX` | `16384` | Hội thoại dài hơn số token này thì giữ K/V ở 8 bit trong RAM, card chỉ giữ phần đang dùng ([ngữ cảnh dài](docs/NGU_CANH_DAI.md)). Chỉ có tác dụng khi chạy bằng card và model có indexer (Qwen4). |
| `LLMK_SHARE` | bật | [Nhường máy](docs/NHUONG_MAY.md): `llmk api` trả bớt VRAM khi ứng dụng khác thiếu và RAM khi máy sắp hết, rồi lấy lại khi dư. Chỉ trên Windows. `0` để tắt. |
| `LLMK_GPU_PIN_RAM` | auto | Ghim RAM chứa expert (`cuMemHostRegister`) để card đọc thẳng khi prefill, không qua bước CPU chép sang vùng đệm. Chỉ có tác dụng khi expert được nạp hết vào RAM (preload); chế độ LRU, thường gặp ở máy ít RAM, bỏ qua. `auto` ghim tối đa nửa RAM vật lý, và không ghim nếu lúc đó RAM trống dưới 2 GiB; phần không ghim Windows vẫn đẩy ra đĩa được khi ứng dụng khác cần. Đặt số GiB để chọn mức, `0` để tắt. RAM đã ghim không bị đẩy ra đĩa cho tới khi llmk thoát. Driver tự giới hạn tổng bộ nhớ ghim (khoảng 15 GiB trên máy 32 GB); phần vượt giới hạn chép như cũ. Logits không đổi. |
| `LLMK_GPU_MOE_ROUTE_BATCH` | bật | Bước A2: prefill theo lô chạy router và shared expert của cả lô trên card. `0`: router từng token |
| `LLMK_GPU_MOE_COMB_BATCH` | bật | Bước A: prefill theo lô combine MoE của cả lô trong một launch (`hcb_comb`). `0`: combine từng token |
| `LLMK_GPU_MOE_MMA` | bật | Bước B: expert trượt được nhiều token của lô dùng thì chạy GEMM FP16 Tensor Core trên card. `0`: về đường từng token của Bước A2 |
| `LLMK_GPU_MOE_MMA_MIN` | `16` | Số token tối thiểu của lô dùng chung một expert trượt để expert đó đi đường `LLMK_GPU_MOE_MMA` |
| `LLMK_GPU_MOE_GROUP` | `3` | Prefill theo lô: số expert nóng tối đa (2 hoặc 3) chạy chung một lần giải lượng tử, gom hàng và gate/up; down vẫn từng expert theo thứ tự cũ nên cùng byte. Dùng vùng tạm HC của lô, không cấp thêm VRAM. `0` hoặc `1`: từng expert như trước. Xem `docs/PREFILL_1000.md` |
| `LLMK_TIMING` | tắt | `1`: in thêm thời gian nạp model, TTFT và phân vị p50/p95 mỗi token từ token thứ hai |
| `LLMK_DETERMINISTIC` | tắt | `1`: [chế độ tất định](docs/TAT_DINH.md) cho test, A/B và gỡ lỗi. Mọi quyết định theo VRAM dùng một ngân sách cố định (tổng VRAM của card trừ 1,25 GiB, hoặc `LLMK_GPU_VRAM_LIMIT`) thay cho số trống lúc chạy, và mỗi yêu cầu bắt đầu với cache expert trống. Card không đủ ngân sách, hoặc hết VRAM thật giữa chừng, thì báo lỗi thay vì đổi đường tính |
| `LLMK_PLAN` | tắt | `1`: in [kế hoạch thực thi](docs/D2.md) từng lớp ra stderr khi mở model, và khi đóng model in số token × lớp của prefill đi từng đường khối: lô hay từng token (`LLMK_PLAN path`) |
| `LLMK_GGUF` | — | Đường dẫn GGUF Qwen4 cho các test `#[ignore]` của `llmk-decoder` |
| `LLMK_QWEN4_GGUF` | — | Như `LLMK_GGUF`, được ưu tiên trong `llamacpp_greedy_128`, test cấu hình `exp` và test model thật của `llmk-tok` |
| `LLMK_QWEN36_GGUF` | — | Đường dẫn GGUF Qwen3.6 cho test model thật của `llmk-tok` và `llmk-core` |
| `LLMK_RAM` | 24 GiB | Ngân sách RAM (byte) cho các test model thật |
| `LLMK_TEST_GPU` | tắt | `1`: test kernel GPU báo lỗi thay vì tự bỏ qua khi máy không có CUDA |

</details>

## Documentation

- **Current:**
  - [`docs/CONG_THUC_TOKEN_GPU.md`](docs/CONG_THUC_TOKEN_GPU.md): the GPU path and the L1–L17 optimization log
  - [`docs/PREFILL_1200.md`](docs/PREFILL_1200.md): prefill optimization log
  - [`docs/QWEN35_PREFILL.md`](docs/QWEN35_PREFILL.md): Qwen3.5/3.6 MoE on the GPU path
  - [`docs/REFACTOR_V3.md`](docs/REFACTOR_V3.md): code layout
  - [`docs/KE_HOACH_KERNEL_RUST.md`](docs/KE_HOACH_KERNEL_RUST.md) and [`docs/KE_HOACH_FORWARD.md`](docs/KE_HOACH_FORWARD.md)
  - [`docs/KIEM_TRA.md`](docs/KIEM_TRA.md): how to check a change
  - [`docs/NGU_CANH_DAI.md`](docs/NGU_CANH_DAI.md): long contexts
  - `docs/DINH_LY_*.md`: the cost theorems
- **Archived:** the original C17/Linux/Qwen3 design, which no longer matches the code: `docs/THIET_KE_KERNEL_LINUX.md`, `docs/KE_HOACH_KERNEL_MOE_80B.md`, `docs/llm_kernel_ides.md`.
- llama.cpp fixtures and baselines live in `ref/`.

Most design documents are written in Vietnamese.

## Contributing

Contributions are welcome. CI enforces the rules in [`docs/QUY_TAC_CODE.md`](docs/QUY_TAC_CODE.md):

- **Size limits:** at most 650 lines per `.rs`/`.py` file and at most 25 methods per type.
- **Constants:** module-level constants live only in `llmk-consts`.
- **Environment:** `LLMK_*` variables are read only through `llmk-env`. A new variable also gets a row in the table above.

Run `python -X utf8 ref/check.py` before sending a change ([guide](docs/KIEM_TRA.md)). On another card or CPU, compare with a build of `main` using `--old`. Without a card, run `ref/check.py code` and say in the pull request that the rest was not checked. Performance changes must keep logits byte-identical and should include paired A/B runs (medians and ranges, not best runs).

LLM Kernel is an independent implementation. llama.cpp serves only as an external reference for correctness and speed.

## License

[MIT](LICENSE) © 2026 Thọ Lã Văn (pudo58)
