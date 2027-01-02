<div align="center">

# LLM Kernel

**Run a 35B-parameter MoE model larger than your RAM on a single 8 GB consumer GPU.**

A hybrid CPU + CUDA inference runtime for the Qwen4, Qwen3.x and gpt-oss MoE models and for dense Qwen, Llama and Mistral models, written in Rust with zero external crates.

[![CI](https://github.com/pudo58/llmk/actions/workflows/ci.yml/badge.svg)](https://github.com/pudo58/llmk/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/pudo58/llmk?include_prereleases)](https://github.com/pudo58/llmk/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.98.1](https://img.shields.io/badge/rust-1.98.1-orange.svg?logo=rust)](rust-toolchain.toml)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.lock)
[![CUDA sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76B900.svg?logo=nvidia)](#platform-support)

**English** · [Tiếng Việt](README.vi.md) · [简体中文](README.zh-CN.md)

</div>

---

## Why LLM Kernel

- **Bigger than your RAM.** Before anything runs, a planner decides from tensor sizes, your RAM and free VRAM which weights live on the card, which stay in RAM and which are read from the SSD. The 33.6 GiB model runs on a 32 GB machine.
- **Ready in seconds.** The first word of a short answer appears 4–5 seconds after launch, while the model is still loading.
- **Chat page and API.** `llmk api` opens a chat page and an OpenAI-compatible API with tool calls. It reads your question while you type and keeps conversations, so follow-ups start almost at once.
- **Long documents.** Qwen4 reads up to 400,000 tokens on an 8 GB card with 32 GB of RAM, and reopens a document it has read in seconds, even after a restart.
- **A good neighbour.** When a game or another app needs memory, llmk gives some back, keeps answering, and takes it back later.
- **Nothing to install.** Seven crates and nothing from crates.io. The CUDA driver is loaded at run time, so no CUDA toolkit is needed; every kernel is hand-written PTX inside the binary.
- **Checked bit by bit.** A change is accepted only if the logits stay identical to the previous build, byte for byte. The few that change rounding on purpose must first pass a KL test.

## Documentation

| | English | Tiếng Việt | 简体中文 |
| --- | --- | --- | --- |
| Using llmk: chat, API, long documents, commands, settings | [Guide](docs/GUIDE.md) | [Hướng dẫn](docs/GUIDE.vi.md) | [使用指南](docs/GUIDE.zh-CN.md) |
| How it works, checking a change, what was tried | [Developer](docs/DEVELOPER.md) | [Phát triển](docs/DEVELOPER.vi.md) | [开发者文档](docs/DEVELOPER.zh-CN.md) |

## Supported models

| Architecture | Model | Status |
| --- | --- | --- |
| `qwen4exp` | Qwen4-35B-A3B | Main target, everything works |
| `qwen35moe` | Qwen3.5/3.6-35B-A3B | Chat, API and tool calls on CPU and GPU. Past 16,384 tokens attention moves to the CPU and becomes several times slower |
| `qwen3moe` | Qwen3-30B-A3B | Experimental: chat, API and tool calls. Long prompts read about as fast as Qwen4 on an RTX 4060 |
| `qwen3`, `qwen2`, `llama` | Qwen3 0.6B–14B, Qwen2.5, Llama 3.1 and 3.2, Mistral 7B | Experimental: chat, API and tool calls. When the card cannot hold the whole model, part of it runs on the CPU while writing; prompts are still read on the card. Checked on Qwen3-0.6B, 4B and 14B, Qwen2.5-1.5B and 7B, Llama-3.2-1B and 3B, Llama-3.1-8B and Mistral-7B-v0.3; chat needs the template of one of these |
| `gpt-oss` | gpt-oss-20b and 120b (MXFP4) | Experimental: chat, API and tool calls. Runs the 120b (59 GiB) on an 8 GB card and 32 GB of RAM: writes about 7.5 tokens/s, more than twice llama.cpp, and reads a 2,766-token prompt at about 150 tokens/s (llama.cpp 23). Short prompts still take about 10 seconds, because most experts have to come from the SSD. The 20b writes about 34 tokens/s |

Any other architecture is rejected when the model is opened.

## Performance

i5-13400F, 32 GB DDR4, RTX 4060 8 GB (PCIe Gen4 x8), Windows 11, `Qwen4-35B-A3B-Q4_K_M.gguf` (33.60 GiB, larger than physical RAM).

| Workload | LLM Kernel | llama.cpp b13171 |
| --- | ---: | ---: |
| Reading a 3,999-token prompt | **1,320 tokens/s** | not measured at this length |
| Writing after that prompt | **61.7 tokens/s** | — |
| Writing after a 400-token prompt, 24 GiB budget (12 December) | **45.9 tokens/s** | 29.1 tokens/s |
| Writing with an 8 GiB RAM budget (12 December) | **34.8 tokens/s** | — |

The first two rows are medians of 8 and 4 runs on 2026-12-24 with `--ram 22GiB`. The others were measured at commit `6bf40dd`; llama.cpp used its best setting on this card. Qwen3.6 reads at 1,317 tokens/s. More in [Detailed benchmarks](#detailed-benchmarks) and the [developer page](docs/DEVELOPER.md#measurements).

**Agent work when RAM runs short.** OpenCode fixing a bug in a small Python project, six runs, with 19 GB of RAM free before the model opens (file made by `llmk shrink`, 1 January 2027): a run takes 36 seconds (median), each request waits 1.5 seconds and llmk writes about 60 tokens/s. The build before it (commit `a4005ea`) took 63 seconds, waited 5.6 seconds per request and finished only three of the six runs within five minutes. The comparison with other servers is on the [developer page](docs/DEVELOPER.md#measurements).

## Quick start

Download the archive for Windows or Linux x86-64 from the [releases page](https://github.com/pudo58/llmk/releases) and unpack it; there is nothing to install. For the GPU you need an NVIDIA driver and an Ampere (RTX 30xx) or newer card. The Linux build needs glibc 2.34 or newer (Ubuntu 22.04+, Debian 12+).

```bash
# Chat page and API at http://127.0.0.1:8080
llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf

# Or one question on the command line
llmk run --chat --model Qwen4-35B-A3B-Q4_K_M.gguf --prompt "Hello"
```

llmk chooses the card, RAM budget and context for your machine and prints what it chose. Every command and setting is in the [guide](docs/GUIDE.md). Messages are in English, or in Vietnamese on a Vietnamese system; `LLMK_LANG=en` or `vi` chooses.

To build from source you need Rust 1.98.1 (pinned in `rust-toolchain.toml`). The binary is written to `target/release/llmk`:

```bash
git clone https://github.com/pudo58/llmk
cd llmk
cargo build --release
```

## Platform support

| Platform | CPU | GPU |
| --- | --- | --- |
| Windows x86-64 | ✅ AVX2/FMA with scalar fallback | ✅ |
| Linux x86-64 | ✅ | ✅ Run on RTX 4090, L40 and RTX PRO 4000 Blackwell |
| Linux aarch64 | ✅ Builds, scalar path | ⚠️ Builds, not run |

Cards older than Ampere (RTX 20xx, GTX 16xx) do not work. In a Linux container the RAM budget follows the container's memory limit.

## Contributing

```bash
cargo build --release
python -X utf8 ref/check.py        # everything a change must pass; needs a card and the model
python -X utf8 ref/check.py code   # the part that needs no card
```

The code rules that CI enforces are in [CLAUDE.md](CLAUDE.md) (in Vietnamese): at most 650 lines per file, 150 per function and 25 methods per type; constants only in `llmk-consts`; `LLMK_*` variables read only through `llmk-env`. If you have no card, say in the pull request that the rest was not checked. Performance changes must keep logits byte-identical and include interleaved A/B runs, with medians and ranges.

LLM Kernel is an independent implementation. llama.cpp serves only as an external reference for correctness and speed.

## Detailed benchmarks

### RAM budget below the model size

Settings: commit `6bf40dd` (2026-12-12/13), `bench --ctx 4096 --max-new 256 --gpu`, a 399-token prompt plus 256 generated tokens. All `LLMK_*` variables were cleared, then `LLMK_PROFILE=1` was set. Every run produced the same 656 tokens (hash `BB-48-08-02-5A-F8`). Prefill numbers here predate the prefill rewrite; see [Performance](#performance) for current ones.

| `--ram` | Planner mode (RAM expert slots) | Prefill tok/s | Decode tok/s | RAM read during decode (MiB/token) | Standby List before → after (peak), GiB |
| --- | --- | ---: | ---: | ---: | --- |
| 24 GiB | Preload, 10,240 experts = 19.45 GiB | 39.59 | **45.87** | 0 | 1.09 → 1.07 (10.93) |
| 20 GiB | LRU, 9,598 | 24.32 | **41.27** | 2.38 | 1.72 → 1.73 (3.20) |
| 20 GiB, page cache (no Direct I/O) | LRU, 9,598 | 25.49 | 39.74 | 2.38 | 1.73 → **8.03** (11.19) |
| 16 GiB | LRU, 7,493 | 24.75 | **41.43** | 2.38 | 0.32 → 0.33 (1.80) |
| 8 GiB | LRU, 3,282 | 18.91 | **34.83** | 6.24 | 0.33 → 0.35 (1.83) |

- LRU rows use Direct I/O, except the page-cache row, measured before the switch that turned Direct I/O off was removed. It shows why LRU reads bypass the page cache. The Standby List (the Windows page cache) comes from `Win32_PerfRawData_PerfOS_Memory`.
- 20 GiB is still in LRU mode, so it behaves almost like 16 GiB. The planner switches to Preload somewhere between 20 and 24 GiB.
- Since 2026-12-22 Preload needs 21 GiB, and with `--gpu` the process uses about 3 GB less RAM than the budget suggests, because the host copy of the GPU weights is mapped from the file. On a 32 GB machine use `--ram 22GiB` and keep a few GB free: when Windows runs out of RAM, decode can drop below half speed.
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

## License

[MIT](LICENSE) © 2026 Thọ Lã Văn (pudo58)
