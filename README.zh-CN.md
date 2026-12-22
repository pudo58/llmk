<div align="center">

# LLM Kernel

**在一块 8 GB 消费级显卡上，运行比内存还大的 35B MoE 模型。**

面向 Qwen4 MoE 与 Qwen3.5/3.6 MoE 的 CPU + CUDA 混合推理运行时，使用 Rust 编写，不依赖任何外部 crate。

[![CI](https://github.com/pudo58/llmk/actions/workflows/ci.yml/badge.svg)](https://github.com/pudo58/llmk/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.98.1](https://img.shields.io/badge/rust-1.98.1-orange.svg?logo=rust)](rust-toolchain.toml)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.lock)
[![CUDA sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76B900.svg?logo=nvidia)](#平台支持)

[English](README.md) · [Tiếng Việt](README.vi.md) · **简体中文**

</div>

---

## 特点

- **先规划，再运行。** 在执行解码图之前，规划器根据张量大小、内存预算和空闲显存，决定哪些权重放在显存、哪些留在内存、哪些从 SSD 读取。`llmk plan` 还会用实测的内存与 SSD 带宽估算速度。33.6 GiB 的模型可以在 32 GB 内存的机器上运行。
- **无需 CUDA Toolkit。** GPU 后端在运行时加载 CUDA Driver API（Windows 为 `nvcuda.dll`，Linux 为 `libcuda.so.1`），所有内核均为手写 PTX，嵌入在可执行文件中。
- **与上一版本对比。** 在 Qwen4 上，每一项优化只有在 logits 转储与上一版本逐字节一致时才会被接受。少数有意改变舍入方式的优化（预填充中用 FP16 Tensor Core 计算 HC，`LLMK_GPU_HC_MMA`）必须先通过 KL 检验。
- **零外部依赖。** 工作区共七个 crate，不使用 crates.io 上的任何包；GGUF 解析、量化 GEMV、线程池和 CUDA 绑定都在仓库内实现。
- **内存不足也能运行。** 当内存预算小于模型时，专家权重经由 LRU 缓存，并以 Direct I/O 并行读取 SSD。在 8 GiB 预算下，399 token 提示词之后的解码仍可达 34.8 tok/s。

## 支持的模型

模型由 GGUF 文件中的 `general.architecture` 决定；其他架构在打开模型时会被拒绝。

| 架构 | 模型 | 状态 |
| --- | --- | --- |
| `qwen4exp` | Qwen4-35B-A3B（HC、PLE、稀疏注意力索引器） | 主要目标：CPU 路径与完整 GPU 路径，下方所有基准测试 |
| `qwen35moe` | Qwen3.5/3.6-35B-A3B（单条残差流，Q8_0 稠密权重） | CPU 路径，GPU 上的批量预填充与解码（[`docs/QWEN35_PREFILL.md`](docs/QWEN35_PREFILL.md)） |

`qwen35moe` 与 Qwen4 共用代码：单条残差流被视为只有一条流、不做混合的 HC。在 GPU 上，Q8_0 稠密权重保持 Q8_0 格式。其 GPU logits 与其 CPU 路径并非逐位一致。加入 GPU 路径时，与 llama.cpp b13171 的强制解码 top-1 一致率：三个长提示词为 93/96（CPU 路径 92/96），三个短提示词为 95/96（CPU 路径 96/96，唯一的差异是一个接近平局的步骤）。它的完整注意力只在前 16,384 个位置上使用 GPU；超过之后注意力回到 CPU，预填充和解码都会慢数倍。Qwen4 没有此限制。

## 性能

测试平台：i5-13400F、32 GB DDR4、RTX 4060 8 GB（PCIe Gen4 x8）、Windows 11 Pro。模型 `Qwen4-35B-A3B-Q4_K_M.gguf` 为 33.60 GiB，大于物理内存。

| 场景 | LLM Kernel | llama.cpp b13171 |
| --- | ---: | ---: |
| 400 token 提示词之后的解码，24 GiB 预算 | **45.87 tok/s** | 29.14 tok/s |
| 解码，8 GiB 内存预算 | **34.83 tok/s** | — |
| 预填充（prefill），3,999 token 提示词 | **1,074 tok/s** | 未在此长度测试 |

- **解码：** 在提交 `6bf40dd`（2026-12-12）上测得。llama.cpp 使用 `llama-bench -p 0 -n 256 -d 400 -ncmoe 28 -t 10`，这是它在这张显卡上最快的配置。
- **预填充：** 在提交 `155baa6` 上交替运行 3 对取中位数（`prompts/docs_4000.txt`，`--ctx 4352`，默认配置；按 `LLMK_GPU_PIN_RAM=auto` 在空闲内存不少于 2 GiB 时的做法锁定 16 GiB 专家内存，不锁定时约慢 5–8%）。之后的重构在成对测试中变化不超过约 1%。优化记录见 [`docs/PREFILL_1200.md`](docs/PREFILL_1200.md)。
- **Qwen3.6-35B-A3B**（`Qwen3.6-35B-A3B-Q4_K_M.gguf`，同一台机器与提示词，成对交替运行）：预填充 **1,317 tok/s**（`155baa6`），解码 27.8 tok/s（`7032a81`，5 对）；仅用 CPU 时分别为 14.4 和 11.6 tok/s。见 [`docs/QWEN35_PREFILL.md`](docs/QWEN35_PREFILL.md)。
- 完整数据见[详细基准测试](README.md#detailed-benchmarks)（英文）。

## 快速开始

**环境要求：** Rust 1.98.1（已固定在 `rust-toolchain.toml`）。使用 `--gpu` 需要 Windows 或 Linux x86-64、NVIDIA 驱动，以及 Ampere 或更新架构的显卡（RTX 30xx/40xx）。

```bash
git clone https://github.com/pudo58/llmk
cd llmk
cargo build --release

# 测量规划器使用的内存与 SSD 带宽
target/release/llmk probe

# 查看 24 GiB 内存预算下每个张量的放置位置
target/release/llmk plan --model Qwen4-35B-A3B-Q4_K_M.gguf --ram 24GiB --gpu

# 以 token id 形式的提示词生成 128 个 token
target/release/llmk run --model Qwen4-35B-A3B-Q4_K_M.gguf --ids-file prompt.ids \
    --ctx 4096 --max-new 128 --ram 24GiB --gpu

# 单轮对话，关闭思考
target/release/llmk run --chat --model Qwen4-35B-A3B-Q4_K_M.gguf --prompt "你好" --thinking off --ctx 4096 --max-new 128 --ram 24GiB
```

> [!NOTE]
> `run`、`bench` 和 `tune` 可通过 `--prompt` 或 `--prompt-file` 读取原始文本，也可通过 `--ids-file` 读取以空白分隔的十进制 ID。分词器支持 `pre` 为 `qwen4` 或 `qwen35` 的 GGUF `gpt2` 模型。`tune` 只对文本编码一次，所有测量都复用这组 ID。`serve` 通过 stdin 接收文本和 ID。`--gate-list` 仍只接受 ID。

`run`、`bench`、`tune` 和 `tokenize` 支持在文本输入时使用 `--chat` 进行 Qwen4 或 Qwen3.6 单轮对话。`--system TEXT` 会单独添加一条系统消息。两条消息的内容都按字面编码，不能使用 `--special`。默认开启思考。只有 Qwen4 在开启思考时可以将默认的 `--effort high` 改为 `low` 或 `xhigh`。

`run --chat` 默认隐藏新生成的内容，直到遇到第一个 `</think>`。用 `--show-thinking` 查看思考过程，或用 `--thinking off` 关闭思考。`--json` 保留全部 `token_ids`，并分别输出 `thinking` 和 `text`。

## 命令

```text
PROMPT = (--ids-file IDS | --prompt TEXT | --prompt-file FILE)

llmk tune --model MODEL PROMPT --ctx 4096 --max-new 128 --ram 24GiB [--gpu] [--repeats 3] [--min-gain 3] [--try NAME=VALUE] [--tune-file FILE]
llmk serve --model MODEL --ctx 4096 --ram 24GiB [--state 256MiB] [--gpu]
```

| 命令 | 作用 |
| --- | --- |
| `probe` | 测量单线程与多线程内存带宽，以及磁盘顺序读和随机读速度。SSD 测试会写入一个临时文件，默认 1 GiB。 |
| `plan` | 按 `--ctx`（默认 4096）打印放置方案，不运行模型。速度估算使用多线程内存带宽和对模型文件本身的随机读。显存部分不含显卡上的 KV。 |
| `tokenize` / `detokenize` | 将文本转换为一行 ID，或将 ID 文件解码为 UTF-8 文本。 |
| `run` / `bench` | 输入文本时，`run` 边生成边输出新文本，遇到首个 EOS 即停止；要自己编写 ChatML 时请加 `--special all`。`--output ids` 输出完整 ID 序列，`--json` 同时输出两者。`bench` 总是生成 `--max-new` 个 token，将完整 ID 序列以 JSON 写入 stdout，耗时写入 stderr。加 `--tuned` 使用已保存的配置。 |
| `tune` | 测试部分默认关闭的 `LLMK_*` 选项（[D6](docs/D6.md)），只保留在短校验中生成 id 相同、每轮解码都快于默认值且预填充变慢不超过 10% 的配置，按显卡、驱动、模型和内存预算保存到 `MODEL.llmk-tune`。你手动设置的变量始终优先。 |
| `serve` | 加载一次模型后输出 `ready`。从 stdin 逐行读取请求。每个请求从空序列开始，按顺序在 stdout 输出一行结果（[D7](docs/D7.md)）。 |

```text
gen MAX_NEW ID ID ...        -> ok ID ... | full ID ... | stopped ID ... | err 原因
text MAX_NEW PAYLOAD         -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err 原因
chat MAX_NEW on|off PAYLOAD  -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err 原因
```

`full` 表示在达到 `MAX_NEW` 之前上下文已满。`text` 和 `chat` 在 EOS 处停止，`gen` 总是运行到 `MAX_NEW`。耗时写入 stderr，请读取或重定向它。

`text` 和 `chat` 的字段之间用一个 ASCII 空格分隔，其余空白均属于正文。输入和输出都使用 `\n`、`\r`、`\t` 和 `\\` 转义。`text` 按字面编码。`chat` 接收单轮用户消息，`on` 开启高强度思考，`off` 关闭思考。两者的显示规则与 `run` 默认设置相同。`stop` 取消此前正在运行和排队的请求，`quit` 退出。

完整参数与 logits 对比方法（`--force-ids`、`--gate-list`）见[英文 README](README.md#commands)。

## 平台支持

| 平台 | CPU | GPU（`--gpu`） |
| --- | --- | --- |
| Windows x86-64 | ✅ AVX2/FMA，带标量回退 | ✅ 从 `nvcuda.dll` 加载 CUDA Driver API，无需 Toolkit |
| Linux x86-64 | ✅ | ✅ 从 `libcuda.so.1` 加载 CUDA Driver API；已在 RTX 4090 和 L40 上运行（[`docs/DECODE_FLOW.md`](docs/DECODE_FLOW.md)） |
| Linux aarch64 | ✅ 可编译（CI 运行 `cargo check`），标量路径 | ⚠️ 可编译，尚未运行 |

PTX 目标为 `sm_80`，因此 `--gpu` 需要 Ampere 或更新的 NVIDIA 显卡。更旧的显卡（RTX 20xx、GTX 16xx）在加载模块时会失败。

## 架构

| Crate | 职责 |
| --- | --- |
| `llmk-env` | `LLMK_*` 环境变量注册表，也是唯一读取环境变量的地方 |
| `llmk-consts` | 所有模块级常量，包括 GPU 内核编号 |
| `llmk-core` | GGUF、规划器、专家缓存、带宽探测 |
| `llmk-cpu` | CPU GEMV、llama.cpp 风格点积、线程池 |
| `llmk-decoder` | Qwen4 与 Qwen3.5/3.6 MoE 计算图、贪心采样与 GPU 后端（`src/gpu/`：`drv/` CUDA 驱动、`rt.rs` 运行时、PTX 内核） |
| `llmk-tok` | 在 CPU 上使用 GGUF 分词器对 UTF-8 文本进行编码和解码 |
| `llmk-cli` | `llmk` 命令行 |

## 构建与测试

```bash
cargo build --release
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release
cargo check --workspace --target aarch64-unknown-linux-gnu
python -X utf8 ref/limits.py   # CI 检查的代码规模限制
```

需要真实模型的测试均标记为 `#[ignore]`，CI 只运行缩小配置。GPU 内核测试随普通测试一起运行，机器没有 CUDA 设备时会自动跳过；设置 `LLMK_TEST_GPU=1` 可使跳过变为失败。运行方法见[英文 README](README.md#build-and-test)。

PTX 由 `crates/llmk-decoder/src/gpu/` 中同目录的 Python 脚本生成（例如 `gemv.ptx` 的一部分由 `gen_gemv2.py` 生成，`plain.ptx` 由 `gen_plain.py` 生成）。修改内核时请修改脚本并重新运行。CI 会重新运行所有生成脚本，`.ptx` 不一致即失败。新内核使用 `llmk_consts::decoder::gpu::kernel` 中的下一个编号，并加入 `KERNEL_NAMES`。

## 配置

默认值即为实测最快的配置。`LLMK_*` 环境变量用于 A/B 测试、调试和测试，完整列表见 [README.md](README.md#configuration)。所有变量都在 `crates/llmk-env` 中统一声明。

## 文档

设计文档大多使用越南语撰写。当前文档包括：

- [`docs/CONG_THUC_TOKEN_GPU.md`](docs/CONG_THUC_TOKEN_GPU.md)：GPU 路径与 L1–L17 优化记录
- [`docs/PREFILL_1200.md`](docs/PREFILL_1200.md)：预填充优化记录
- [`docs/QWEN35_PREFILL.md`](docs/QWEN35_PREFILL.md)：Qwen3.5/3.6 MoE 的 GPU 路径
- [`docs/REFACTOR_V3.md`](docs/REFACTOR_V3.md)：代码结构

## 参与贡献

CI 会检查 [`docs/QUY_TAC_CODE.md`](docs/QUY_TAC_CODE.md) 中的规则：

- **规模限制：** 每个 `.rs`/`.py` 文件最多 650 行，每个类型最多 25 个方法。
- **常量：** 模块级常量只能放在 `llmk-consts`。
- **环境变量：** `LLMK_*` 变量只能通过 `llmk-env` 读取；新增变量需在 `README.md` 的表格中加一行。

提交前请运行 `python -X utf8 ref/limits.py`，结果必须为零违规。性能相关的修改必须保持 logits 逐字节一致，并附上成对的 A/B 测试结果（中位数与范围，而非最快的一次）。

LLM Kernel 是独立实现，llama.cpp 仅作为正确性与速度的外部参照。

## 许可证

[MIT](LICENSE) © 2026 Thọ Lã Văn (pudo58)
