<div align="center">

# LLM Kernel

**在一块 8 GB 消费级显卡上，运行比内存还大的 35B MoE 模型。**

面向 Qwen4、Qwen3.x 和 gpt-oss 等 MoE 模型，以及 Qwen、Llama、Mistral 稠密模型的 CPU + CUDA 混合推理运行时，使用 Rust 编写，不依赖任何外部 crate。

[![CI](https://github.com/pudo58/llmk/actions/workflows/ci.yml/badge.svg)](https://github.com/pudo58/llmk/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/pudo58/llmk?include_prereleases)](https://github.com/pudo58/llmk/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.98.1](https://img.shields.io/badge/rust-1.98.1-orange.svg?logo=rust)](rust-toolchain.toml)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.lock)
[![CUDA sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76B900.svg?logo=nvidia)](#平台支持)

[English](README.md) · [Tiếng Việt](README.vi.md) · **简体中文**

</div>

---

## 特点

- **比内存还大也能运行。** 运行之前，规划器根据张量大小、内存和空闲显存，决定哪些权重放在显卡、哪些留在内存、哪些从 SSD 读取。33.6 GiB 的模型可以在 32 GB 内存的机器上运行。
- **几秒即可使用。** 输入命令后 4–5 秒出现短回答的第一个字，此时模型仍在加载。
- **聊天页面与 API。** `llmk api` 提供聊天页面和兼容 OpenAI 的 API，支持工具调用。它在你输入时就开始读取问题，并保留对话，因此后续回答几乎立即开始。
- **长文档。** Qwen4 在 8 GB 显卡和 32 GB 内存上最多读取 400,000 token。读过的文档几秒即可重新打开，重启后也一样。
- **懂得让出资源。** 游戏或其他程序需要内存时，llmk 会归还一部分，继续回答，之后再收回。
- **无需额外安装。** 共七个 crate，不使用 crates.io 上的任何包。CUDA 驱动在运行时加载，不需要 CUDA Toolkit；所有内核都是手写 PTX，内嵌在可执行文件中。
- **逐位检验。** 只有 logits 与上一版本逐字节一致的修改才会被接受。少数有意改变舍入方式的修改必须先通过 KL 检验。

## 文档

- [使用指南](docs/GUIDE.zh-CN.md)：聊天、API、长文档、命令与设置
- [开发者文档](docs/DEVELOPER.zh-CN.md)：工作原理、如何检验修改、试过的方案

## 支持的模型

| 架构 | 模型 | 状态 |
| --- | --- | --- |
| `qwen4exp` | Qwen4-35B-A3B | 主要目标，支持全部功能 |
| `qwen35moe` | Qwen3.5/3.6-35B-A3B | CPU 和显卡上的聊天、API 和工具调用。超过 16,384 token 后注意力回到 CPU，速度慢数倍 |
| `qwen3moe` | Qwen3-30B-A3B | 实验性：支持聊天、API 和工具调用。在 RTX 4060 上读取长提示词的速度与 Qwen4 相当 |
| `qwen3`, `qwen2`, `llama` | Qwen3 0.6B–14B、Qwen2.5、Llama 3.1 和 3.2、Mistral 7B | 实验性：支持聊天、API 和工具调用。显卡放不下整个模型时，输出阶段有一部分在 CPU 上计算；提示词仍在显卡上读取。已在 Qwen3-0.6B、4B 和 14B、Qwen2.5-1.5B 和 7B、Llama-3.2-1B 和 3B、Llama-3.1-8B、Mistral-7B-v0.3 上测试；聊天需要与其中之一相同的聊天模板 |
| `gpt-oss` | gpt-oss-20b 和 120b（MXFP4） | 实验性：支持聊天、API 和工具调用。在 8 GB 显卡和 32 GB 内存上运行 120b（59 GiB）：输出约 7.5 token/s，是 llama.cpp 的两倍多；读取 2,766 token 的提示词约为 150 token/s（llama.cpp 为 23）。短提示词仍需约 10 秒，因为大部分专家要从 SSD 读取。20b 输出约 34 token/s |

其他架构在打开模型时会被拒绝。

## 性能

i5-13400F、32 GB DDR4、RTX 4060 8 GB（PCIe Gen4 x8）、Windows 11，模型 `Qwen4-35B-A3B-Q4_K_M.gguf`（33.60 GiB，大于物理内存）。

| 场景 | LLM Kernel | llama.cpp b13171 |
| --- | ---: | ---: |
| 读取 3,999 token 提示词 | **1,320 token/s** | 未在此长度测量 |
| 该提示词之后的输出 | **61.7 token/s** | — |
| 400 token 提示词之后的输出，24 GiB 预算（12 月 12 日） | **45.9 token/s** | 29.1 token/s |
| 8 GiB 内存预算下的输出（12 月 12 日） | **34.8 token/s** | — |

前两行为 2026-12-24 在 `--ram 22GiB` 下 8 次和 4 次运行的中位数。后两行在提交 `6bf40dd` 上测得，llama.cpp 使用其在该显卡上最快的配置。Qwen3.6 的读取速度为 1,317 token/s。更多数据见[开发者文档](docs/DEVELOPER.zh-CN.md#测量结果)和[英文 README](README.md#detailed-benchmarks)。

**内存不足时的 agent 任务。** OpenCode 修复一个小型 Python 项目中的错误，共 6 次，打开模型前空闲内存为 19 GB（使用 `llmk shrink` 生成的文件，2027 年 1 月 1 日）：每次用时 36 秒（中位数），每个请求等待 1.5 秒，输出约 60 token/s。此前的版本（提交 `a4005ea`）用时 63 秒，每个请求等待 5.6 秒，6 次中只有 3 次在 5 分钟内完成。与其他服务器的比较见[开发者文档](docs/DEVELOPER.zh-CN.md#测量结果)。

## 快速开始

从[发布页面](https://github.com/pudo58/llmk/releases)下载适用于 Windows 或 Linux x86-64 的压缩包并解压，无需安装。使用显卡需要 NVIDIA 驱动，以及 Ampere（RTX 30xx）或更新的显卡。Linux 版本需要 glibc 2.34 或更新（Ubuntu 22.04+、Debian 12+）。

```bash
# 在 http://127.0.0.1:8080 打开聊天页面和 API
llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf

# 或在命令行中提一个问题
llmk run --chat --model Qwen4-35B-A3B-Q4_K_M.gguf --prompt "你好"
```

llmk 会为你的电脑选择显卡、内存和上下文，并打印出来。所有命令和设置见[使用指南](docs/GUIDE.zh-CN.md)。提示信息为英语，系统语言为越南语时为越南语；可用 `LLMK_LANG=en` 或 `vi` 指定。

如需从源码构建，需要 Rust 1.98.1（已固定在 `rust-toolchain.toml`）。可执行文件位于 `target/release/llmk`：

```bash
git clone https://github.com/pudo58/llmk
cd llmk
cargo build --release
```

## 平台支持

| 平台 | CPU | 显卡 |
| --- | --- | --- |
| Windows x86-64 | ✅ AVX2/FMA，带标量回退 | ✅ |
| Linux x86-64 | ✅ | ✅ 已在 RTX 4090、L40 和 RTX PRO 4000 Blackwell 上运行 |
| Linux aarch64 | ✅ 可编译，标量路径 | ⚠️ 可编译，尚未运行 |

早于 Ampere 的显卡（RTX 20xx、GTX 16xx）无法使用。在 Linux 容器中，内存预算遵循容器的内存限制。

## 参与贡献

```bash
cargo build --release
python -X utf8 ref/check.py        # 修改必须通过的全部检查；需要显卡和模型
python -X utf8 ref/check.py code   # 不需要显卡的部分
```

CI 检查的代码规则见 [CLAUDE.md](CLAUDE.md)（越南语）：每个文件最多 650 行，每个函数 150 行，每个类型 25 个方法；常量只放在 `llmk-consts`；`LLMK_*` 变量只能通过 `llmk-env` 读取。没有显卡时，请在 pull request 中说明哪些部分没有检查。性能相关的修改必须保持 logits 逐字节一致，并附上交替运行的 A/B 数据（中位数和范围）。

LLM Kernel 是独立实现，llama.cpp 仅作为正确性与速度的外部参照。

## 许可证

[MIT](LICENSE) © 2026 Thọ Lã Văn (pudo58)
