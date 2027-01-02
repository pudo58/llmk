# llmk 使用指南

[English](GUIDE.md) · [Tiếng Việt](GUIDE.vi.md) · **简体中文**

llmk 能在一块 8 GB 显卡上运行比内存还大的 35B MoE 模型。本页面向使用者：打开模型、聊天、调用 API、阅读长文档以及各项设置。想修改代码请看 [DEVELOPER.zh-CN.md](DEVELOPER.zh-CN.md)。

本页所有数据均在 RTX 4060 8 GB、i5-13400F、32 GB 内存、Windows 11 上使用 `Qwen4-35B-A3B-Q4_K_M.gguf` 测得。

- [开始使用](#开始使用)
- [llmk 会自动选择什么](#llmk-会自动选择什么)
- [聊天页面](#聊天页面)
- [API](#api)
- [工具调用与 OpenCode](#工具调用与-opencode)
- [长文档](#长文档)
- [与其他程序共用电脑](#与其他程序共用电脑)
- [命令](#命令)
- [可重复的结果](#可重复的结果)
- [环境变量](#环境变量)
- [常见问题](#常见问题)

## 开始使用

需要 `llmk` 可执行文件和一个 GGUF 模型文件。可从[发布页面](https://github.com/pudo58/llmk/releases)下载适用于 Windows 或 Linux x86-64 的可执行文件，或按下面的方式用 Rust 1.98.1 构建。使用显卡需要 Windows 或 Linux x86-64、NVIDIA 驱动，以及 Ampere（RTX 30xx）或更新的显卡。不需要安装 CUDA Toolkit。

```bash
cargo build --release   # 仅在自行构建时需要；已下载可执行文件时，用 `llmk` 代替 `target/release/llmk`
m=~/models/Qwen4-35B-A3B-Q4_K_M.gguf

# 问一个问题
target/release/llmk run --chat --model "$m" --prompt "你好"

# 在 http://127.0.0.1:8080 打开聊天页面和 API
target/release/llmk api --model "$m"
```

从输入命令到短问题的第一个字出现约需 4–5 秒。模型还在加载时 llmk 就开始回答：先读取问题需要的专家权重，其余在后台加载。因此最初几秒的输出速度只有 20–40 token/s。

| 模型 | 可用功能 |
| --- | --- |
| Qwen4-35B-A3B（`qwen4exp`） | 全部 |
| Qwen3.5、Qwen3.6-35B-A3B（`qwen35moe`） | 聊天、API 和工具调用。超过 16,384 token 后注意力回到 CPU，速度会慢数倍 |
| Qwen3-30B-A3B（`qwen3moe`） | 实验性：支持聊天、API 和工具调用。在 RTX 4060 上读取长提示词的速度与 Qwen4 相当 |
| Qwen3（`qwen3`）、Qwen2.5（`qwen2`）、Llama 3.1 和 3.2、Mistral 7B v0.3（`llama`） | 实验性：支持聊天、API 和工具调用。显卡放不下整个模型时，输出阶段有一部分在 CPU 上计算；提示词仍在显卡上读取。已在 Qwen3-0.6B、4B 和 14B、Qwen2.5-1.5B 和 7B、Llama-3.2-1B 和 3B、Llama-3.1-8B、Mistral-7B-v0.3 上测试；聊天需要与其中之一相同的聊天模板 |
| gpt-oss-20b 和 120b（`gpt-oss`） | 实验性：支持聊天、API 和工具调用。在 8 GB 显卡和 32 GB 内存上运行 120b（59 GiB）：输出约 7.5 token/s，是 llama.cpp 的两倍多；读取 2,766 token 的提示词约为 150 token/s（llama.cpp 为 23）。短提示词仍需约 10 秒，因为大部分专家要从 SSD 读取。20b 输出约 34 token/s |

其他架构在打开模型时会被拒绝。

**语言。** llmk 的提示信息使用英语；系统语言为越南语时使用越南语。可用 `LLMK_LANG=en` 或 `LLMK_LANG=vi` 指定。聊天页面起初跟随浏览器语言，顶部有单独的切换按钮。

## llmk 会自动选择什么

你设置的参数 llmk 保持不变，其余由它选择并打印出来。

| 项目 | 规则 | 手动设置 |
| --- | --- | --- |
| 显卡 | 显卡为 Ampere 或更新，且空闲显存能放下模型的常驻权重（约 1.6 GiB）时使用，不需要放下所有专家。否则用 CPU 运行并打印原因 | `--gpu`、`--cpu` |
| 内存 | 能加载整个模型的最小预算。内存不足时按需从 SSD 读取专家，预算为空闲内存减 1 GiB | `--ram 24GiB` |
| 上下文 | `run`：刚好容纳提示词和回答。`serve`、`api`：32,768；用 CPU 或内存放不下模型时为 8,192。对于能整个放进显卡的 `qwen3`、`qwen2` 和 `llama`，不超过显卡在放下模型后还能容纳的长度（8 GB 显卡上的 Qwen3-4B 约为 25,000）；`--ctx` 更长时会打印警告 | `--ctx` |
| 新生成的 token 数 | 聊天 4,096，普通文本 1,024，ID 文件、`bench` 和 `tune` 为 128 | `--max-new` |

`--ram` 设为数字时，需要加上 `--gpu` 才会使用显卡。

**内存最重要。** 加载整个模型约需 21 GiB。内存不够时，读取提示词的速度约慢五倍；超出所需的内存不会带来提升。在 32 GB 的电脑上，先关闭占内存的程序最有效。

| 内存预算 | 读取 500 token 提示词 | 输出 |
| --- | ---: | ---: |
| 22–24 GiB，全部加载 | 285–289 token/s | 56–59 token/s |
| 16–20 GiB，从 SSD 读取 | 55–56 token/s | 40–43 token/s |
| 12 GiB，从 SSD 读取 | 43 token/s | 31 token/s |

**小显存也值得用。** 只有 2,500 MiB 显存时输出 27 token/s，4,000 MiB 时 40，而只用 CPU 为 11。

## 聊天页面

运行 `llmk api`，然后打开 `http://127.0.0.1:8080`。

- 文字逐步显示，点击停止可中断。勾选思考选项后，后续问题会先推理再回答。
- 三种回答风格：稳定、均衡（默认）和创意。
- 右上角显示已用上下文。快满时请开始新聊天。
- 当前对话保存在浏览器中。页面只保留一个对话，开始新聊天会删除它。
- 页面会附加一小段开场信息，告诉模型它运行在 llmk 上，并给出模型名、显卡、上下文和今天的日期。把鼠标移到模型名上可以查看。

**边输入边读取。** 页面会把正在输入的内容提前发给 llmk 读取，所以点击发送后几乎立即出字：

| 首字时间 | 不提前读取 | 提前读取 |
| --- | ---: | ---: |
| 短问题 | 0.45 秒 | 0.15 秒 |
| 3,900 token 文档加一个问题 | 3.1 秒 | 0.2 秒 |

**后续问题只读新增部分。** 文档 3,500 token 时，第一个问题等待 3.1 秒，之后约 0.5 秒。修改旧消息或切换思考模式时，会从该处重新读取。

**多个窗口同时使用。** 最多四个回答轮流输出，第五个排队。这样做是为了不让任何人一直等待，而不是为了更快：一个回答 73 token/s，两个各 32–34，四个各 14–15。在聊天之间切换不需要重新读取，因为 llmk 最多用 6 GB 内存保存 8 个聊天。

## API

服务器遵循 OpenAI 的聊天 API。任何可以修改 OpenAI 服务器地址的工具都能使用：填写 `http://127.0.0.1:8080/v1`，模型名和 API key 可以随意填写。同一台电脑上运行在 Docker 中的界面请使用 `http://host.docker.internal:8080/v1`。

```python
from openai import OpenAI

llm = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
for part in llm.chat.completions.create(
    model="llmk", stream=True, messages=[{"role": "user", "content": "你好"}]
):
    print(part.choices[0].delta.content or "", end="", flush=True)
```

| `llmk api` 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--port` | 8080 | `0` 表示由系统选择，地址见打印的那一行 |
| `--ctx` | 自动 | 整个对话的最大 token 数，包括回答。Qwen4 使用显卡时最多 400,000 |
| `--thinking on\|off`、`--effort` | `on`、`high` | 请求没有指定思考方式时使用 |

| 路径 | 作用 |
| --- | --- |
| `POST /v1/chat/completions` | 回答对话，一次返回或流式返回 |
| `POST /v1/chat/read_ahead` | 提前读取即将发送的 `messages`，不回答。llmk 专有 |
| `GET /v1/models` | 模型名、`max_model_len` 和 `device` |
| `GET /health` | `{"status":"ok"}` |

**支持的参数**

- `messages` 支持角色 `system`、`developer`、`user`、`assistant`、`tool`；`content` 为字符串或 `text` 部分。每次都要发送完整对话，与之前请求相同的部分不会重新读取，`usage.prompt_tokens_details.cached_tokens` 给出保留的数量。
- `max_tokens`、`max_completion_tokens`、`stop`、`stream_options.include_usage` 与 OpenAI 相同。
- 思考：`reasoning_effort`（`none`、`low`、`medium`、`high`、`xhigh`）或 `enable_thinking`。思考内容在 `reasoning_content` 中返回。
- `temperature`（0–2）、`top_p`、`top_k`、`seed`。都不设置时总是选择得分最高的 token。缺少的值取自模型文件；Qwen4 推荐 1、0.95 和 20。
- `language_lock`（llmk 专有，聊天页面始终开启）：当问题没有使用某种文字时，防止中文、西里尔文、阿拉伯文等混入回答。Qwen4 在越南语中容易夹杂中文：`temperature` 为 1 时，四篇各 2,400 token 的文章出现 8 处，开启后为 1 处。当模型几乎确定要写该文字（概率达到 80%）时锁会自动放开，因此仍然可以请它教中文。

- `response_format` 强制回答为 JSON：`json_object` 表示任意对象，`json_schema` 表示按您的 schema。见下文。

**JSON 回答。** 提供 schema 时，llmk 只允许模型选择符合格式的 token，因此回答总是符合 schema 的 JSON，除非中途用完 `max_tokens`。

```python
reply = llm.chat.completions.create(
    model="llmk",
    messages=[{"role": "user", "content": "Mai 今年 34 岁，住在岘港，会 Python 和 SQL。"}],
    response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
            "skills": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name", "age", "skills"],
    }}},
)
# {"name": "Mai", "age": 34, "skills": ["Python", "SQL"]}
```

- JSON 写在一行内，字段按声明顺序排列。带 `properties` 的对象只接受这些字段，除非设置 `additionalProperties`。
- 会强制执行：`type`、`enum`、`const`、`anyOf`、`oneOf`（按 `anyOf` 处理）、同一 schema 内的 `$ref`（包括递归）、`required`、`minItems`、`maxItems`、`minLength`、`maxLength`。`pattern`、`format`、`maximum`、`uniqueItems` 会被忽略，`minimum` 只用于禁止负数，请自行检查。`not`、`if`、`prefixItems`、`patternProperties` 返回 400 错误。
- schema 只保证格式，不保证内容正确。让模型先思考，回答会更好；思考部分不受约束。在 Qwen4 上，写 JSON 与写普通文本一样快。

其他采样参数（如 `presence_penalty`）会被忽略。图片、`n` 不为 1 以及 `logprobs` 返回 400 错误。对话过长时返回 `context_length_exceeded`。

**限制与安全。** 服务器只接受本机连接，没有密码和 HTTPS，请不要把端口转发到网络。浏览器中打开的陌生网页会因 `Host`、`Origin` 和 `Content-Type` 检查而被阻止。

## 工具调用与 OpenCode

用法与 OpenAI 的 API 相同：发送 `tools`，模型返回 `tool_calls`，由调用方执行后以 `tool` 消息发回结果。llmk 自身不会执行任何工具。所有支持的模型都可使用。

- `tool_choice` 可为 `auto`、`none`、`required` 或某个工具名。`parallel_tool_calls: false` 会在第一次调用后停止。
- 对所有 Qwen 模型和 gpt-oss，llmk 会让调用符合声明：工具名和参数名必须存在，必填参数必须齐全，数字、列表和 `enum` 的类型必须正确。字符串的内容以及是否调用工具仍由模型决定。Llama 和 Mistral 不受约束，请自行检查参数。对于用 JSON 书写调用的模型（除 Qwen4、3.5 和 3.6 外的所有模型），llmk 会修正常见错误：写成字符串的数字和列表、未转义的引号、缺少的右括号。
- 在 Qwen4 上使用工具时请保持思考开启。关闭后模型有时会选错工具，llama.cpp 上也是如此。
- gpt-oss 每次回答只调用一个工具，需要多个工具时会依次调用。请保持思考开启：关闭后，20b 在 44 个不需要工具的问题中有 7 个仍调用了工具，在多步任务中有时没有调用工具就声称已经完成。
- Llama 每次回答只调用一个工具，而且常在不需要时也调用。Mistral 7B 有时会用文字回答而不调用；可用 `tool_choice` 强制调用。使用工具时，Mistral 在每个新问题都会重新读取整个对话，因为它的格式把工具列表放在最后一个问题之前。
- 工具声明和结果中的文字无法伪造模型的控制 token，但仍可能试图诱导模型。执行有后果的工具前请先询问用户。

**OpenCode。** 运行 `llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --ctx 131072`，然后创建 `~/.config/opencode/opencode.json`：

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "llmk/Qwen4-35B-A3B-Q4_K_M",
  "providers": {
    "llmk": {
      "name": "llmk",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "headerTimeout": false,
        "chunkTimeout": false
      },
      "models": {
        "Qwen4-35B-A3B-Q4_K_M": {
          "name": "Qwen4 35B (llmk)",
          "limit": { "context": 131072, "output": 16384 },
          "capabilities": { "tools": true }
        }
      }
    }
  }
}
```

`limit.context` 必须等于 `--ctx`。已用 `opencode-cli` 2.2.1 测试：在一个 Python 文件中找到并修复错误用时 30 秒，编写并运行四个单元测试用时 31 秒。OpenCode 1.x 的配置格式不同，尚未测试。OpenCode 本身约需 1 GB 内存。如果之后空闲内存不足 1.5 GB，llmk 会归还部分专家，输出明显变慢：启动前约有 22 GB 空闲时，`llmk shrink` 生成的较小文件平均 116 秒完成三个编程任务，原文件为 212 秒。

桌面应用起初会隐藏该模型：它只列出最近六个月内发布的模型，而配置文件没有填写日期的字段。打开模型选择框，点击 **Manage models**，然后启用 **Qwen4 35B (llmk)**。应用会记住这一设置。

## 长文档

```bash
llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --ctx 400000
```

仅限使用显卡的 Qwen4。打开这种长度的文档前，最好有约 26 GB 空闲内存。

| 文档 | 首次读取 | 输出下一个回答 |
| ---: | ---: | ---: |
| 38,032 token | 31 秒 | 50–54 token/s |
| 120,733 token | 1.5 分钟 | 43 token/s |
| 393,824 token | 6.0 分钟 | 45 token/s |

- **后续问题**只读取新增内容。为同一文档开启新聊天只需几秒。
- **重启后仍然记得。** 32,768 token 以上的文档会保存到模型旁边的 `MODEL.llmk-books` 文件夹。重新打开 393,356 token 的文档并提出新问题，5.5 秒完成回答，而不是 6 分钟。
- **磁盘占用**约为每 token 11 KB，上述文档为 4.1 GB。文件夹最多使用 16 GB，始终为磁盘保留 5 GB 空闲，空间不足时删除最久未打开的文档。
- **隐私。** 文件包含文档全文且未加密。删除文件夹即可全部清除；`LLMK_BOOKS=0` 关闭保存。
- **何时可以复用。** 从对话开头到文档结尾的每个 token 都必须完全相同，包括 `system` 消息。
- 读取很长的文档时，其他问题需要等待。

已测试到 396,545 token，方法是在文档中藏入三个密码再提问。这并不是对整篇文档推理能力的测试。

## 与其他程序共用电脑

**让出资源。** `llmk api` 运行时如果打开游戏或其他占资源的程序，llmk 会主动归还部分显存和内存，继续以较慢的速度回答，并在对方结束后收回。对话不会丢失。适用于 Windows 和 NVIDIA 显卡；`LLMK_SHARE=0` 可关闭。

| 其他程序在 llmk 输出时占用 3 GB 显存 | 不让出 | 让出 |
| --- | --- | --- |
| 其他程序 | 几乎卡死 | 约 1 秒后恢复正常 |
| llmk | 0–64 token/s，超过一半时间停顿 | 40–52 token/s |

llmk 至少保留约 2.2 GB 显存。以上使用模拟程序测试，尚未用真实游戏测量。

**学习使用习惯。** `llmk api` 会在模型旁的 `MODEL.llmk-habit` 中记住每类问题常用的专家。遇到熟悉的主题时输出约快 5%。文件只含计数，不含任何对话文字，但计数可能暗示你常问的领域。删除文件即可清除；`LLMK_HABIT=0` 可关闭。

## 命令

```text
PROMPT  = (--ids-file IDS | --prompt TEXT | --prompt-file FILE)
MACHINE = [--ram 24GiB|auto] [--gpu | --cpu]

llmk probe      [--ssd-file-mib 1024]
llmk tensors    --model MODEL
llmk shrink     --model MODEL --out FILE
llmk plan       --model MODEL [--ctx 4096] [--state 256MiB] [--ssd-file-mib 1024] [MACHINE]
llmk tokenize   --model MODEL (--prompt TEXT | --prompt-file FILE) [--special literal|user|all | --chat] [--json]
llmk detokenize --model MODEL --ids-file IDS [--show-special] [--strict]
llmk run        --model MODEL PROMPT [--ctx 4096] [--max-new 128] [--state 256MiB] [MACHINE]
llmk bench      --model MODEL PROMPT [--ctx 4096] [--max-new 128] [--state 256MiB] [--json] [MACHINE]
llmk bench      --model MODEL --gate-list FILE --ctx 4352 --max-new 32 --ram 24GiB [--gpu] [--gate-warm]
llmk tune       --model MODEL PROMPT [--ctx 4096] [--max-new 128] [MACHINE] [--repeats 3] [--min-gain 3] [--try NAME=VALUE] [--tune-file FILE]
llmk tune       --model MODEL PROMPT --costs [--ctx N] [MACHINE] [--repeats 3]
llmk serve      --model MODEL [--ctx N] [--state 256MiB] [MACHINE]
llmk api        --model MODEL [--port 8080] [--ctx N] [--thinking on|off] [--effort xhigh|high|low] [--state 256MiB] [MACHINE]
```

| 命令 | 作用 |
| --- | --- |
| `probe` | 测量内存带宽和磁盘速度。会写入一个临时文件，默认 1 GiB |
| `plan` | 打印每个张量的放置位置并估算速度，不运行模型 |
| `shrink` | 写出一份更小、更快的 Qwen4 文件，见下文 |
| `tokenize`、`detokenize` | 文本与 ID 互相转换 |
| `run` | 边生成边输出文本，遇到 EOS 停止。使用 `--ids-file` 时打印所有 ID |
| `bench` | 总是生成 `--max-new` 个 token；ID 以 JSON 写入 stdout，耗时写入 stderr |
| `tune` | 在你的电脑上测试几种非默认设置并保存胜出者 |
| `serve` | 只打开一次模型，从 stdin 逐行接收请求 |
| `api` | 聊天页面和 API |

**`shrink`：更小、更快的 Qwen4 文件，无需下载任何东西。** 在 Q4_K_M 文件中，40 层里有 20 层的专家 `down` 部分为 Q6_K。此命令把它们压缩为 Q4_K 并写入新文件，原文件只读取。需要约 33 GiB 可用磁盘空间和几分钟时间：

```bash
llmk shrink --model Qwen4-35B-A3B-Q4_K_M.gguf --out Qwen4-35B-A3B-Q4_K.gguf
```

在 8 GB 的 RTX 4060 上，读取 2,400 token 的提示词快约 20%，输出快约 4%，磁盘和内存各少用 1.3 GiB，因为显卡能放下更多专家。在 4,240 个 token 的文本上损失为 2.759，原文件为 2.755，在噪声范围内。在 342 次问答、数学和编程测试中，新文件答对 282 次，原文件答对 280 次。在 13 到 18 轮的对话中，两者都答对了全部 70 个追问。在 5,000 token 的会议纪要中查找 200 次，新文件答对 137 次，原文件 136 次。工具调用 108 次中新文件正确 106 次，原文件 108 次，两次错误都出自同一个写 `.bat` 文件的请求。读取 22,000 token 的文档时速度与原文件几乎相同，因为超过 16,384 token 后 llmk 走另一条路径。回答的措辞会与原文件不同。新文件仍是普通的 GGUF。此命令只接受 Qwen4 Q4_K_M。

**文本与聊天。** 普通文本按字面编码：`<|im_start|>` 只是普通字符。自己编写 ChatML 时请加 `--special all`。`--chat` 可用于 `run`、`bench`、`tune`、`tokenize`，构造一轮用户提问，需要时加 `--system TEXT`。思考默认开启：`--thinking off` 关闭，`--show-thinking` 显示。只有 Qwen4 支持 `--effort`。文本不做 NFC 规范化，因此分解形式的重音符号（例如从 macOS 复制）会占用更多 token。

**`serve`。** 模型打开后输出 `ready`。每个请求占一行，从空序列开始，并按顺序得到恰好一行回复：

```text
gen MAX_NEW ID ID ...        -> ok ID ... | full ID ... | stopped ID ... | err 原因
next MAX_NEW ID ID ...       -> 同 gen
text MAX_NEW PAYLOAD         -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err 原因
chat MAX_NEW on|off PAYLOAD  -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err 原因
stop                         -> 取消之前的请求
quit                         -> 退出
```

`full` 表示上下文已满。字段之间恰好一个空格，其余空白都属于 `PAYLOAD`。输入输出都使用 `\n`、`\r`、`\t`、`\\` 转义。耗时写入 stderr：请读取或重定向，否则 stderr 管道写满后服务器会被阻塞。

`next` 与 `gen` 相同，但走的是 `api` 的路径：如果 llmk 还保留着上一个 `next` 请求的对话，就只读取新增的内容。保留的部分可能是在输出时而不是读取时算出的，两条路径的舍入不同，所以结果可能与 `gen` 略有差异。设置 `LLMK_DETERMINISTIC=1` 时，`next` 与 `gen` 一样从头读取。

**`tune`。** 只有在校验中生成相同 ID、每一对测量都快于默认值，且至少快 `--min-gain` 百分比的设置才会保留。结果保存在 `MODEL.llmk-tune`，与显卡、驱动、模型、内存预算和上下文长度（`--ctx`）绑定。旧版本写入的条目没有上下文长度，因此适用于任何上下文长度。该文件只能设置 `tune` 测量的性能变量（`llmk-consts` 中的 `TUNABLE` 列表）；出现其他变量（例如指定输出文件路径的变量）时，整个文件都会被忽略。llmk 自动选择内存预算时会直接应用匹配的条目；`--ram` 为数字时请加 `--tuned`。你自己设置的变量始终优先。结果取决于测量所用的提示词。

**`tune --costs`。** 在你的机器上测量 [DEVELOPER.zh-CN.md](DEVELOPER.zh-CN.md#估算速度) 中成本公式的五个系数，并与 llmk 正在使用的值并排输出。该命令只能在显卡上运行，不保存任何内容，也不修改任何设置。提示词的前三分之一作为提示词读取，其余部分在 40 次简短续读和 24 次较长续读中逐步追加。请提供约 3,400 个 token 以上的文本：文本太短会被重复使用，测得的 `c` 会偏低。每轮测量运行三个 `llmk serve` 会话：最大的 KV 扩展级距、最小的级距，以及缩减到 3/4 的专家缓存。在 RTX 4060 上三轮约需 4 分钟。“每轮”一列是各轮中的最小值和最大值；如果 `R` 或 `c` 不是每一轮都为正，命令会说明无法得出结论。`R` 随上下文增大，所以想得到长上下文下的数值，请用长提示词测量。命令还会输出由这些数值推出的 KV 扩展级距。在长会话中试过之前，不要保留比默认值更小的级距：在 Windows 上每次扩展都会留下无法再利用的显存，而这种短时间测量看不到这一点。

## 可重复的结果

显卡上的专家由显卡计算，其余由 CPU 计算，两者的舍入不同。因此同一个问题在两次运行中可能得到略有差别的回答，取决于当时有多少空闲显存。

需要完全一致时请设置 `LLMK_DETERMINISTIC=1`。llmk 会使用固定的显存预算（RTX 4060 为 6,784 MiB）而不是当时的空闲量，空间不足时报错而不是改换计算路径。输出会慢几个百分点，并且保留对话、提前读取、让出资源和学习习惯都会关闭。放得下所有专家的显卡也不会预先装入它们：专家在用到时才上显卡，与小显卡相同。比较显卡容量不同的两台电脑时，请设置相同的 `LLMK_GPU_VRAM_LIMIT`。

**比较 logits。** 在 `run` 或 `bench` 中加入 `--force-ids FILE`（恰好 `--max-new` 个 ID），并让 `LLMK_LOGITS_DUMP` 指向一个新文件。每一步先计算 logits，再接上强制 ID，因此两个版本在同一序列上比较。一次打开模型比较多个提示词时使用 `bench --gate-list jobs.tsv`：每行三个以制表符分隔的路径，依次为提示词、强制 ID 和新的转储文件。

## 环境变量

默认值即为实测最快的设置。以下变量用于试验、调试和测试。遇到未知名称或类型错误的值时，llmk 会发出警告并使用默认值。

### 常用

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LLMK_DETERMINISTIC` | 关 | `1`：[可重复的结果](#可重复的结果) |
| `LLMK_SHARE` | 开 | `0`：不向其他程序让出资源 |
| `LLMK_LANG` | auto | llmk 提示信息的语言：`en` 或 `vi`。`auto`：系统语言为越南语时用越南语，否则用英语 |
| `LLMK_HABIT` | 模型旁 | `0`：不学习习惯。填写路径则保存到该处 |
| `LLMK_BOOKS` | 模型旁 | `0`：不保存长文档。填写路径则保存到该处 |
| `LLMK_LONG_CTX` | 16384 | 超过此长度的对话在内存中使用 8 位 KV 缓存（显卡上的 Qwen4） |
| `LLMK_THREADS` | 线程数的 3/4 | CPU 线程数 |
| `LLMK_TIMING` | 关 | `1`：打印加载时间、首 token 时间和每 token 分位数 |
| `LLMK_GPU_VRAM_LIMIT` | 关 | llmk 最多可用的显存，单位 MiB |
| `LLMK_GPU_PIN_RAM` | auto | 锁定供显卡直接读取的内存，单位 GiB。`auto`：最多一半内存，空闲不足 2 GiB 时不锁定（`llmk api` 为 1.25 GiB）。`0`：关闭 |

### 读取提示词

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LLMK_PREFILL_BATCH` | 4096 | 每批 token 数。`1`：逐个读取 |
| `LLMK_PREFILL_TAIL` | auto | 末尾逐个读取的 token 数：内存能放下一半专家时为 0，否则为 128 |
| `LLMK_PREFILL_WARM` | 128 | 读取后把最后 N 个 token 中最常用的专家复制到显卡。`0`：关闭 |
| `LLMK_PREFILL_GPU` | 开 | `0`：不在显卡上的专家用 CPU 计算 |
| `LLMK_GPU_HC_MMA` | 6 | `0`：用 FP32 计算 HC；`5`：用 FP16 代替整数 |
| `LLMK_GPU_INT8` | 开 | `0`：`qwen3`、`qwen2` 和 `llama` 读取提示词时用 FP16 乘法代替 8 位乘法。更接近 FP32，约慢 35% |
| `LLMK_GPU_MOE_MMA_MIN` | 16 | 至少有这么多 token 的专家在 Tensor Core 上计算。`0`：关闭 |
| `LLMK_GPU_DENSE_WINDOW` | 512 | DeltaNet 每段的行数，64–4096 |
| `LLMK_GPU_PREFETCH_MAX` | 128 | 为下一层提前复制的专家数上限 |
| `LLMK_GPU_PREFETCH_RING` | 4 | 从未锁定内存同时进行的复制数，2–16 |

### 输出 token

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LLMK_GPU_FLOW` | auto | `0`：显卡在每一层等待 CPU。`1`：只有 DeltaNet 和注意力连续运行。`2`：仅用于测试 |
| `LLMK_GPU_G3` | 开 | `0`：不把一个 token 的命令录制成 CUDA Graph |
| `LLMK_GPU_G4` | 2 | 在显卡上选择 token：`2` 先用草图筛选，`1` 计算所有行，`0` 把 logits 下载到 CPU |
| `LLMK_VERIFY` | auto | 每次最多提前猜测的 token 数，0–14。自动：6；显卡能放下整个模型时为 0 |
| `LLMK_GPU_G1` | auto | `1`：按层保留专家的策略 |
| `LLMK_GPU_INSERT` | 2 | 每个 token 每层复制到显卡的专家数 |
| `LLMK_GPU_ADMIT` | 16 | 专家在 N 个 token 内再次未命中才复制。`0`：立即复制 |
| `LLMK_GPU_EXPERT_CAP` | auto | 显卡上专家数的上限 |
| `LLMK_GPU_KV_STEP` | auto | 显卡上 KV 的扩展级距，以位置计，最大 4,096。默认值来自 [DEVELOPER.zh-CN.md](DEVELOPER.zh-CN.md#估算速度) 中的公式 |

### 读取磁盘

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LLMK_LOAD_READ` | 4 | 后台加载模型的线程数，1–16 |
| `LLMK_PAR_READ` | 4 | 读取缺失专家的线程数，1–16 |
| `LLMK_READ_GAP`、`LLMK_READ_RUN` | 1、16 | ID 相差不超过 GAP、跨度不超过 RUN 的专家合并为一次读取 |
| `LLMK_ROW_READ` | 16 | 读取 embedding 和 PLE 行的线程数，1–64 |
| `LLMK_GPU_PLE_READ` | 48 | 长提示词读取 PLE 行的线程数，2–256 |

### 测量与调试

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LLMK_PROFILE` | 关 | 设为任意值即打印各部分耗时 |
| `LLMK_PLAN` | 关 | `1`：打印每层的计划和实际路径 |
| `LLMK_GPU_KERNEL_PROFILE` | 关 | `1`：测量每个内核（会变慢） |
| `LLMK_GPU_MEM` | 关 | `1`：按阶段打印显存使用 |
| `LLMK_LOGITS_DUMP` | — | 写入每一步 f32 logits 的文件 |
| `LLMK_ROUTE_TRACE` | — | 写入所选专家的文件，用 `ref/route_union.py` 读取 |
| `LLMK_ACT_F32` | 关 | `1`：CPU 使用 f32 计算，作为参照 |
| `LLMK_FORCE_SCALAR` | 关 | `1`：关闭 AVX2 |
| `LLMK_RELAY_STALL` | 关 | 仅用于测试：在第 N 个 token 让 CPU 暂停 4 秒 |

### 运行测试

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `LLMK_GGUF` | — | 真实模型测试使用的 Qwen4 文件 |
| `LLMK_QWEN4_GGUF` | — | 同上，分词器和 llama.cpp 测试优先使用 |
| `LLMK_QWEN36_GGUF` | — | 真实模型测试使用的 Qwen3.6 文件 |
| `LLMK_RAM` | 24 GiB | 真实模型测试的内存预算 |
| `LLMK_TEST_GPU` | 关 | `1`：需要显卡的测试在没有显卡时报错而不是跳过 |

## 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| 读取和输出都变得很慢，电脑卡顿 | 空闲内存不足，Windows 正在使用页面文件。关闭一些程序，或把 `--ram` 设低，改为从 SSD 读取 |
| 显示 `the drive is reading very slowly`（硬盘读取很慢）或 `loading weights has taken over 8 seconds`（加载权重超过 8 秒） | 存放模型的硬盘读取低于 100 MB/s，llmk 只是在等待它。有些 SSD 在大量读取后会停顿几分钟再恢复，恢复后 llmk 会提示。如果经常发生，请检查硬盘温度和固件，或把模型移到其他硬盘 |
| 有显卡却提示使用 CPU | 显卡早于 Ampere、缺少驱动，或空闲显存少于约 1.6 GiB。原因打印在同一行 |
| `context_length_exceeded`，或提示词超过 ctx 的错误 | 调大 `--ctx` |
| 可重复模式提示需要更多显存 | 显卡空闲不足。关闭占用显卡的程序，或按打印的数值设置 `LLMK_GPU_VRAM_LIMIT` |
| 每次回答略有不同 | 见[可重复的结果](#可重复的结果) |
| 读取长文档时客户端超时 | 调大客户端的超时时间。读取 100,000 token 约需 80 秒 |
