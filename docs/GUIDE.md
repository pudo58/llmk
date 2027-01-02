# Using llmk

**English** · [Tiếng Việt](GUIDE.vi.md) · [简体中文](GUIDE.zh-CN.md)

llmk runs a 35B MoE model that is larger than your RAM on a single 8 GB card. This page is for users: opening a model, chatting, calling the API, reading long documents, and the settings. To work on the code, read [DEVELOPER.md](DEVELOPER.md).

All numbers here were measured on an RTX 4060 8 GB, i5-13400F, 32 GB RAM and Windows 11 with `Qwen4-35B-A3B-Q4_K_M.gguf`.

- [Getting started](#getting-started)
- [What llmk chooses for your machine](#what-llmk-chooses-for-your-machine)
- [Chat page](#chat-page)
- [API](#api)
- [Tool calls and OpenCode](#tool-calls-and-opencode)
- [Long documents](#long-documents)
- [Sharing the machine with other apps](#sharing-the-machine-with-other-apps)
- [Commands](#commands)
- [Repeatable results](#repeatable-results)
- [Environment variables](#environment-variables)
- [Troubleshooting](#troubleshooting)

## Getting started

You need the `llmk` binary and a GGUF model file. Download the binary for Windows or Linux x86-64 from the [releases page](https://github.com/pudo58/llmk/releases), or build it with Rust 1.98.1 as below. To use the card you need Windows or Linux x86-64, an NVIDIA driver, and an Ampere (RTX 30xx) or newer GPU. The CUDA toolkit is not required.

```bash
cargo build --release   # only when building; with a downloaded binary use `llmk` in place of `target/release/llmk`
m=~/models/Qwen4-35B-A3B-Q4_K_M.gguf

# Ask one question
target/release/llmk run --chat --model "$m" --prompt "Hello"

# Open the chat page and API at http://127.0.0.1:8080
target/release/llmk api --model "$m"
```

A short question gets its first word 4–5 seconds after you launch the command. llmk starts answering while the model is still loading: the experts your question needs are read first and the rest follows in the background. For the first few seconds it therefore writes at only 20–40 tokens/s.

| Model | What works |
| --- | --- |
| Qwen4-35B-A3B (`qwen4exp`) | Everything |
| Qwen3.5, Qwen3.6-35B-A3B (`qwen35moe`) | Chat, API and tool calls. Past 16,384 tokens attention moves to the CPU and becomes several times slower |
| Qwen3-30B-A3B (`qwen3moe`) | Experimental: chat, API and tool calls. Long prompts read about as fast as Qwen4 on an RTX 4060 |
| Qwen3 (`qwen3`), Qwen2.5 (`qwen2`), Llama 3.1 and 3.2, Mistral 7B v0.3 (`llama`) | Experimental: chat, API and tool calls. When the card cannot hold the whole model, part of it runs on the CPU while writing; prompts are still read on the card. Checked on Qwen3-0.6B, 4B and 14B, Qwen2.5-1.5B and 7B, Llama-3.2-1B and 3B, Llama-3.1-8B and Mistral-7B-v0.3; chat needs the template of one of these |
| gpt-oss-20b and 120b (`gpt-oss`) | Experimental: chat, API and tool calls. Runs the 120b (59 GiB) on an 8 GB card and 32 GB of RAM: writes about 7.5 tokens/s, more than twice llama.cpp, and reads a 2,766-token prompt at about 150 tokens/s (llama.cpp 23). Short prompts still take about 10 seconds, because most experts have to come from the SSD. The 20b writes about 34 tokens/s |

Any other architecture is rejected when the model is opened.

**Language.** llmk prints its messages in English, or in Vietnamese when the system language is Vietnamese. Set `LLMK_LANG=en` or `LLMK_LANG=vi` to choose. The chat page starts in the browser's language and has its own switch at the top.

## What llmk chooses for your machine

llmk keeps every flag you set, chooses the rest, and prints its choices.

| Setting | Rule | Set it yourself |
| --- | --- | --- |
| Card | Used when the GPU is Ampere or newer and free VRAM holds the model's resident weights (about 1.6 GiB). It does not need to hold every expert. Otherwise llmk runs on the CPU and prints why | `--gpu`, `--cpu` |
| RAM | The smallest budget that loads the whole model. If RAM is short, experts are read from the SSD on demand, with a budget of free RAM minus 1 GiB | `--ram 24GiB` |
| Context | `run`: just enough for the prompt and the answer. `serve`, `api`: 32,768, or 8,192 on the CPU or when the model does not fit in RAM. For `qwen3`, `qwen2` and `llama` that fit on the card, at most what fits next to the model (about 25,000 for Qwen3-4B on 8 GB); a longer `--ctx` prints a warning | `--ctx` |
| New tokens | Chat 4,096, plain text 1,024, id files, `bench` and `tune` 128 | `--max-new` |

If you set `--ram` to a number, add `--gpu` to use the card.

**RAM matters most.** Loading the whole model takes about 21 GiB. Without it, reading a prompt is about five times slower. Extra RAM beyond that does not help. On a 32 GB machine, closing heavy apps first is the best thing you can do.

| RAM budget | Reading a 500-token prompt | Writing |
| --- | ---: | ---: |
| 22–24 GiB, fully loaded | 285–289 tokens/s | 56–59 tokens/s |
| 16–20 GiB, reading from SSD | 55–56 tokens/s | 40–43 tokens/s |
| 12 GiB, reading from SSD | 43 tokens/s | 31 tokens/s |

**A small card is still worth using.** With only 2,500 MiB of VRAM llmk writes 27 tokens/s, with 4,000 MiB 40, against 11 on the CPU alone.

## Chat page

Run `llmk api` and open `http://127.0.0.1:8080`.

- Text appears as it is written; press Stop to interrupt. The thinking checkbox turns on reasoning for the next questions.
- Three answer styles: Stable, Balanced (default) and Creative.
- The top right corner shows how much of the context is used. When it is nearly full, start a new chat.
- The open conversation is kept in your browser. The page holds one conversation; a new chat deletes it.
- The page adds a short opening message that tells the model it runs on llmk, with the model name, card, context and today's date. Hover over the model name to read it.

**It reads while you type.** The page sends what you have typed so far, so the answer starts almost at once when you press Send:

| Time to first word | Without | With |
| --- | ---: | ---: |
| Short question | 0.45 s | 0.15 s |
| 3,900-token document plus a question | 3.1 s | 0.2 s |

**Follow-up questions only read the new part.** With a 3,500-token document the first question waits 3.1 seconds and later ones about 0.5. Editing an old message or switching the thinking mode re-reads from that point.

**Several windows at once.** Up to four answers are written in turns; a fifth waits. This keeps everyone moving, it does not add speed: one answer runs at 73 tokens/s, two at 32–34 each, four at 14–15 each. Switching between chats does not re-read them, because llmk keeps up to 8 chats in 6 GB of RAM.

## API

The server follows OpenAI's chat API. Any tool that lets you change the OpenAI server address works: use `http://127.0.0.1:8080/v1`, with any model name and any API key. An interface running in Docker on the same machine uses `http://host.docker.internal:8080/v1`.

```python
from openai import OpenAI

llm = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
for part in llm.chat.completions.create(
    model="llmk", stream=True, messages=[{"role": "user", "content": "Hello"}]
):
    print(part.choices[0].delta.content or "", end="", flush=True)
```

| `llmk api` flag | Default | Meaning |
| --- | --- | --- |
| `--port` | 8080 | `0` lets the system choose; read the address from the printed line |
| `--ctx` | chosen for you | Longest conversation in tokens, answer included. Qwen4 on a card accepts up to 400,000 |
| `--thinking on\|off`, `--effort` | `on`, `high` | Used when a request says nothing about thinking |

| Path | What it does |
| --- | --- |
| `POST /v1/chat/completions` | Answers a conversation, whole or streamed |
| `POST /v1/chat/read_ahead` | Reads the `messages` of an upcoming request without answering. llmk only |
| `GET /v1/models` | Model name, `max_model_len` and `device` |
| `GET /health` | `{"status":"ok"}` |

**Supported parameters**

- `messages` with roles `system`, `developer`, `user`, `assistant` and `tool`; `content` is a string or `text` parts. Send the whole conversation each time. The part shared with an earlier request is not read again, and `usage.prompt_tokens_details.cached_tokens` tells you how much was kept.
- `max_tokens`, `max_completion_tokens`, `stop` and `stream_options.include_usage` work as in OpenAI's API.
- Thinking: `reasoning_effort` (`none`, `low`, `medium`, `high`, `xhigh`) or `enable_thinking`. The reasoning is returned in `reasoning_content`.
- `temperature` (0–2), `top_p`, `top_k`, `seed`. With none of them set, llmk always takes the highest-scoring token. Values you leave out come from the model file; Qwen4 recommends 1, 0.95 and 20.
- `language_lock` (llmk only, always on in the chat page) stops Chinese, Cyrillic, Arabic and other scripts from slipping into an answer when the question does not use them. Qwen4 tends to mix Chinese into Vietnamese: four texts of 2,400 tokens at `temperature` 1 had 8 such places, 1 with the lock. When the model is almost certain about such a character (80% or more), the lock opens, so asking for Chinese lessons still works.

- `response_format` forces the answer to be JSON: `json_object` for any object, `json_schema` for your own schema. See below.

**JSON answers.** With a schema, llmk only lets the model pick tokens that fit, so the answer is always JSON that follows the schema, unless `max_tokens` runs out halfway.

```python
reply = llm.chat.completions.create(
    model="llmk",
    messages=[{"role": "user", "content": "Mai is 34, lives in Da Nang and knows Python and SQL."}],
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

- The JSON is written on one line, with fields in the order you declare them. An object with `properties` only accepts those fields unless you set `additionalProperties`.
- Enforced: `type`, `enum`, `const`, `anyOf`, `oneOf` (treated as `anyOf`), `$ref` inside the same schema including recursion, `required`, `minItems`, `maxItems`, `minLength`, `maxLength`. `pattern`, `format`, `maximum` and `uniqueItems` are ignored, and `minimum` is only used to forbid negative numbers, so check these yourself. `not`, `if`, `prefixItems` and `patternProperties` return error 400.
- The schema guarantees the form, not that the content is right. Answers are better when the model may think first; thinking is not constrained. On Qwen4, JSON is written as fast as ordinary text.

Other sampling parameters such as `presence_penalty` are ignored. Images, `n` other than 1 and `logprobs` return error 400. A conversation that is too long returns `context_length_exceeded`.

**Limits and safety.** The server only accepts connections from this machine and has no password or HTTPS, so do not forward the port to a network. Unknown web pages open in your browser are blocked by checks on `Host`, `Origin` and `Content-Type`.

## Tool calls and OpenCode

Tools work as in OpenAI's API: send `tools`, the model returns `tool_calls`, you run them and send the results back as `tool` messages. llmk never runs a tool itself. Works with every supported model.

- `tool_choice` accepts `auto`, `none`, `required` or a tool name. `parallel_tool_calls: false` stops after the first call.
- With every Qwen model and gpt-oss, llmk makes calls follow the declaration: tool and parameter names must exist, required parameters must be present, and numbers, lists and `enum` values must have the right type. The model still decides what goes in strings, and whether to call a tool at all. Llama and Mistral are not constrained, so check their arguments yourself. For the models that write calls as JSON (all but Qwen4, 3.5 and 3.6) it repairs common slips: numbers and lists written as strings, unescaped quotes, missing closing brackets.
- Leave thinking on when using tools with Qwen4. With it off, the model sometimes picks the wrong tool; llama.cpp shows the same.
- gpt-oss makes one call per answer and works through several tools one after another. Keep its thinking on: with it off, the 20b called a tool for 7 of 44 questions that needed none, and in multi-step tasks it sometimes says the work is done without having called the tool.
- Llama makes one call per answer, and often calls a tool when none is needed. Mistral 7B sometimes answers with text instead of a call; `tool_choice` forces one. With tools, Mistral rereads the whole conversation at every new question, because its format puts the tool list right before the last one.
- Text in tool definitions and results cannot fake the model's control tokens, but it can still try to persuade the model. Ask the user before running any tool with consequences.

**OpenCode.** Run `llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --ctx 131072`, then create `~/.config/opencode/opencode.json`:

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

`limit.context` must equal `--ctx`. Tested with `opencode-cli` 2.2.1: it found and fixed a bug in a Python file in 30 seconds, and wrote and ran four unit tests in 31. OpenCode 1.x uses a different config format and has not been tried. OpenCode itself needs about 1 GB of RAM. If that leaves less than 1.5 GB free, llmk hands experts back and writes much more slowly: with about 22 GB free before starting, the smaller file made by `llmk shrink` finished three coding tasks in 116 seconds on average, the original in 212.

The desktop app hides the model at first: it only lists models released in the last six months, and the config file has no field for the date. Open the model selector, choose **Manage models** and turn on **Qwen4 35B (llmk)**. The app remembers this.

## Long documents

```bash
llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --ctx 400000
```

Qwen4 on a card only. Have about 26 GB of RAM free before opening a document of this size.

| Document | First read | Writing the next answer |
| ---: | ---: | ---: |
| 38,032 tokens | 31 seconds | 50–54 tokens/s |
| 120,733 tokens | 1.5 minutes | 43 tokens/s |
| 393,824 tokens | 6.0 minutes | 45 tokens/s |

- **Follow-up questions** read only the new text. A new chat about the same document takes a few seconds.
- **It remembers after a restart.** Documents of 32,768 tokens or more are saved to the `MODEL.llmk-books` folder next to the model. Reopening a 393,356-token document and asking something new took 5.5 seconds instead of 6 minutes.
- **Disk use** is about 11 KB per token, 4.1 GB for that document. The folder uses at most 16 GB, always leaves 5 GB free on the disk, and drops the documents you have not opened for longest.
- **Privacy.** The files contain the full document and are not encrypted. Delete the folder to delete everything; `LLMK_BOOKS=0` turns saving off.
- **When it can be reused.** Every token from the start of the conversation to the end of the document must be identical, including the `system` message.
- Other questions wait while a very long document is being read.

Tested up to 396,545 tokens by hiding three passwords in a document and asking for them. That is not a test of reasoning over the whole document.

## Sharing the machine with other apps

**Giving memory back.** If you open a game or another heavy app while `llmk api` is running, llmk returns some VRAM and RAM, keeps answering more slowly, and takes the memory back when the other app is done. Conversations are not lost. This works on Windows with NVIDIA cards; `LLMK_SHARE=0` turns it off.

| Another app takes 3 GB of VRAM while llmk writes | Not sharing | Sharing |
| --- | --- | --- |
| The other app | nearly frozen | normal after about 1 second |
| llmk | 0–64 tokens/s, stalled more than half the time | 40–52 tokens/s |

llmk keeps at least about 2.2 GB of VRAM. This was tested with a program that simulates another app, not with a real game.

**Learning your habits.** `llmk api` remembers which experts each kind of question uses, in `MODEL.llmk-habit` next to the model. On a familiar topic it writes about 5% faster. The file holds only counts, never any text, but the counts can hint at the topics you ask about. Delete the file to forget everything; `LLMK_HABIT=0` turns it off.

## Commands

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

| Command | What it does |
| --- | --- |
| `probe` | Measures RAM bandwidth and disk speed. Writes a temporary file, 1 GiB by default |
| `plan` | Prints where each tensor goes and estimates speed without running the model |
| `shrink` | Writes a smaller, faster copy of a Qwen4 file, see below |
| `tokenize`, `detokenize` | Turn text into ids and back |
| `run` | Generates text as it goes and stops at EOS. With `--ids-file` it prints every id |
| `bench` | Always generates `--max-new` tokens; ids as JSON on stdout, timings on stderr |
| `tune` | Measures a few non-default settings on your machine and saves the winner |
| `serve` | Opens the model once and takes one request per line on stdin |
| `api` | Chat page and API |

**`shrink`: a smaller, faster Qwen4 file with nothing to download.** In a Q4_K_M file, 20 of the 40 layers keep the `down` part of their experts in Q6_K. This command packs them to Q4_K and writes a new file; the original is only read. It needs about 33 GiB of free disk and a few minutes:

```bash
llmk shrink --model Qwen4-35B-A3B-Q4_K_M.gguf --out Qwen4-35B-A3B-Q4_K.gguf
```

On an 8 GB RTX 4060 the smaller file reads a 2,400-token prompt about 20% faster, writes about 4% faster, and takes 1.3 GiB less disk and RAM, because the card holds more experts. Loss on 4,240 tokens of text is 2.759 against 2.755, within noise. Over 342 question, math and coding runs the smaller file got 282 right and the original 280. In conversations of 13 to 18 turns both answered all 70 follow-up questions. On 200 look-ups in 5,000-token meeting minutes it got 137 right against 136. On tool calls it got 106 of 108 against 108; both misses were the same request to write a `.bat` file. A 22,000-token document reads at nearly the same speed as with the original, because llmk takes another path past 16,384 tokens. Answers will be worded differently from the original file's. The new file is still an ordinary GGUF. The command only accepts Qwen4 Q4_K_M.

**Text and chat.** Plain text is encoded literally: `<|im_start|>` is ordinary characters. If you write ChatML yourself, add `--special all`. `--chat` with `run`, `bench`, `tune` or `tokenize` builds one user turn; add `--system TEXT` if you need it. Thinking is on by default: `--thinking off` disables it and `--show-thinking` shows it. Only Qwen4 accepts `--effort`. Text is not NFC-normalized, so decomposed accents (for example copied from macOS) use more tokens.

**`serve`.** Prints `ready` once the model is open. Each request is one line, starts from an empty sequence, and gets exactly one line back, in order:

```text
gen MAX_NEW ID ID ...        -> ok ID ... | full ID ... | stopped ID ... | err REASON
next MAX_NEW ID ID ...       -> same as gen
text MAX_NEW PAYLOAD         -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err REASON
chat MAX_NEW on|off PAYLOAD  -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err REASON
stop                         -> cancels earlier requests
quit                         -> exits
```

`full` means the context filled up. Fields are separated by exactly one space; all other spaces belong to `PAYLOAD`. Both directions use `\n`, `\r`, `\t` and `\\`. Timings go to stderr: read or redirect it, because a full stderr pipe blocks the server.

`next` works like `gen`, but takes the path `api` uses: when llmk still holds the conversation of the previous `next` request, it reads only what is new. The kept part may have been computed while writing instead of while reading, and the two paths round differently, so the result can differ slightly from `gen`. With `LLMK_DETERMINISTIC=1`, `next` reads everything again, like `gen`.

**`tune`.** Keeps a setting only if it produces the same ids in a check run, beats the default in every measured pair, and is faster by at least `--min-gain` percent. The result is saved to `MODEL.llmk-tune`, tied to the card, driver, model, RAM budget and context size (`--ctx`). Entries written by older versions carry no context size, so they apply to every context size. The file may only set the performance variables `tune` measures (the `TUNABLE` list in `llmk-consts`); any other variable, such as one naming a file to write, makes llmk ignore the whole file. When llmk picks the RAM budget itself, a matching entry is applied automatically; with a numeric `--ram`, add `--tuned`. Variables you set yourself always win. Results depend on the prompt you measured with.

**`tune --costs`.** Measures on your machine the five coefficients of the cost formulas in [DEVELOPER.md](DEVELOPER.md#estimating-speed) and prints them next to the values llmk uses. It only runs on the card, saves nothing and changes no setting. The first third of the prompt is read as the prompt; the rest is appended bit by bit over 40 short turns and 24 longer ones. Give it a text of about 3,400 tokens or more: a shorter text repeats, and `c` then reads low. Each measurement round runs three `llmk serve` sessions: the largest KV growth step, the smallest, and an expert cache cut to 3/4. Three rounds take about 4 minutes on an RTX 4060. The "per round" column is the smallest and largest value across rounds; when `R` or `c` is not positive in every round, the command says that it cannot conclude. `R` grows with the context, so measure with a long prompt to get the number for long contexts. The command also prints the KV growth step these numbers lead to. Do not keep a step smaller than the default before trying it on a long session: on Windows every growth leaves VRAM that is not reused, and this short measurement does not see that.

## Repeatable results

Experts held on the card are computed on the card and the others on the CPU, and the two round differently. The same question can therefore get a slightly different answer from one run to the next, depending on how much VRAM happens to be free.

Set `LLMK_DETERMINISTIC=1` when you need identical results. llmk then uses a fixed VRAM budget (6,784 MiB on an RTX 4060) instead of what is free at the time, and reports an error rather than switching to another computation path when space runs out. Writing is a few percent slower, and keeping conversations, reading ahead, sharing the machine and learning habits are all off. A card large enough for every expert does not preload them either: experts go to the card as they are used, as on a small card. To compare two machines with different cards, set the same `LLMK_GPU_VRAM_LIMIT`.

**Comparing logits.** Add `--force-ids FILE` (exactly `--max-new` ids) to `run` or `bench` and point `LLMK_LOGITS_DUMP` at a new file. Each step computes logits and then appends the forced id, so two builds are compared on the same sequence. For many prompts in one session use `bench --gate-list jobs.tsv`: three tab-separated paths per line, for the prompt, the forced ids and a new dump file.

## Environment variables

The defaults are the fastest settings measured. The variables below are for experiments, debugging and tests. llmk warns about unknown names and values of the wrong type, then uses the default.

### Commonly used

| Variable | Default | Effect |
| --- | --- | --- |
| `LLMK_DETERMINISTIC` | off | `1`: [repeatable results](#repeatable-results) |
| `LLMK_SHARE` | on | `0`: do not give memory back to other apps |
| `LLMK_LANG` | auto | Language of llmk's messages: `en` or `vi`. `auto`: Vietnamese when the system language is Vietnamese, English otherwise |
| `LLMK_HABIT` | next to the model | `0`: do not learn habits. A path: store the file there |
| `LLMK_BOOKS` | next to the model | `0`: do not save long documents. A path: store them there |
| `LLMK_LONG_CTX` | 16384 | Conversations longer than this keep an 8-bit KV cache in RAM (Qwen4 on a card) |
| `LLMK_THREADS` | 3/4 of the threads | CPU threads |
| `LLMK_TIMING` | off | `1`: print load time, time to first token and per-token percentiles |
| `LLMK_GPU_VRAM_LIMIT` | off | Most VRAM llmk may use, in MiB |
| `LLMK_GPU_PIN_RAM` | auto | RAM pinned for direct reads by the card, in GiB. `auto`: up to half of RAM, none when less than 2 GiB is free (1.25 GiB for `llmk api`). `0`: off |

### Reading prompts

| Variable | Default | Effect |
| --- | --- | --- |
| `LLMK_PREFILL_BATCH` | 4096 | Tokens per batch. `1`: read token by token |
| `LLMK_PREFILL_TAIL` | auto | Last tokens read one by one: 0 when RAM holds half the experts, otherwise 128 |
| `LLMK_PREFILL_WARM` | 128 | After reading, copy the experts used most in the last N tokens to the card. `0`: off |
| `LLMK_PREFILL_GPU` | on | `0`: compute experts that are not on the card with the CPU |
| `LLMK_GPU_HC_MMA` | 6 | `0`: compute HC in FP32; `5`: in FP16 instead of integers |
| `LLMK_GPU_INT8` | on | `0`: `qwen3`, `qwen2` and `llama` read prompts with FP16 products instead of 8-bit ones. Closer to FP32, about 35% slower |
| `LLMK_GPU_MOE_MMA_MIN` | 16 | Experts with at least this many tokens run on Tensor Cores. `0`: off |
| `LLMK_GPU_DENSE_WINDOW` | 512 | Rows per chunk for DeltaNet, 64–4096 |
| `LLMK_GPU_PREFETCH_MAX` | 128 | Most experts copied ahead for the next layer |
| `LLMK_GPU_PREFETCH_RING` | 4 | Copies in flight from unpinned RAM, 2–16 |

### Writing tokens

| Variable | Default | Effect |
| --- | --- | --- |
| `LLMK_GPU_FLOW` | auto | `0`: the card waits for the CPU at every layer. `1`: only DeltaNet and attention run without waiting. `2`: for tests only |
| `LLMK_GPU_G3` | on | `0`: do not record a token's launches into CUDA Graphs |
| `LLMK_GPU_G4` | 2 | Token choice on the card: `2` filters with a sketch, `1` scores every row, `0` downloads the logits |
| `LLMK_VERIFY` | auto | Tokens guessed ahead per pass, 0–14. Auto: 6, or 0 when the card holds the whole model |
| `LLMK_GPU_G1` | auto | `1`: per-layer policy for keeping experts |
| `LLMK_GPU_INSERT` | 2 | Experts copied to the card per layer and token |
| `LLMK_GPU_ADMIT` | 16 | An expert is copied only after a second miss within N tokens. `0`: copy at once |
| `LLMK_GPU_EXPERT_CAP` | auto | Most experts held on the card |
| `LLMK_GPU_KV_STEP` | auto | Growth step of the KV cache on the card, in positions, at most 4,096. The default comes from the formula in [DEVELOPER.md](DEVELOPER.md#estimating-speed) |

### Reading from disk

| Variable | Default | Effect |
| --- | --- | --- |
| `LLMK_LOAD_READ` | 4 | Threads that load the model in the background, 1–16 |
| `LLMK_PAR_READ` | 4 | Threads that read missing experts, 1–16 |
| `LLMK_READ_GAP`, `LLMK_READ_RUN` | 1, 16 | Merge experts whose ids are at most GAP apart, spanning at most RUN, into one read |
| `LLMK_ROW_READ` | 16 | Threads that read embedding and PLE rows, 1–64 |
| `LLMK_GPU_PLE_READ` | 48 | Threads that read PLE rows for long prompts, 2–256 |

### Measuring and debugging

| Variable | Default | Effect |
| --- | --- | --- |
| `LLMK_PROFILE` | off | Any value: print the time of each part |
| `LLMK_PLAN` | off | `1`: print the plan of each layer and the paths taken |
| `LLMK_GPU_KERNEL_PROFILE` | off | `1`: time each kernel (slows llmk down) |
| `LLMK_GPU_MEM` | off | `1`: print VRAM use by phase |
| `LLMK_LOGITS_DUMP` | — | File that receives the f32 logits of every step |
| `LLMK_ROUTE_TRACE` | — | File that receives the chosen experts; read it with `ref/route_union.py` |
| `LLMK_ACT_F32` | off | `1`: compute in f32 on the CPU, used as a reference |
| `LLMK_FORCE_SCALAR` | off | `1`: disable AVX2 |
| `LLMK_RELAY_STALL` | off | Tests only: pause the CPU for 4 seconds at token N |

### Running tests

| Variable | Default | Effect |
| --- | --- | --- |
| `LLMK_GGUF` | — | Qwen4 file for tests on the real model |
| `LLMK_QWEN4_GGUF` | — | Same, preferred by the tokenizer and llama.cpp tests |
| `LLMK_QWEN36_GGUF` | — | Qwen3.6 file for tests on the real model |
| `LLMK_RAM` | 24 GiB | RAM budget for tests on the real model |
| `LLMK_TEST_GPU` | off | `1`: tests that need a card fail instead of skipping |

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Reading and writing become very slow and the machine lags | Free RAM ran out and Windows is paging to disk. Close some apps, or set a lower `--ram` to read from the SSD |
| Prints `the drive is reading very slowly` or `loading weights has taken over 8 seconds` | The drive holding the model reads below 100 MB/s and llmk is only waiting for it. Some SSDs stall for a few minutes after heavy reading and then recover; llmk says so when the drive is fast again. If it happens often, check the drive's temperature and firmware, or move the model to another drive |
| llmk says it runs on the CPU although you have a card | The card is older than Ampere, the driver is missing, or less than about 1.6 GiB of VRAM is free. The reason is printed on the same line |
| `context_length_exceeded`, or an error that the prompt is longer than ctx | Raise `--ctx` |
| Repeatable mode reports that it needs more VRAM | The card does not have enough free. Close apps that use it, or set `LLMK_GPU_VRAM_LIMIT` to the value it prints |
| Answers differ slightly from run to run | See [Repeatable results](#repeatable-results) |
| A client gives up while a long document is being read | Raise its timeout. Reading 100,000 tokens takes about 80 seconds |
