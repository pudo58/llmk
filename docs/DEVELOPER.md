# llmk for developers

**English** · [Tiếng Việt](DEVELOPER.vi.md) · [简体中文](DEVELOPER.zh-CN.md)

How llmk works inside, what you must preserve when you change it, how to check a change, and what has already been tried without success. To use llmk, read [GUIDE.md](GUIDE.md).

- [Where to start reading](#where-to-start-reading)
- [Architecture](#architecture)
- [Models](#models)
- [Reading a prompt](#reading-a-prompt)
- [Writing a token](#writing-a-token)
- [Conversations, long documents and sharing](#conversations-long-documents-and-sharing)
- [What to preserve](#what-to-preserve)
- [Checking a change](#checking-a-change)
- [Measuring speed](#measuring-speed)
- [Adding a model](#adding-a-model)
- [Tokenizer and chat](#tokenizer-and-chat)
- [Estimating speed](#estimating-speed)
- [Measurements](#measurements)
- [Tried and dropped](#tried-and-dropped)
- [Open work](#open-work)
- [Origins and old documents](#origins-and-old-documents)

Unless noted, numbers come from an RTX 4060 8 GB, i5-13400F, 32 GB DDR4-2666 and Windows 11 with `Qwen4-35B-A3B-Q4_K_M.gguf`. `docs_4000` is a prompt of 4,000 tokens of ordinary text.

## Where to start reading

| To change | Read first |
| --- | --- |
| Commands and flags | `llmk-cli/src/args.rs`, `main.rs` |
| API and chat page | `llmk-cli/src/api.rs`, `api/answer.rs`, `api/page/` |
| Batched prompt reading | `llmk-decoder/src/exp/forward/chunk.rs`, then `chunk_layer.rs` |
| One written token | `llmk-decoder/src/exp/forward/step.rs`, `relay.rs` |
| A few follow-up tokens, forced text | `llmk-decoder/src/decoder/known.rs`, `exp/forward/lot.rs` |
| Which experts live on the card | `llmk-decoder/src/exp/copy_plan/`, `gpu/rt/cache.rs` |
| GPU kernels | `llmk-decoder/src/gpu/gen_*.py`, `gpu/drv/` |
| Whether a tensor lives in RAM, VRAM or on SSD | `llmk-core/src/plan/` |
| Language of messages (Vietnamese or English), and the macros that write both | `llmk-env/src/lang.rs` |
| Reading the model file | `llmk-core/src/gguf/`, `session/`, `cache/` |

The code rules enforced by CI are in [CLAUDE.md](../CLAUDE.md) (in Vietnamese). Run `python -X utf8 ref/check.py` before you call a change done.

## Architecture

Seven crates, nothing from crates.io:

| Crate | Role |
| --- | --- |
| `llmk-env` | The only place that reads `LLMK_*` variables |
| `llmk-consts` | Every module-level constant and the names of the 106 kernels |
| `llmk-core` | GGUF, planner, RAM cache, disk reads, `Session`, bandwidth probe |
| `llmk-tok` | Tokenizer and chat |
| `llmk-cpu` | Quantized GEMV, thread pool |
| `llmk-decoder` | Model graph, generation loop, CUDA backend with embedded PTX |
| `llmk-cli` | The `llmk` command, API and chat page |

**Opening a model** (`decoder.rs`)

1. Read the GGUF. `ModelSpec` identifies the architecture before tensors are classified.
2. The planner places every tensor. If all experts fit in RAM they are all loaded (Preload). Otherwise llmk keeps some in an LRU cache and reads the SSD on demand. If even the resident part does not fit, the model is refused.
3. `ExpModel::load` checks shapes and picks the path of each layer (`exp/plan.rs`).
4. A background thread starts loading experts, the card receives the resident weights, and RAM is pinned. llmk can answer from this point on.

**Who owns what**

- `GreedyDecoder` owns the card runtime, the model, the running sequence and the shelf of parked sequences. Field order matters: CUDA resources must be dropped before the RAM they point to.
- `Session` owns the GGUF index, the plan, the expert cache in RAM and the embedding row cache.
- `gpu::rt::Runtime` owns the `Device`, the expert cache on the card and the DeltaNet state. A process has one decoder on the card, and only card 0 is used.
- `exp/copy_plan/` only decides which experts are copied; `ffn` and `forward` handle slots, DMA and order.

**Fast opening.** `LazyExperts` reserves a place for every expert before its bytes arrive; whoever needs an expert waits for exactly that one. `ExpertLoad` serves urgent reads (someone is waiting) before background ones. Four reader threads reach the SSD's limit of 3.3–3.5 GB/s; one thread gets about 1. With free RAM of at least 2.5 times the bytes to read, reads go through the page cache, otherwise unbuffered in large runs. On Windows, small unbuffered reads are very slow while the file is mapped, so experts someone is waiting for always use the page cache.

## Models

**Qwen4-35B-A3B** (`qwen4exp`): 40 layers, hidden size 2,048, vocabulary 248,320. The residual has 4 streams (HC). 30 layers are DeltaNet; layers 3, 7, …, 39 are attention. Every layer has a MoE that picks 8 of 256 experts plus one shared expert. The n-gram PLE table is used only in layer 1.

Order within a layer: PLE if present → HC → DeltaNet or attention → combine → HC → MoE → combine. After the last layer come the output HC and the LM head.

Details that are easy to get wrong:

- **HC.** RMSNorm per stream. `down` yields 256 + 4 numbers, all scaled by 1/4; the last 4 are the inject values. SiLU applies only to the first 256. `up` goes through a sigmoid, multiplies the normalized `x`, and the 4 streams are summed and scaled by 1/4. Combine: `R[s] += y · 2 · sigmoid(inject[s])`.
- **DeltaNet.** 16 q/k heads, 32 v heads, `d` = 128. Causal conv → SiLU → L2 for q and k; v is not normalized. The z gate skips the conv. v head `h` uses q/k head `h % 16`. `S *= exp(g)`, then `S += k · (v − S·k) · beta`; read S after the update and divide by √d. L2 is `1/√(sum + eps)`; RMSNorm uses the mean.
- **Attention.** 16 q heads, 2 k/v heads, size 256. `attn_q` interleaves q and gate per head. RMSNorm q and k before RoPE, and RoPE covers only the first 64 dimensions. Multiply by the sigmoid of the gate before the output projection.
- **Indexer.** Up to 2,048 positions everything is visible. Beyond that each token sees the 512 best blocks of 4 positions plus the unfinished tail. A block key is the mean of raw keys → RMSNorm → RoPE at the block's first position. Ties go to the smaller id.
- **MoE.** f32 softmax, ties to the smaller id, the 8 weights renormalized and summed by rank. The CPU adds experts and then the shared one; the card adds shared and on-card experts and then the CPU's part. The two paths are therefore not bit-identical.
- **PLE.** Hashes the token n-gram; once an EOS is met, all older tokens count as EOS.
- **MTP.** Layer `blk.40` is skipped when opening.

**Qwen3.5/3.6** (`qwen35moe`) runs through the same code as HC with one stream and no mixing, without PLE or indexer, and with a SiLU gate in DeltaNet. Its dense Q8_0 weights stay Q8_0 on the card. Attention sees every position, on the card up to 16,384.

**Qwen3 MoE** (`qwen3moe`) also has one stream. Every layer is full attention without an output gate (32 q heads, 4 k/v heads, `d` = 128), and the MoE has no shared expert (`FfnWeights::shared` is empty). `attn_full.ptx` does attention on the card, for prompts (`attn/full.rs`) and single tokens (`attn/step.rs`): one block takes 4 tokens × 8 heads, each warp keeps a running softmax over its own runs of 16 positions, and `full_merge` joins them. Scores and values are multiplied in FP16 and summed in FP32. On a 1,347-token prompt the logits differ from FP32 by 0.07 rms, against 0.23 for the CPU's Q8_K rounding. Splitting Q and K into high and low halves made the kernel more exact but did not lower the KL. If the card has no room, `attn/host_batch.rs` runs the softmax on the CPU.

For prompts, `moe_route_128` (`route_plain.ptx`) picks 8 of 128 experts on the card, with the same softmax and tie rule as `moe_route_b`; experts are then copied ahead as for Qwen4. This is the `CardRows` schedule: a layer the card refuses falls back to picking on the CPU, then to one token at a time. The first layer of a batch allocates K/V for all 48 layers. Allocating them layer by layer let experts fill the card first, and Windows then moved VRAM to RAM without an error: the last three layers took 1.1 s each instead of 21 ms.

**gpt-oss** (`gpt-oss`) also has a single stream. Every projection has a bias, and each attention head has a sink: a virtual position that only takes some of the softmax mass. Even layers see only the last 128 positions. RoPE is stretched the YaRN way, with sin and cos multiplied by 1.3466. The MoE picks 4 of 128 (or 32) experts and has its own SwiGLU: `min(g, 7) · sigmoid(1.702·g) · (clamp(u, ±7) + 1)`. MXFP4 weights are multiplied by 8-bit activations as in llama.cpp (`llmk-cpu/src/mxfp4.rs`). Attention, the router and the LM head run on the card. Experts that are already on the card are computed there too (`mxfp4.ptx`, FP32), while the CPU computes the ones in RAM and the rest are read from the SSD (`ffn/oss.rs`). Experts are large, so one expert is split between several reader threads. The card keeps the most used experts, ranked by a decaying frequency (`ffn/heat.rs`), and their copies in RAM give up their place. Prompts are read in batches: every expert passes through the card once per layer, and from 7 tokens up it is expanded to FP16 and multiplied with Tensor Cores. The hidden size, 2,880, is not a multiple of 256, so batched products pad columns with zeros up to 3,072.

**Dense models** (`qwen3`, `qwen2`, `llama`) have no router: `FfnWeights::router` is empty, and gate, up and down sit in `shared` with gain 1. For prompts (`Prefill::Dense`), `ffn_lot` runs all three in blocks of 512 tokens. These products and the attention projections use 8-bit integers (`proj_int.ptx`, `Gemm::Int8`): each row is cut into runs of 64 values with one scale per run, so an outlier only coarsens its own run. That runs at 54–63 TFLOPS against 27–29 for FP16 and moves logits by 0.04–0.06 rms, less than the CPU's own rounding. `LLMK_GPU_INT8=0` goes back to FP16. One token never waits for the CPU between layers. While writing, `plain_step.ptx` adds a block's output to the residual and normalizes it in one pass (same bits as `comb_rms`), q/k/v and gate/up lie side by side in VRAM so that `launch_joined` multiplies them in one launch, `span_prep` writes the new K/V straight to pinned RAM, and the RoPE table is uploaded once per token. Two `cuMemcpyDtoHAsync` calls per layer on the compute stream had cost about 15 µs a layer, because the card switched between its copy and compute engines. From 32 tokens up, attention uses `attn_wide.ptx`: one block holds 128 q rows of one k/v head, and its 4 warps share each run of 32 positions through shared memory, so K/V is read from the card once per 128 rows and nothing has to be merged. Shared memory is laid out in 16 × 16 cells; storing whole 256-byte rows made `ldmatrix` hit the same bank and cost a third of the speed. Fewer tokens use the `span_*` kernels of `attn_full.ptx`. Both take the head counts as parameters (up to 8 q heads per k/v head); `span64_*` and `wide64_part` are the same kernels for head width 64 (Llama-3.2-1B). Llama rotates neighbouring pairs of values and may have `rope_freqs.weight`; the K cache still stores pairs as `(i, i + head / 2)`. Qwen2.5 has no q/k norm but adds a bias to q, k and v; `span_prep` adds it before the rotation, from one row laid out like the projected q, k, v. Mistral is a `llama` file with a SentencePiece tokenizer (`Pre::Spm`, `encode/spm.rs`): no splitting, and the pair whose piece has the best score merges first. Without `output.weight`, the embedding table is also the LM head. With FP16 products, logits on the card are within 0.002 rms of FP32, against 0.07–0.16 for the CPU's rounding. K/V goes back to the host on a stream of its own into two pinned buffers (`drv/dense/kv_back.rs`), and the host collects a layer only after the next one has started, so the card never waits for the FP16 to f32 conversion. Qwen3 MoE copies on the compute stream instead: a second stream competes with expert uploads and made prompts 25% slower. K/V on the card is FP16, the form the kernel multiplies, so it gives the same bits as FP32 storage with half the memory (144 KiB per token for Qwen3-4B); Qwen3 MoE uses it too. The host copy stays FP32. Other head widths compute attention on the CPU.

**A dense model larger than the card** is split by part (`gpu/rt/guest.rs`, `LayerPlan` in `gpu/layout.rs`): attention of every layer goes on the card first, then FFNs until VRAM runs out. Attention comes first because its K/V grows with the context and the CPU would have to read all of it for every token. While writing, a part that is not on the card runs on the CPU through the usual fallback, since `resident_mat` does not find its weights. While reading a prompt, a missing part is copied into one of two guest cells (`drv/guest.rs`) and runs like any other: the card computes one layer while the next is copied on its own stream, so Llama-3.1-8B reads 4,442 tokens at 2,500–2,640 tokens/s with a VRAM limit of 2.6 to 5.6 GB, against 2,660 when it fits. Batches under 16 tokens stay on the CPU. When K/V or a temporary buffer needs room, `drop_part` sends the last FFN back to RAM, then the last attention; a batch never gives up the layer it is running. The host copy of K/V is always complete, so a part can move at any token boundary. The room kept free for reading would sit idle while writing, so `grow` frees the guest cells and the multiply workspace and moves one more FFN to the card at each token until 320 MiB are left; `shrink` sends exactly those back before the next batch. On an RTX 4060 this takes Qwen3-14B (9 GB) from 6.9 to 10.9 tokens/s after a short prompt and from 4.7 to 6.1 after 10,000 tokens; llama.cpp writes at most 10.5 and 4.9 there. `LLMK_DETERMINISTIC` turns it off, because an FFN rounds differently on the card and on the CPU.

## Reading a prompt

A whole batch (4,096 tokens; 8,192 or 12,288 when Qwen4 reads more than 8,192 tokens and VRAM allows) passes through one layer before moving to the next. For `qwen3moe`, `qwen3`, `qwen2` and `llama`, a remainder of up to 1,024 tokens joins the last batch, because a short batch costs almost as much as a full one; other models keep the split, since returning to an earlier turn needs a batch boundary. The code is in `exp/forward/`:

| File | Contents |
| --- | --- |
| `prefill.rs` | Entry point, residual for the batch, warming the cache at the end |
| `chunk.rs` | Runs the layers in order |
| `chunk_run.rs` | `ChunkRun`: scratch space and helpers shared by every step |
| `chunk_layer.rs` | `LayerRun`: one layer; PLE and the first DeltaNet pass |
| `chunk_attn.rs`, `chunk_block.rs` | Batched attention; the token-by-token path |
| `chunk_route.rs`, `chunk_ffn.rs` | Router; missing experts, combine, copying ahead |

**Start of a batch.** From 2,048 tokens, 48 threads read the PLE rows in the background while the card runs layer 0. Layer 1's PLE runs on the card in 4 parts, each as soon as its rows arrive.

**Within a layer**

1. **HC** for 256 tokens at a time, on Tensor Cores. Q4_K weights keep their 4-bit integers and activations become integers of up to 2^22, split into three 8-bit digits, so each stretch of 32 columns is summed exactly (`hc_int.ptx`). This is 2.3 times faster than the FP16 form and closer to FP32. Q6_K weights still use FP16, split into a high and a low part and multiplied as `hi·hi + lo·hi + hi·lo`.
2. **DeltaNet** in windows of 512 tokens: projection, conv, L2, the recurrent part, output projection.
3. **Attention.** Rows within the first 2,048 positions do not need the indexer, so they go to the card first while the CPU picks blocks for the rest.
4. **Router and shared expert** for the whole batch. The router runs on the card and treats every expert as missing.
5. **Experts.** Experts with fewer than 16 tokens run first and overwrite the token's row. Experts with 16 or more run as FP16 GEMM in groups of up to 3 and are added afterwards in a fixed order. The card computes one expert while the next is being copied.

**Copying ahead.** At the end of layer L a helper thread copies the experts of layers L+1 and L+2 into the card's cache, over the oldest experts but keeping those used at the end of the batch. The cache stops growing once it holds four layers, because free VRAM belongs to the temporary buffers of the batch: without this, Windows moved memory to RAM and one batch lost 2 seconds. Every batch does this if it has at least 1,024 tokens, a router that runs on the card (256/8, or 128/8 without a shared expert), all experts in RAM and room on the card for four layers of experts (1,024 slots for Qwen4). Otherwise up to 128 experts of the next layer are copied into a separate area.

**Batches under 1,024 tokens**, such as the new part after each tool call. A batch of 500 tokens already touches about 80% of the experts, so most of the time is copying: handled like a long batch, 740 tokens took longer than 1,200. Two things cut that:

- The CPU computes the cold experts (`ffn/cold_host.rs`) while the card copies and computes the rest. Experts with the fewest tokens go first, until the CPU has as many products to do as there are experts left to copy. The choice depends only on token counts, so the result does not depend on which experts are on the card. Activations are split into a coarse part and a remainder of 8 bits each, because the coarse part alone, which is what writing uses, fails the KL gate (95.5 steps over the limit). The second product finds the weights in cache, so it costs almost nothing.
- Experts of finished layers are evicted first (`keep_later`). Plain LRU threw out the experts of later layers just before their turn: a 500-token batch reused only 400 of the 2,750 experts on the card, now about 2,000.

**Follow-ups of 32 tokens or fewer** (`STEP_MAX`), such as the result of a short tool call, do not take the batch path above: a short batch costs almost as much as a long one and replaces the experts held on the card. These tokens go through relay lots of 7 (`FEW_LOT`, `decoder/known.rs`). This is the path that checks guessed tokens, without computing outputs: the card runs the whole lot while the CPU computes the missing experts. The result is bit-identical to feeding one token at a time as long as the experts on the card do not change (test `a_short_follow_up_reads_in_lots`). A lot costs about 10 ms plus 11 ms per token and pushes about 5 ms of expert copying into the next step, against 17.5 ms for a single step, so a remainder under 4 tokens (`FEW_LOT_MIN`) still goes one token at a time. Longer lots do not help, because every token brings its own missing experts: for 22–32 new tokens, reading took 0.50 s one token at a time, 0.41 with lots of 5, 0.38 with 7, 0.41 with 9, 0.43 with 11 and 0.77 with 15. Forced text in a tool call uses the same function: a 5-token piece went from 92 to 64 ms, not counting the roughly 5 ms pushed into the next step.

**End of the batch.** The card's cache shrinks to the size used for writing, then receives the experts used most in the last 128 tokens.

**Pinned RAM** is registered with CUDA so the card can read it directly. The driver stops at about 15 GiB on a 32 GB machine; the rest is copied through a buffer.

## Writing a token

A token runs through all layers in one go; the card does not stop between layers to wait for the CPU:

1. At the start, the KV cache grows in steps given by `drv::kv_step`: 2,048 positions for Qwen4 and 256 when the card has no expert cache of at least 1,024 slots (formula under [Estimating speed](#estimating-speed)). If VRAM is short, experts are evicted here and never in the middle of a token.
2. The host queues the commands of all 40 layers. The router runs on the card and writes its result to a mailbox in pinned RAM.
3. **Relay.** The card computes the shared expert and the experts it holds. Meanwhile a CPU thread computes the missing ones and answers through the mailbox, and the card adds them in.
4. **Tape** (`gpu/drv/tape.rs`). A sequence of commands runs one by one the first time, is recorded as a CUDA Graph the second time, and is replayed from then on if every argument matches byte for byte.
5. **Choosing the token on the card.** Every LM head row is scored roughly with a 2-bit sketch (129 MB instead of 417), then the rows that could still win are scored exactly. The bound is statistical, at 10 standard deviations; the largest deviation measured was 7.9 over 18 million scores of Qwen4 and 8.4 over 48 million scores of six dense models. `sketch.ptx` has 2,048 columns built in; `sketch_any.ptx` takes any multiple of 256 and works through 2,048 columns at a time, because static shared memory is limited to 48 KB per block.
6. At the end, KV rows are appended in RAM and llmk decides which missing experts to copy to the card.

The relay needs all experts in RAM and a 256/8 router. Without them the card waits for the CPU at every layer.

**Expert cache.** An 8 GB card holds about a quarter of the experts. A token uses 320, of which about 50 are missing on average. An expert is copied after its third miss within 16 tokens, at most 2 per layer and token. Over 24 answers: `ms per token = 10.9 + 0.063 × missing experts`.

**Guessing several tokens.** When the model is copying part of its context, llmk guesses up to 6 tokens from n-grams and checks them in one pass. It only guesses after a 16-token suffix match and 12 correct guesses in a row, because a wrong guess costs more than a normal step. On a mistake the state returns to the last correct token from checkpoints on the card.

**If the CPU stalls** for more than about a second, the card gives up. llmk returns to the last mark of the conversation, reads again only what came after it, and lets the relay rest. It comes back after 64 smooth tokens in a row, twice as many after each repeated stall (`relay/pause.rs`). With an 18,000-token document and a simulated 4-second stall, the answer resumed after 5.1 seconds instead of 27.4.

## Conversations, long documents and sharing

**Keeping conversations.** DeltaNet accumulates state, so it cannot be cut back to an arbitrary point. llmk keeps up to 4 marks per sequence, 66 MB each, and returns to the nearest one. The shelf (`decoder/shelf.rs`) holds up to 8 sequences in 6 GB; switching takes about 20 ms. Parallel answers are written in turns of 24 tokens.

**Long documents.** Past 16,384 tokens the KV cache moves to 8 bits in RAM (about 10.7 KB per token) and the card keeps only the 8,704 rows per layer that attention is looking at. While reading, the `pick_scan` kernel scores blocks with integers, so it matches the CPU bit for bit. Batches are larger (8,192 or 12,288 tokens) to spread the cost of copying experts. The extra error from 8 bits is on the same level as the default FP16 prefill. Documents of 32,768 tokens or more are written to disk in checksummed 4 MB blocks (`decoder/books.rs`). Reading 400,000 tokens in one minute is impossible on an RTX 4060: the multiplications alone need 77 seconds at the theoretical peak.

**Sharing the machine** (`decoder/share.rs`). Windows lets programs allocate more VRAM than exists and silently moves some of it to RAM. llmk reads performance counters every half second to see who is short, evicts its oldest experts between two tokens, and takes them back after 5 quiet seconds. When less than 1.5 GB of RAM is free it gives experts back to Windows until 2.25 GB is free, or 4 GB if less than 0.75 GB was left. Do not give more than needed.

**Giving RAM without rereading** (`decoder/share/ram.rs`, `gpu/rt/sole.rs`). The experts given back first are those the card already holds, hottest first, up to three quarters of its cache. The copy on the card becomes the only one: it is evicted after every other expert, and a batch uses it without asking for its bytes (`MissJob::solo`). Pinned RAM cannot be given back, so pins are released one region at a time from the last layers, and the rest stays pinned. If RAM runs short before anything is pinned, the experts given back are gathered in the last layers and the full layers are pinned right after. The amount given back stays the same until there is RAM to spare: experts that a long prompt reread are given back again once more than 256 MB has crept in. On Windows pages are given back with `MEM_RESET` followed by `VirtualUnlock`: `DiscardVirtualMemory` costs about 2 ms per call, and every run of experts is one call. Giving back 1 GiB takes 0.17–0.28 s and 3 GiB takes 0.52 s, down from 0.94–1.15 and 1.90 (RTX 4060, 2027-01-02). Three follow-up rounds (about 45, 140, 500 and 720 tokens) took this long, by free RAM before opening a 19 GB model:

| Free RAM | Before | After |
|---:|---:|---:|
| 19 GB | 36.7 s, gave RAM 11 times | 17.0 s, twice |
| 18 GB | 37.8 s, 7 times | 17.7 s, 3 times |
| 17 GB | 32.7 s for one round, free RAM fell to 0 | 6.3 s for one round, never below 2.1 GB |
| Enough | 13.7 s | 13.4 s |

With 2 GB left out for all 12 passages the KL gate gives 49.25 / 2.25 / 7 (allowed 60 / 4 / 8); with enough RAM logits do not change.

**Learning habits** (`exp/habit.rs`). The trace of a question is how often each expert was chosen. If a new question resembles an old note (cosine similarity, rarer experts weigh more), the experts of the old answer are copied first. In simulation, missing experts per token fell from 47.6 to 37.4.

**Repeatable runs** (`gpu/drv/mem/budget.rs`). Every "how much is free" question is answered from llmk's own ledger with a fixed budget, total VRAM minus 1.25 GiB.

## What to preserve

**Order on the card**

- Copying an expert must wait for kernels already queued; kernels that read an expert must wait for its copy. Any command that touches the stream must flush the tape first (`tape_flush`).
- Experts with few tokens overwrite first, experts with many tokens add afterwards. Swapping them loses the added part.
- The expert table does not change during a token.
- A copy from ordinary RAM may not have finished reading when the call returns: use `htod_bytes`.
- Small copies inside a batch go through the `host_copy` kernel, because the PCIe copy engine is a single queue and they would wait behind the experts.
- CUDA rejects a copy that spans two allocations, even when they are adjacent.

**Running out of VRAM**

- Retry only if the error happened before any launch. After that wrap it in `no_retry`, or the residual is added twice.
- On Windows `cuMemAlloc` still succeeds when VRAM is full and the new area ends up in RAM, 6–30 times slower. Make room before allocating.
- On Windows `cuMemGetInfo` reports what is left of the VRAM budget Windows gives the process, not the card's free VRAM. The budget shrinks when other applications use more VRAM, and a process over its budget has parts of its card memory moved to RAM with no error. `mem_info` therefore subtracts `WDDM_SPARE` (256 MiB).
- The driver keeps about 8.6 KB of VRAM for each command of a CUDA Graph, outside the allocation ledger, until the graph is destroyed. The tape keeps at most `GRAPH_OPS` commands and destroys the least recently replayed graphs first.
- `cuMemFree` waits for all DMA, and `cuMemGetInfo` blocks the host.

**State and rounding**

- Falling back is only valid while no state has been written. After that, report an error.
- If the CPU fails in the middle of a token it must still answer the mailbox, or the card waits forever; Windows resets the driver after 2 seconds.
- A check pass holds at most 15 tokens. From 16 it would use prefill's FP16 kernels and give different numbers.
- Changing only the order of additions changes the last digits. Platforms other than Windows compute `exp` and `ln` in f64, because glibc is off by 1 ulp for about 0.7% of values.

**Kernels.** Every `.ptx` file is written by a `gen_*.py` script next to it, named at the top of the file; edit the script and rerun it. CI empties the files, regenerates them and compares byte for byte. `gen_gemv.py` lists the kernels of `gemv.ptx`, whose text is in the `gemv_*.py` modules; two nearly identical kernels share one template (`ptx_text.py`). After changing `moe_route`, rerun `gen_route_n.py` as well. PTX must be ASCII, comments included. A new kernel takes the next index in `llmk_consts::decoder::gpu::kernel`. The target is `sm_80`, so an Ampere or newer card is required.

## Checking a change

```bash
python -X utf8 ref/check.py
```

It must print `ĐẠT` ("passed"). It needs a card, the Qwen4 model and about 24 GB of free RAM; stop any running `llmk` first.

| Group | What it checks | Time |
| --- | --- | ---: |
| `code` | formatting, code limits, messages in both languages, PTX matches its scripts, clippy, ARM build | 20 s |
| `unit` | `cargo test`, kernels on the card included | 45 s |
| `chat` | keeping, rewinding, saving and interleaving conversations on the real model | 3 min |
| `prompts` | 12 texts, 32 forced steps, logits identical byte for byte | 2 min |
| `loading` | the same while the model is still loading | 2 min |
| `configs` | 14 combinations of RAM, VRAM and pinning | 5 min |
| `kl` | deviation from FP32, runs only when named | 17 min |

Pick groups by name, as in `ref/check.py code unit`, and texts with `--only docs,rust`. Without a card, run `code` and say what was not checked. GitHub CI also covers only the parts that need no card.

**Results.** `trùng` means identical to the bit. `KHÁC` ("different") usually means a real bug: a wrong order of additions, reading an area before it is written, or the wrong kernel. The comparison is very sensitive: changing a factor of `2.0` to `2.0000002` is caught.

**Changing the last digits on purpose** requires the `kl` group. Four FP32 variants that differ only in the order of additions show how much noise is unavoidable, and a new build may not deviate more than that: at most 60 steps over the ceiling, 4 texts over the mean, 8 new top-token errors. **Do not relax these.** The current build already uses 54.5 / 3.0 / 7.0. Once it passes, store the new hashes with `--save --exe PASSING_BUILD` and record the KL numbers in the patch.

**Other machines.** Hashes are tied to the card and CPU. On a machine without hashes, compare with a build of `main`: `ref/check.py prompts configs --old llmk-main.exe`. The `kl` group is the same: the FP32 run depends on the card and CPU, so on another machine it reports that the FP32 run no longer matches the locked one. On 2 January 2027, on an RTX PRO 4000 Blackwell 24 GB with an EPYC 7443 (Linux, container with 24 GB of RAM), hashes were taken with `--save`; on the next run `prompts`, `loading` and `configs` all matched, and `unit` and `chat` passed. None of its hashes equals one from the RTX 4060.

**Not covered automatically:** Qwen3.6, dense models, CPU runs, routers other than 256/8, and the GPU on Linux. If you change shared code, compare these by hand. `ref/sub/make_sub.py` cuts small models for testing, and `ref/sub/make_qwen3.py` makes a random-weight `qwen3moe` model.

Tests that need the real model are `#[ignore]`, and the reason string names the variables to set. The forced-sequence test against llama.cpp needs `ref/fixtures/greedy_128_ids.txt`, which you create by following [ref/LLAMACPP_BASELINE.md](../ref/LLAMACPP_BASELINE.md).

## Measuring speed

- Interleave the two builds and report medians and ranges, not the best run. Two single runs can differ by a few percent.
- Use `docs_4000` for ordinary text. Repetitive prompts look better because they are easy to guess and miss fewer experts.
- Compare writing speed only when both sides produce the same tokens. Different text uses different experts.
- Check free RAM first. Low RAM once dragged writing down to 7–12 tokens/s.
- Do not compile while measuring, keep `LLMK_PROFILE` and `LLMK_GPU_KERNEL_PROFILE` off, and do not publish numbers from deterministic mode.

**Why greedy output can branch.** The CPU and the card round differently, by up to about 0.00016 in a logit. When an expert is computed in a different place the logits change, and where two tokens are nearly tied the answer takes another path. Another app holding 20 MiB of VRAM before the model opens is enough. For bit-exact comparisons use `LLMK_DETERMINISTIC=1`.

## Adding a model

1. Add the architecture to `llmk-core/src/spec.rs`. If tensors have unfamiliar names, extend the classification.
2. Write a config reader like `exp/config/qwen35.rs` that checks every shape.
3. Map tensor names in `exp/weights.rs`.
4. Add the tokenizer type and chat template to `llmk-tok`.
5. Write kernels only for new operations, and as new kernels: do not edit ones another model uses.

**Constraints.** Every layer is a MoE with a gated shared expert, 1–8 experts are chosen, the card holds at most 256 experts and 64 layers, and there is a separate `output.weight`.

**The fast path needs** a router that picks 8 of 256; gate, up and down in Q4_K or Q6_K; and the DeltaNet and attention sizes listed above. A 128/8 router without a shared expert is picked on the card for prompts only. Other routers still run on the card, but the CPU picks the experts and several tokens are not guessed at once. The relayed check of guessed tokens also needs the shared expert in the same types as the layer's experts (`FfnWeights::one_type`); otherwise the ordinary batch path checks them.

**Checking.** `LLMK_PLAN=1` prints the path of each layer and how many tokens took each path; falling off the expected batch path is a failure even if the logits are right. Compare the CPU with llama.cpp on a forced sequence first, then the card with the CPU. Try odd batch sizes, both sides of position 2,048, warm and cold caches, and a rerun after reset.

## Tokenizer and chat

- Byte-level BPE for `gpt2` GGUF files with `pre` set to `qwen4`, `qwen35`, `qwen2` or `llama-bpe`, and SentencePiece for `llama` files (Mistral). Splitting is hand-written; the Unicode tables come from `ref/gen_tok_unicode.py`.
- `qwen4` looks up the whole piece in the vocabulary first and merges only if it is missing; `qwen35` always merges; `qwen2` (Qwen3, Qwen2.5) always merges and does not treat combining marks as letters.
- Nine chat templates (Qwen4, 3.6, 3.5, 3 and 2.5, Llama 3.1 and 3.2, Mistral v0.3, gpt-oss) are hard-coded and recognized by a hash of the template in the file. llmk does not run Jinja: partial support would produce wrong prompts silently. An unknown template is an error.
- Qwen3.6 drops reasoning from before the last question and accepts `system` only at the start.
- For Mistral the `system` text goes before the first question, as in llama.cpp; the template in the file refuses it.
- gpt-oss writes its answer as several turns: `analysis` is the thinking, `final` is the answer, and a turn addressed to `functions.name` is a tool call. `text/turns.rs` reads the turns; `form/turns.rs` constrains the tool name in the turn header, then the arguments. Tools are declared in TypeScript (`tools/typescript.rs`), including the template's odd whitespace. With tools and thinking off, the prompt carries one short ready-made thought (`OSS_DECIDE`): left empty, the 20b calls a tool for more than half of ordinary questions.
- The answer mould (`api/form.rs`) serves `response_format` and the tool calls of the Qwen models and gpt-oss. `form/schema.rs` and `form/call.rs` build a grammar over bytes, and `form/grammar.rs` follows it with a set of stacks. The decoder only sees the `Mold` trait: which tokens are allowed, and which must come next. When the best token is not allowed it tries the top 32, then the whole vocabulary. Forced text is written without running the LM head (from 4 tokens on in relay lots, like short follow-ups), but only up to a token that could merge with free text: writing the opening `"` in advance made Qwen3-4B get the first character of file contents wrong (9 of 20 right against 17 of 20), because it normally writes `"@` as one token. `Format::tell` asks the model for JSON on one line; without that sentence Qwen4 starts a code fence, is blocked, and picks a meaningless token.
- Tool calls come in two forms. Qwen4, 3.6 and 3.5 write XML tags (`TagCall` in `api/tools.rs`); the others write JSON (`api/tools/json_call.rs`). `Tokenizer::call_shape` says how a model opens and closes a call. Arguments are streamed as they are written, and valid JSON of the declared types passes through byte for byte. Llama may write a call with no opening tag: an answer that starts with `{` is held until it proves to be a call to a declared tool, otherwise it is sent as text. The template in the Mistral file has no tools, so that part follows `mistral-common`. `ref/fixtures/chat/tools_dense.json` holds the reference prompts; `dense_tool_prompts_match_the_reference` compares them token by token on the model in `LLMK_GGUF`.
- NFC normalization and images are not supported.
- 115 splitting cases run in CI. 498 cases taken from `llama-tokenize` need the model files.

## Estimating speed

`llmk plan` works from measured RAM and SSD speed and does not model the card. `W` is resident bytes read per token, `N` table bytes, `A` = 320 expert uses per token, `E` bytes per expert, `M` RAM misses.

| Formula | Meaning |
| --- | --- |
| `S = W + N + A·E` | Bytes that must be read per token. No arrangement reduces this |
| `T ≥ max(S/B_ram, (N + M·E)/B_ssd)` | Lower bound, if SSD reads overlap computation completely |
| `T = S/B_ram + (N + M·E)/B_ssd` | Read the SSD, then compute. Use this for budgets |
| `T = (W + (A−M)·E)/B_ram + (N + M·E)/B_ssd` | Compute directly on the bytes just read |

The code is in `llmk-core/src/plan/perf.rs`. Practical conclusions:

- Only an expert kept whole removes its read in the worst case. LRU helps on average only.
- To be sure of avoiding `G` block reads per token you must pin `G + (n−k)·⌈G/k⌉` blocks, with `n` experts per layer and `k` chosen (`plan/theorem.rs`).
- If everything fits in RAM, loading everything is best.
- At equal bandwidth, speed is inversely proportional to bytes per weight.
- The limits apply per pass, so checking several tokens per pass can beat the per-token limit.

On the card: the RTX 4060 has 272 GB/s of VRAM bandwidth on paper and large GEMVs reach 160–195. PCIe 4.0 x8 reaches 12–13 GB/s. Each time the host waits for the card costs about 25 µs.

**Three cost formulas on the card**, measured with Qwen4 on the RTX 4060 on 1 January 2027. The first two return the constants already in use; the third changes the KV growth step.

| Decision | Formula | Result |
| --- | --- | --- |
| Up to how many follow-up tokens still go through relay lots (`STEP_MAX`) | A large batch costs `F + b·n` and relay lots cost `a·n`, so they break even at `n = F/(a − b)`. Measured: `F` = 0.43 s, `b` = 3.4 ms, `a` = 15–17 ms | `n` = 32–37. Measured directly: at 34 tokens the two paths tie (0.57 s), at 47 tokens relay lots are slower (0.82 against 0.50). Kept at 32 |
| How many cold experts of a short batch the CPU takes (`COLD_PER_COPY`) | Per layer the CPU costs `2.0 + 0.071·p` ms for `p` multiplications, and copying one expert costs 0.216 ms. Balancing the two times gives the CPU about 2 multiplications for every expert still to copy | Ratios 1, 2 and 3 read at 2.66, 2.81 and 3.06 ms per token over 36 requests of 65–1,200 tokens. The model is wrong to treat the two sides as independent: the CPU and the copy path both read RAM. Kept at 1 |
| KV growth step (`drv::kv_step`) | Each growth costs `R` ms to rebuild the command tape. A step of `s` keeps `s/2` spare positions on average, and each spare byte takes `c` ms per token from the expert cache. The cost per token `R/s + c·row·s/2` is lowest at `s = √(2R/(c·row))`. `R` = 50 ms, `c` = 3e-10, `row` = 40 KB per position | `s` ≈ 2,850, rounded down to 2,048; it was 256. One agent session grows 3 times instead of 15 |

**Measuring the coefficients on another machine: `llmk tune --costs`** (`llmk-cli/src/tune/costs.rs`). Each measurement round runs three `llmk serve` sessions over the same 40 `next` turns, each reading 24 tokens and writing 8: a baseline with a KV step of 4,096, a session with a step of 256, and one with the expert cache cut to 3/4. The baseline then runs 24 more turns that read 8 to 128 tokens. `LLMK_GPU_KV_STEP` forces the KV step.

| Coefficient | How it is measured | RTX 4060, 2 January 2027, context of 1,400–2,600 tokens | RTX PRO 4000 Blackwell 24 GB, Linux, same day |
| --- | --- | --- | --- |
| `R` | How much slower a turn is when only the step-256 session grows the KV cache, against the same turn of the baseline, minus the median difference of the turns with no growth. The card reports the KV capacity in the `kv_cap` field of the `LLMK_GPU_MEM` line | 22 ms (19.8–24.4 over three rounds of 5 growths each). A separate single round gave 14.1 | 20 ms (18.8–23.9) |
| `c` | The extra time of the small-cache session, divided by the tokens and by the cache bytes removed | 7.6e-10 ms (7.4–7.8e-10 over three runs of three rounds). A separate single round gave 5.3e-10 | 3.5e-11 ms (3.3–4.7e-11) |
| `a` | The baseline turns that read up to 32 tokens: total seconds over total tokens | 10.4 ms | 5.1 ms |
| `F`, `b` | The turns that read 48 to 128 tokens: a straight-line fit | 272–289 ms and 2.3–2.4 ms | 149 ms (141–167) and 1.8 ms |

These numbers put the break-even at 34–36 tokens, in line with `STEP_MAX` = 32, and give a KV step of 1,024 at a short context. On the 24 GB card that holds every expert the break-even is 44 tokens and the KV step 4,096: `c` is about 20 times smaller, because a cache cut by a quarter still holds 8,407 of the 10,240 experts. The default stays at 2,048, between the two machines. On the RTX 4060 there are also three things a short measurement does not see:

- `R` grows with the context: 22 ms at about 2,000 tokens, 50 ms at about 10,000. Single growths differ too: five in a row cost 0, 22, 9, 30 and 31 ms, and two pairs of sessions gave nearly the same sequence.
- `c` is higher than the price of the last byte, because time against cache size is a convex curve. Removing the first 459 slots costs 8.0e-10 ms per byte, the next 765 slots 1.3e-9 ms.
- Every growth changes the KV addresses, so every tape segment needs a new graph, and the driver keeps the VRAM of the old graphs until they are destroyed: about 23 MiB per growth on Windows. With the step forced to 32, used VRAM reached 7,915 MiB after about 15 growths and every turn got 3–5 times slower. The tape destroys the least recently replayed graphs once the total number of commands passes `GRAPH_OPS`.

Do not compute `R` from the total time of the two sessions: a single turn can be off by ±50 ms, more than `R` itself, and the totals of two sessions with the same settings differ by up to 0.3 s.

## Measurements

| Task | Speed | Conditions |
| --- | ---: | --- |
| Reading `docs_4000` | 1,320 tokens/s (1,305–1,327) | 8 runs, 2026-12-24, `--ram 22GiB`, RAM pinned |
| Reading 16,000 tokens | 1,470 tokens/s (1,451–1,487) | 4 runs, 2026-12-29, 1,073 before this change; `docs_4000` went from 1,227 to 1,312 in the same session |
| Writing after `docs_4000` | 61.7 tokens/s (59.2–62.1) | 4 runs, 160 tokens |
| Writing after a 500-token prompt | 63.7 tokens/s (62.4–65.2) | 4 runs, 200 tokens |
| Writing repetitive text | 122–123 tokens/s | 2 runs, 256 tokens, thanks to guessing |
| Qwen3.6, reading `docs_4000` | 1,317 tokens/s | 3 pairs, 2026-12-17 |
| RTX 4090, Linux, reading `docs_4000` | 2,570 tokens/s | 2026-12-23 |
| RTX 4090, Linux, writing | 156–179 tokens/s | card holds every expert, before the LM head sketch |
| RTX PRO 4000 Blackwell 24 GB, Linux, reading `docs_4000` | 2,752 tokens/s (2,654–2,766) | 5 runs, 2027-01-02, container with 24 GB of RAM, card holds every expert |
| RTX PRO 4000 Blackwell, Linux, writing | 129 tokens/s (128–130) | same session, 160 tokens; 140 after a 500-token prompt, 130 on repeated text |
| RTX PRO 4000 Blackwell, Linux, reading `docs_4000` with `--ram 8GiB` and `11GiB` | 2,435–2,477 tokens/s | RAM does not hold every expert: the batch uses the copy on the card and does not read the disk (`exp/ffn/flow.rs::card_first`, `session/late_stream.rs`); 730–820 before |

**Largest gains in reading.** Each row is its own session; do not chain them.

| Change | From | To |
| --- | ---: | ---: |
| Batched dense computation | 99 | 316 |
| Gathering PLE rows per batch, parallel reads | 209 | 292 |
| Batched residual, HC and attention, copies overlapping computation | 290 | 389 |
| Pinned RAM | 382 | 431 |
| Copying the next layer's experts ahead | 786 | 863 |
| Copying two layers ahead, small copies off the PCIe engine | 1,068 | 1,307 |

**Largest gains in writing**

| Change | Result |
| --- | --- |
| Residual, attention and expert choice moved to the card (12 December) | 31 → 46 tokens/s |
| CPU and card working in relay within a token | ×1.07–1.17 |
| Guessing several tokens, repetitive text | 44 → 83, then 121–124 with relay checks |
| LM head sketch and filling the card's idle gaps | ×1.04–1.08 |

Against llama.cpp b13171 on the same machine and file, measured on 12 December: 45.9 against 29.1 tokens/s when writing after a 400-token prompt. Full tables are in the [README](../README.md#detailed-benchmarks).

**Real agent tasks** (2026-12-31). OpenCode 2.6.7 did three small Python tasks, two rotations, each graded by hidden tests. About 22 GB of RAM was free before starting; every server got the same parameters, no thinking, 32,768 context.

| Server | Total of 6 runs | Passed | Wait per request | Writing |
| --- | ---: | ---: | ---: | ---: |
| Strata 0.1.96, its own Q4 build, with MTP | 230 s | 6/6 | 1.0 s | 63 tokens/s |
| llmk, file made by `llmk shrink` | 233 s | 5/6 | 1.6 s | 63 tokens/s |
| llmk, `Q4_K_M` | 424 s | 6/6 | 2.4 s | 45 tokens/s |
| llama.cpp b13171, automatic layer split | 532 s | 6/6 | 1.5 s | 31 tokens/s |

Each server wrote a different number of tokens (8,400 to 12,400), so only large differences in total time mean anything. `Q4_K_M` was slow because the machine ran short of RAM on the way. In the failed run the model forgot one condition of the task; llama.cpp forgot the same one in a trial run. llmk is still behind Strata at reading the few hundred tokens that follow each tool call. Measured again on 1 January 2027, after the CPU took part of the short batches, on the bug-fixing task alone with the `shrink` file: the average wait went from 1.51 to 1.27 s; reading about 460 tokens from 2.01 to 1.60 s (Strata 1.52), about 700 tokens from 2.27 to 1.85 (Strata 1.60), and 22 tokens still take 0.6 (Strata 0.4). The same day, after short follow-ups moved to relay lots: the 8 recorded requests of one OpenCode session were replayed, followed by 8 short follow-ups, in three rounds interleaved with 0.1.1, giving 30 reads of 22–32 tokens per build. Reading went from 0.52 to 0.39 s and the wait for the first piece of the answer from 0.62 to 0.49 s (22–23 tokens alone: 0.64 to 0.50). Writing speed and longer reads did not change. After the KV growth step came from the formula (2,048 positions instead of 256), the same replay with 12 short follow-ups, three interleaved rounds and 42 requests per build: the wait went from 0.478 to 0.466 s, and for 20–25 tokens alone from 0.499 to 0.476. The new build was faster in all three rounds (2.5% to 5.7%); longer reads and writing speed stayed within noise. The KV cache keeps about 37 MB more spare VRAM on average, which is 22 of the 3,057 expert slots.

**The same task when RAM runs short** (2027-01-01). Another process held memory so that 19 GB was free before each server opened. OpenCode ran the bug-fixing task six times per server in two rotations, with a five-minute limit per run.

| Server | Finished | Median of finished runs | Wait per request | Writing | Lowest free RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| llmk 0.1.0, `shrink` file | 6/6 | 36 s | 1.49 s | 60 tokens/s | 0.9 GB |
| Strata 0.1.96, its own Q4 build, with MTP | 5/6 | 91 s | 3.98 s | 20 tokens/s | 3.6 GB |
| llmk at `a4005ea`, `shrink` file | 3/6 | 63 s | 5.56 s | 15 tokens/s | 0.3 GB |

Every unfinished run hit the five-minute limit. Strata's was the model repeating one tool call (28 requests), so with six runs the counts in the first two rows do not show a difference. llmk at `a4005ea` gave RAM back 60 and 143 times in its two rotations, llmk 0.1.0 three times in each. Strata kept at least 3.6 GB free and wrote at 20 tokens/s, against 63 with enough RAM. With enough RAM Strata still waits less per request (1.0 s against 1.27).

**A long agent session, before and after keeping VRAM under the Windows budget** (2027-01-02, RTX 4060). Twenty requests of a recorded OpenCode session replayed through `llmk api`: the context grows from 2,500 to 14,000 tokens, `shrink` file, `--ctx 32768`, two alternating rounds. "Before" is `ef6ec2f`.

| | Reading, whole session | Writing, whole session | Reading, requests 13–20 | Writing, requests 13–20 |
| --- | ---: | ---: | ---: | ---: |
| Before | 55.1 and 58.7 s | 57.6 and 53.1 tokens/s | 189 and 154 tokens/s | 39.3 and 37.9 tokens/s |
| After | 29.1 and 29.8 s | 63.0 and 62.6 tokens/s | 456 and 431 tokens/s | 61.0 and 59.5 tokens/s |

The earlier build filled VRAM until `cuMemGetInfo` had 64 MiB left. Within one session its usage was over the budget in 29 of 157 samples (by up to 269 MiB), the budget itself moved between 6,854 and 7,049 MiB, and 131 CUDA Graphs that were never destroyed held another 675 MiB. In a slow batch single kernels slowed down sharply: `part_rows8_fast` took 1,093 ms instead of 117 ms for 50 calls, `mma_proj_t64` 2,915 ms instead of 65 ms for 330 calls. Leaving 700 MiB with `LLMK_GPU_VRAM_LIMIT=6000` removed every slow batch while free RAM was only 1.5–2.3 GB, so the cause is VRAM, not RAM. One prompt on a quiet machine (three alternating rounds, before then after): reading 4,000 tokens 1,211–1,237 and 1,218–1,284 tokens/s, writing 300 tokens after it 64.0–65.7 and 63.1–64.6 tokens/s, writing after a 400-token prompt 123.8–125.5 and 120.5–121.5 tokens/s.

**gpt-oss** (2026-12-31, RTX 4060, 150 tokens written after a short prompt or 100 after the long one; llama.cpp b13171 with `-ub 2048` on the same 2,766-token prompt):

| | llmk | llama.cpp |
|---|---|---|
| 120b, read 2,766 tokens | 153 tokens/s | 23 |
| 120b, read 78 tokens | 10.0 s | about 30 s |
| 120b, write | median 128 ms, about 7.5 tokens/s | 2.0–3.3 tokens/s |
| 20b, read 2,766 tokens | 732 tokens/s | 220 |
| 20b, write | median 29 ms | 26–28 tokens/s |

The 120b (59 GiB, 21 GiB RAM limit) uses 144 experts of 13.2 MB per token; about 18 of them come from the SSD, and the CPU still waits 47 ms for them. In a simulation on real router output, keeping the card's experts by frequency with no copy in RAM leaves 16.6 misses, against 22.6 with an LRU in RAM alone. The SSD gives 4.3 GB/s, but only 3.3–3.7 while the file is mapped, so reads take a whole matrix at a time. Running without the mapping is no faster, because 1.7 GiB more has to stay in RAM. In RAM each matrix sits at the same offset within a page as in the file, so the disk writes straight into place without a buffer (`session/spread.rs`): writing is about 6% faster.

Six standing threads read experts, one matrix each (`session/early.rs`). While a layer is being computed, `ffn/foresee.rs` passes its MoE input through the norm and router of the next two layers and starts reading the experts it is sure about. Reading every guess early gains nothing: one layer ahead, the top four cover 78% of the experts that must be read, but with 0.33 wasted reads each, and a wasted read competes with one that is needed. Taking only clear favourites (`SOON_GAPS`) and keeping half the threads for urgent reads saves about 11 ms per token. An expert read early stays outside the cache until it is really used, and each expert's share is added in a fixed order, so logits are byte-identical whether guesses hit or miss and whatever the RAM limit. Different free VRAM can still change logits by rounding, because the card and the CPU compute experts differently. On the 20b, KL against FP32 is 0.00003 over 150 tokens.

## Tried and dropped

Read this before trying a new idea. Numbers are tokens/s unless noted.

**Copying and keeping experts**

| Idea | Result | Why |
| --- | --- | --- |
| Predicting the next layer's experts while writing | 43.1 against 43.4 | Only 8 of 41 early copies were useful |
| Predicting experts to load them into L3 | 39–47 against 47–49 | Covered 66% of misses but competed for RAM bandwidth |
| Admitting more experts, LRU, frequency-based policies | within noise | Misses are already near the floor for the card's capacity |
| Larger card cache, 1,664 → 2,432 slots | about +2% | |
| Copying ahead on the existing copy stream | 759 → 716 | Occupied the copy engine when the card needed it |
| Copying 3–4 layers or more than 128 experts ahead | no gain | Hot experts had to be copied again |
| Copying two layers ahead for batches under 1,024 tokens | 135 tokens 1.29 → 1.65 s, 500 tokens 1.89 → 1.82 | Also copies experts the batch never uses |
| Giving the CPU every expert under 10 or 16 tokens in short batches | 500 tokens 1.53 → 1.87 and 2.23 s | The card waits for the CPU |
| Running whichever expert arrives first | 4.17 against 4.12 s | The wait only moved elsewhere |
| Other orders for pinning RAM (four variants) | −1.3% to under +1% | Same |
| Locking the RAM that could not be pinned | 45–48 against 49–50 | Used up free RAM without a gain |
| The CPU takes cold experts of a short batch at 2 or 3 multiplications per expert still to copy | reading 2.66 → 2.81 and 3.06 ms per token | The CPU and the PCIe copy path both read RAM |
| LRU index on the card | reading +1.5%, repetitive writing −1.6% | |

**Guessing tokens**

| Idea | Result | Why |
| --- | --- | --- |
| Qwen4's MTP layer on the card | 58.7 → 55.7 (Q&A), 58.6 → 46.2 (stories) | 45–84% of guesses were right, but a two-token pass costs 1.9 normal steps: neighbouring tokens share few experts |
| Looser guessing rules | ×0.64–0.92 on ordinary text | A wrong guess costs more than a right one saves |
| Computing every expert of a check pass on the CPU | 22 against 49 | |
| Grouping tokens by expert in a check pass | 41.5 → 41.2 ms | A missing expert is usually used by one token |
| Follow-ups of up to 200 tokens through relay lots | 47 tokens: 0.50 → 0.82 s | Relay lots cost 15–17 ms per token, a large batch only 3.4 ms more |
| Feeding a whole piece of forced JSON text as one lot | 14 tokens: 194 → 546 ms | Each token brings its own missing experts and the CPU cannot keep up. Lots of at most 7 tokens are faster than single tokens |

**Kernels and scheduling**

| Idea | Result | Why |
| --- | --- | --- |
| A separate CUDA Graph for HC | +5%, +1%, −8% at three lengths | Replaced by the whole-token tape |
| Pinned staging buffer for small copies | 44.2 → 36.2 | |
| Splitting kernels over two streams | no gain | |
| `cuStreamQuery` to push commands early | same as baseline | |
| Unrolling the GEMV loop | under 0.1 ms per token | GEMV is no longer on the critical path |
| FP16 HC without the low part | failed the KL gate | |
| 8-bit DeltaNet projections (`Gemm::Int8`) | reading +5%, failed the KL gate | 136 steps over the ceiling, 60 allowed |
| Sharing K/V between neighbouring rows in sparse attention | not built | 16 neighbouring rows look at 2.2–2.9 times as many blocks as one row |
| FP16 accumulation in DeltaNet and attention projections | saved 41 ms, hit the error ceiling | |
| A one-token attention kernel with 16 instead of 32 rows per warp | under 0.7% | Twice as fast in isolation; in the model VRAM bandwidth sets the time |
| Splitting one token's attention into 24–96 blocks, or giving each block all K/V heads | within noise | Same |
| 1-bit LM head sketch | 54,000–101,000 rows to rescore | 1.7 times the error |

**Weight formats**

| Idea | Result | Why |
| --- | --- | --- |
| Re-packing Qwen4's `hc_*_up` from the original weights, each 4-bit code picking one of 16 uneven levels (T4, same size as Q4_K) | loss 2.755 → 2.663, but 279 against 280 right over 342 question, math and coding runs | Only 80 matrices, 0.3% of the file; same speed for one more kernel and a private GGUF type |
| T4 for experts | 0.39% error against 0.53% for Q4_K; loss better by 0.010 ± 0.008 | Experts are not sensitive: taking 20 `down` matrices from Q6_K to Q4_K did not change the loss either. `llmk shrink` came out of this |

**CPU and disk**

| Idea | Result | Why |
| --- | --- | --- |
| Pinning CPU threads to cores | ×0.76–1.00 | Competes with the thread that drives the card |
| More CPU threads | 8 equals 12, much slower from 14 | RAM bandwidth is used up |
| Unbuffered reads of PLE rows | 105–120 against 11 µs per row | |
| Reading PLE rows with mmap | 290 against 250 ms | |
| More than 48 PLE reader threads | no gain | |

**Deliberately not done:** running the template's Jinja; converting all dense weights to one type (costs VRAM or changes results); retrying on another path after state has been written; relaxing the KL limits; modelling the design on another engine.

## Open work

- Several tokens are not guessed at once in conversations over 16,384 tokens.
- Giving back RAM still pauses the answer for 0.2 to 0.5 seconds: returning pages and unpinning run on the writing thread.
- Giving RAM back on Windows relies on a page that was `MEM_RESET` being kept like any other page once it is written again. Microsoft's documentation does not state this; it has been checked with one memory-pressure test on Windows 11. The scalar `f32_to_f16` rounds subnormal ties the GGML way on purpose, unlike F16C.
- On the relay path `LLMK_PROFILE` prints only `relay_ms`, so `ref/decode_cache_check.py --profile` may fail to parse it. Inferred from the code, not run.
- Constants tuned on the RTX 4060 (PLE reader threads, window size, experts copied ahead) have not been measured on larger cards. `llmk tune --costs` has measured `R`, `c`, `a`, `b` and `F` on the RTX 4060 and on an RTX PRO 4000 Blackwell 24 GB.
- The `kl` group only runs on the machine its FP32 hashes were taken on.
- `WDDM_SPARE` has been measured on one machine only (RTX 4060, Windows 11, with a browser and an IDE open). How much the VRAM budget moves on other machines is not known. Linux does not use this margin and has not been measured.
- Staying under the budget makes the expert cache 5–13% smaller: in the single-prompt measurement, writing is 2–4% slower.
- Not measured: unbuffered opening on a spinning disk, Qwen3.6 after 17 December.
- Cards before Ampere, several cards, images, NFC.

## Origins and old documents

llmk began as an idea for an LLM-only kernel on Linux, written in C and inspired by [llm.asm](https://github.com/alesha-pro/llm.asm): speed equals RAM bandwidth divided by the bytes read per token, so read fewer bytes, use all the bandwidth, or handle several tokens per pass. The Rust version kept the main ideas: experts read from SSD, a planner for the memory tiers, checking several tokens per pass, an OpenAI-style API. The self-booting kernel, the custom NVMe driver, Vulkan and the 80B model were never built.

On 24 December 2026, 50 logs and plans were merged into these two pages. The originals, in Vietnamese, with every run and the reason behind each decision, remain at commit `ddd56b2`: [browse on GitHub](https://github.com/pudo58/llmk/tree/ddd56b2/docs), or `git show ddd56b2:docs/PREFILL_1200.md`.
