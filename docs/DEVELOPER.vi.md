# Tài liệu cho người phát triển llmk

[English](DEVELOPER.md) · **Tiếng Việt** · [简体中文](DEVELOPER.zh-CN.md)

Trang này nói llmk chạy thế nào bên trong, sửa thì phải giữ gì, kiểm ra sao, và những gì đã thử mà không ăn thua. Cách dùng nằm ở [GUIDE.vi.md](GUIDE.vi.md).

- [Bắt đầu đọc từ đâu](#bắt-đầu-đọc-từ-đâu)
- [Kiến trúc](#kiến-trúc)
- [Model](#model)
- [Đọc prompt](#đọc-prompt)
- [Viết token](#viết-token)
- [Hội thoại, tài liệu dài và nhường máy](#hội-thoại-tài-liệu-dài-và-nhường-máy)
- [Điều phải giữ khi sửa](#điều-phải-giữ-khi-sửa)
- [Kiểm một thay đổi](#kiểm-một-thay-đổi)
- [Đo tốc độ](#đo-tốc-độ)
- [Thêm model mới](#thêm-model-mới)
- [Tokenizer và chat](#tokenizer-và-chat)
- [Ước lượng tốc độ](#ước-lượng-tốc-độ)
- [Số đo](#số-đo)
- [Đã thử và bỏ](#đã-thử-và-bỏ)
- [Việc còn mở](#việc-còn-mở)
- [Nguồn gốc và tài liệu cũ](#nguồn-gốc-và-tài-liệu-cũ)

Trừ khi ghi khác, số đo lấy trên RTX 4060 8 GB, i5-13400F, 32 GB DDR4-2666, Windows 11, `Qwen4-35B-A3B-Q4_K_M.gguf`. Tên như `docs_4000` là prompt văn bản thường 4.000 token.

## Bắt đầu đọc từ đâu

| Muốn sửa | Đọc trước |
| --- | --- |
| Lệnh và cờ | `llmk-cli/src/args.rs`, `main.rs` |
| API và trang chat | `llmk-cli/src/api.rs`, `api/answer.rs`, `api/page/` |
| Đọc prompt theo lô | `llmk-decoder/src/exp/forward/chunk.rs` rồi `chunk_layer.rs` |
| Một token khi viết | `llmk-decoder/src/exp/forward/step.rs`, `relay.rs` |
| Vài token nối tiếp, đoạn khuôn bắt buộc | `llmk-decoder/src/decoder/known.rs`, `exp/forward/lot.rs` |
| Expert nào nằm trên card | `llmk-decoder/src/exp/copy_plan/`, `gpu/rt/cache.rs` |
| Kernel card | `llmk-decoder/src/gpu/gen_*.py`, `gpu/drv/` |
| Tensor nằm ở RAM, VRAM hay SSD | `llmk-core/src/plan/` |
| Ngôn ngữ của thông báo (tiếng Việt hoặc tiếng Anh) và các macro viết cả hai | `llmk-env/src/lang.rs` |
| Đọc file model | `llmk-core/src/gguf/`, `session/`, `cache/` |

Quy tắc code mà CI kiểm nằm ở [CLAUDE.md](../CLAUDE.md). Trước khi báo xong thì chạy `python -X utf8 ref/check.py`.

## Kiến trúc

Bảy crate, không dùng gì từ crates.io:

| Crate | Vai trò |
| --- | --- |
| `llmk-env` | Nơi duy nhất đọc biến `LLMK_*` |
| `llmk-consts` | Mọi hằng số cấp module và tên 106 kernel |
| `llmk-core` | GGUF, planner, cache RAM, đọc đĩa, `Session`, đo băng thông |
| `llmk-tok` | Tokenizer và chat |
| `llmk-cpu` | GEMV lượng tử, pool luồng |
| `llmk-decoder` | Đồ thị model, vòng sinh, backend CUDA với PTX nhúng |
| `llmk-cli` | Lệnh `llmk`, API, trang chat |

**Mở model** (`decoder.rs`)

1. Đọc GGUF. `ModelSpec` xác định kiến trúc trước khi phân loại tensor.
2. Planner chọn chỗ cho từng tensor. Vừa RAM thì nạp hết expert (Preload). Không vừa thì giữ một phần theo LRU và đọc SSD khi cần. Phần thường trú không vừa thì từ chối mở.
3. `ExpModel::load` kiểm kích thước và chọn đường chạy cho từng lớp (`exp/plan.rs`).
4. Luồng nền bắt đầu nạp expert, card nhận trọng số thường trú, RAM được ghim. llmk trả lời được ngay từ lúc này.

**Ai giữ gì**

- `GreedyDecoder` giữ runtime card, model, chuỗi đang chạy và kệ các chuỗi đang cất. Thứ tự khai báo có ý nghĩa: tài nguyên CUDA phải huỷ trước vùng RAM nó trỏ tới.
- `Session` giữ index GGUF, kế hoạch, cache expert trong RAM và cache hàng embedding.
- `gpu::rt::Runtime` giữ `Device`, cache expert trên card và trạng thái DeltaNet. Mỗi tiến trình chỉ có một decoder dùng card, và chỉ dùng card 0.
- `exp/copy_plan/` chỉ quyết định expert nào được chép; `ffn` và `forward` lo giữ ô, DMA và thứ tự.

**Mở nhanh.** `LazyExperts` cấp sẵn chỗ cho mọi expert dù byte chưa có; ai lấy một expert thì đợi đúng expert đó. `ExpertLoad` làm việc gấp (expert đang có người đợi) trước việc nền. Bốn luồng đọc đã chạm trần của SSD (3,3–3,5 GB/s), một luồng chỉ khoảng 1 GB/s. RAM trống từ 2,5 lần số byte cần đọc thì đọc qua page cache, không thì đọc không đệm từng cụm lớn. Trên Windows, đọc nhỏ không đệm chậm hẳn khi file đang được ánh xạ, nên expert có người đợi luôn đi qua page cache.

## Model

**Qwen4-35B-A3B** (`qwen4exp`): 40 lớp, hidden 2.048, từ vựng 248.320. Residual có 4 luồng (HC). 30 lớp DeltaNet, và attention ở lớp 3, 7, …, 39. Mỗi lớp có MoE 256 expert chọn 8 cộng một shared expert. Bảng PLE n-gram chỉ dùng ở lớp 1.

Thứ tự một lớp: PLE nếu có → HC → DeltaNet hoặc attention → combine → HC → MoE → combine. Sau lớp cuối là HC đầu ra rồi LM head.

Chi tiết dễ sai khi cài lại:

- **HC.** RMSNorm từng luồng. `down` ra 256 + 4 số, tất cả nhân 1/4; 4 số cuối là inject. SiLU chỉ trên 256 số đầu. `up` qua sigmoid nhân với `x` đã norm, cộng 4 luồng rồi nhân 1/4. Combine: `R[s] += y · 2 · sigmoid(inject[s])`.
- **DeltaNet.** 16 head q/k, 32 head v, `d` = 128. Conv nhân quả → SiLU → L2 cho q và k, không chuẩn hoá v. Cổng z không qua conv. Head v thứ `h` dùng q/k `h % 16`. `S *= exp(g)`, rồi `S += k · (v − S·k) · beta`; đọc S sau khi cập nhật và chia √d. L2 là `1/√(tổng + eps)`, RMSNorm dùng trung bình.
- **Attention.** 16 head q, 2 head k/v, chiều 256. `attn_q` xen kẽ q và cổng theo từng head. RMSNorm q, k rồi mới RoPE, và RoPE chỉ trên 64 chiều đầu. Nhân sigmoid của cổng trước khi chiếu ra.
- **Indexer.** Tới 2.048 vị trí thì nhìn tất cả. Quá mốc đó mỗi token nhìn 512 khối 4 vị trí có điểm cao nhất, cộng phần đuôi chưa đủ khối. Khoá khối là trung bình khoá thô → RMSNorm → RoPE tại vị trí đầu khối. Điểm bằng nhau thì lấy ID nhỏ.
- **MoE.** Softmax f32, điểm bằng nhau thì lấy ID nhỏ, chuẩn hoá lại 8 trọng số, cộng theo hạng. CPU cộng expert rồi shared; card cộng shared và expert trên card rồi cộng phần từ CPU. Hai đường vì thế không trùng bit.
- **PLE.** Băm n-gram của token, gặp EOS thì các token cũ hơn đều coi là EOS.
- **MTP.** Lớp `blk.40` bị bỏ qua khi mở.

**Qwen3.5/3.6** (`qwen35moe`) chạy cùng code với HC một luồng không trộn, không PLE, không indexer, cổng DeltaNet là SiLU. Trọng số dense Q8_0 giữ nguyên trên card. Attention nhìn mọi vị trí, trên card tới 16.384.

**Qwen3 MoE** (`qwen3moe`) cũng một luồng. Mọi lớp là attention đầy đủ không cổng đầu ra (32 head q, 4 head k/v, `d` = 128), MoE không có shared expert (`FfnWeights::shared` trống). `attn_full.ptx` tính attention trên card, cho cả prompt (`attn/full.rs`) lẫn từng token (`attn/step.rs`): một khối nhận 4 token × 8 head, mỗi warp giữ softmax cộng dồn trên các đoạn 16 vị trí của mình, rồi `full_merge` gộp lại. Điểm và V nhân bằng FP16, cộng bằng FP32. Với prompt 1.347 token, logits lệch FP32 0,07 rms, còn cách làm tròn Q8_K của CPU lệch 0,23. Tách Q và K thành phần cao, phần thấp làm kernel chính xác hơn nhưng KL không giảm. Card không đủ chỗ thì `attn/host_batch.rs` tính softmax trên CPU.

Khi đọc prompt, `moe_route_128` (`route_plain.ptx`) chọn 8 trong 128 expert ngay trên card, cùng softmax và cùng luật khi bằng điểm với `moe_route_b`; sau đó expert được chép trước như Qwen4. Đây là lịch `CardRows`: lớp nào card không nhận thì chọn trên CPU, không được nữa thì đi từng token. Lớp đầu của lô cấp luôn K/V cho cả 48 lớp. Cấp dần theo lớp thì expert chiếm hết card trước, rồi Windows đẩy VRAM sang RAM mà không báo lỗi: ba lớp cuối mất 1,1 giây mỗi lớp thay vì 21 ms.

**gpt-oss** (`gpt-oss`) cũng một luồng. Mọi phép chiếu có bias; mỗi head attention có thêm một sink, là một vị trí ảo chỉ lấy bớt khối lượng softmax. Lớp chẵn chỉ nhìn 128 vị trí cuối. RoPE kéo giãn kiểu YaRN và nhân sin, cos với 1,3466. MoE 128 (hoặc 32) expert chọn 4, SwiGLU riêng: `min(g, 7) · sigmoid(1,702·g) · (clamp(u, ±7) + 1)`. Trọng số MXFP4 nhân với activation 8 bit như llama.cpp (`llmk-cpu/src/mxfp4.rs`). Attention, router và LM head chạy trên card. Expert đang nằm trên card cũng tính ở đó (`mxfp4.ptx`, FP32), cùng lúc CPU tính các expert trong RAM và đọc phần còn lại từ SSD (`ffn/oss.rs`); expert lớn nên một expert được chia cho nhiều luồng đọc. Card giữ các expert dùng nhiều nhất, tính theo tần suất giảm dần (`ffn/heat.rs`), và bản trong RAM của chúng nhường chỗ. Prompt đọc theo lô: mọi expert đi qua card một lần mỗi lớp, từ 7 token trở lên thì giải ra FP16 và nhân bằng Tensor Core. Hidden 2.880 không phải bội của 256, nên các phép nhân theo lô đệm cột 0 tới 3.072.

**Model FFN thường** (`qwen3`, `qwen2`, `llama`) không có router: `FfnWeights::router` trống, gate, up, down nằm ở `shared` với hệ số 1. Khi đọc prompt (`Prefill::Dense`), `ffn_lot` nhân cả ba theo khối 512 token. Các phép nhân này và các phép chiếu của attention dùng số nguyên 8 bit (`proj_int.ptx`, `Gemm::Int8`): mỗi hàng chia thành đoạn 64 giá trị, mỗi đoạn một hệ số, nên giá trị ngoại lai chỉ làm thô đoạn của nó. Cách này đạt 54–63 TFLOPS so với 27–29 của FP16, và làm logits lệch 0,04–0,06 rms, nhỏ hơn cách làm tròn của CPU. `LLMK_GPU_INT8=0` trở về FP16. Khi viết, card không phải đợi CPU giữa các lớp. `plain_step.ptx` cộng đầu ra của khối vào residual rồi chuẩn hoá trong một lượt (trùng bit với `comb_rms`); q/k/v và gate/up nằm liền nhau trong VRAM để `launch_joined` nhân trong một lệnh; `span_prep` ghi thẳng K/V mới sang RAM ghim; bảng RoPE chỉ gửi một lần mỗi token. Trước đó hai lệnh `cuMemcpyDtoHAsync` mỗi lớp trên stream tính tốn khoảng 15 µs một lớp, vì card phải chuyển qua lại giữa bộ chép và bộ tính. Từ 32 token trở lên, attention dùng `attn_wide.ptx`: một khối giữ 128 hàng q của một head k/v, 4 warp dùng chung từng đoạn 32 vị trí qua bộ nhớ chia sẻ, nên K/V chỉ đọc từ card một lần cho 128 hàng và không cần bước gộp. Bộ nhớ chia sẻ xếp theo ô 16 × 16; xếp theo hàng dài 256 byte thì `ldmatrix` dồn vào một ngăn nhớ và mất một phần ba tốc độ. Ít token hơn thì dùng các kernel `span_*` của `attn_full.ptx`. Cả hai nhận số head qua tham số (tối đa 8 head q mỗi head k/v); `span64_*` và `wide64_part` là cùng các kernel đó cho head rộng 64 (Llama-3.2-1B). Llama xoay từng cặp giá trị liền nhau và có thể kèm `rope_freqs.weight`; cache K vẫn xếp cặp thành `(i, i + head / 2)`. Qwen2.5 không chuẩn hoá q/k mà cộng bias vào q, k, v; `span_prep` cộng trước khi xoay, từ một hàng xếp như q, k, v vừa chiếu. Mistral là file `llama` dùng tokenizer SentencePiece (`Pre::Spm`, `encode/spm.rs`): không tách đoạn, cặp nào ghép ra mảnh điểm cao nhất thì ghép trước. File không có `output.weight` thì bảng embedding cũng là LM head. Khi nhân bằng FP16, logits trên card lệch FP32 không quá 0,002 rms, còn cách làm tròn của CPU lệch 0,07–0,16. K/V về host trên một stream riêng, vào hai buffer ghim (`drv/dense/kv_back.rs`); host chỉ nhận K/V của một lớp khi lớp kế đã chạy, nên card không phải đợi việc đổi FP16 ra f32. Qwen3 MoE vẫn chép trên stream tính: stream thứ hai giành bus với việc nạp expert, đọc prompt chậm đi 25%. K/V trên card là FP16, đúng dạng kernel dùng để nhân, nên trùng bit với khi lưu FP32 mà chỉ tốn nửa chỗ (144 KiB mỗi token với Qwen3-4B); Qwen3 MoE cũng dùng cách này. Bản trong RAM vẫn là FP32. Head có độ rộng khác thì tính attention trên CPU.

**Model dense lớn hơn card** được chia theo phần (`gpu/rt/guest.rs`, `LayerPlan` ở `gpu/layout.rs`): attention của mọi lớp lên card trước, rồi tới FFN cho tới khi hết VRAM. Attention đi trước vì K/V của nó lớn dần theo ngữ cảnh, và ở CPU thì mỗi token phải đọc lại tất cả. Lúc viết, phần không ở card đi đường lùi về CPU sẵn có, vì `resident_mat` không thấy trọng số của nó. Lúc đọc prompt, phần thiếu được chép vào một trong hai ô khách (`drv/guest.rs`) rồi chạy như bình thường: card tính lớp này trong lúc lớp kế được chép trên stream riêng, nên Llama-3.1-8B đọc 4.442 token ở 2.500–2.640 token/s khi giới hạn VRAM từ 2,6 tới 5,6 GB, so với 2.660 khi vừa cả model. Lô dưới 16 token ở lại CPU. Khi K/V hay vùng tạm cần chỗ, `drop_part` trả FFN cuối cùng về RAM, hết FFN thì tới attention cuối cùng; lô không bao giờ nhường lớp đang chạy. Bản K/V ở host luôn đủ, nên một phần có thể chuyển chỗ ở ranh giới token bất kỳ. Chỗ chừa cho lượt đọc sẽ bỏ không trong lúc viết, nên `grow` trả hai ô khách và vùng tạm của phép nhân rồi mỗi token đưa thêm một FFN lên card, tới khi còn trống 320 MiB; `shrink` trả lại đúng các FFN đó trước lô đọc kế. Trên RTX 4060, Qwen3-14B (9 GB) viết từ 6,9 lên 10,9 token/s sau prompt ngắn và từ 4,7 lên 6,1 sau 10.000 token; llama.cpp đạt cao nhất 10,5 và 4,9. `LLMK_DETERMINISTIC` tắt phần này, vì FFN trên card và trên CPU làm tròn khác nhau.

## Đọc prompt

Cả lô (4.096 token; Qwen4 đọc quá 8.192 token mà đủ VRAM thì 8.192 hoặc 12.288) đi qua từng lớp rồi mới sang lớp kế. Với `qwen3moe`, `qwen3`, `qwen2` và `llama`, phần lẻ tới 1.024 token được gộp vào lô cuối, vì lô ngắn tốn gần bằng lô đủ; model khác giữ cách chia cũ, vì quay lại lượt trước cần một ranh giới lô. Code ở `exp/forward/`:

| File | Nội dung |
| --- | --- |
| `prefill.rs` | Lối vào, cấp residual cho cả lô, làm nóng cache cuối lô |
| `chunk.rs` | Chạy lần lượt các lớp |
| `chunk_run.rs` | `ChunkRun`: vùng tạm và việc mọi bước dùng chung |
| `chunk_layer.rs` | `LayerRun`: một lớp; PLE và lượt 1 của DeltaNet |
| `chunk_attn.rs`, `chunk_block.rs` | Attention cả lô; đường từng token |
| `chunk_route.rs`, `chunk_ffn.rs` | Router; expert trượt, combine, chép trước |

**Đầu lô.** Từ 2.048 token, 48 luồng đọc nền các hàng PLE trong lúc card chạy lớp 0. PLE của lớp 1 tính trên card theo 4 đoạn, đoạn nào đọc xong thì tính đoạn đó.

**Trong một lớp**

1. **HC** cho mỗi 256 token, trên Tensor Core. Trọng số Q4_K giữ nguyên số nguyên 4 bit, activation thành số nguyên tới 2^22 tách làm ba chữ số 8 bit, nên tổng của mỗi đoạn 32 cột đúng tuyệt đối (`hc_int.ptx`). Cách này nhanh gấp 2,3 lần dạng FP16 và sát FP32 hơn. Trọng số Q6_K vẫn chạy FP16, tách thành phần cao và phần thấp, ba phép nhân `hi·hi + lo·hi + hi·lo`.
2. **DeltaNet** theo cửa sổ 512 token: chiếu, conv, L2, phần hồi quy, chiếu ra.
3. **Attention.** Hàng trong 2.048 vị trí đầu không cần indexer nên lên card trước, trong lúc CPU chọn khối cho các hàng còn lại.
4. **Router và shared expert** cho cả lô. Router chạy trên card và coi mọi expert là trượt.
5. **Expert.** Expert có dưới 16 token chạy trước và ghi đè vào hàng của token. Expert từ 16 token chạy GEMM FP16 theo nhóm tối đa 3 expert và cộng vào sau, theo thứ tự cố định. Card tính expert trước trong lúc expert sau đang chép.

**Chép trước.** Cuối lớp L, luồng phụ chép expert của lớp L+1 và L+2 vào cache card, đè expert cũ nhất nhưng giữ expert hay dùng ở cuối lô. Cache đã đủ bốn lớp thì thôi lớn thêm, vì VRAM trống là của vùng tạm của lô: thiếu luật này, Windows đẩy bớt sang RAM và một lô chậm thêm 2 giây. Lô nào từ 1.024 token cũng làm vậy, khi có router chạy trên card (256/8, hoặc 128/8 không có shared expert), mọi expert trong RAM và cache card đủ bốn lớp expert (Qwen4: 1.024 ô). Không đủ điều kiện thì chép tối đa 128 expert của lớp kế vào một vùng riêng.

**Lô ngắn hơn 1.024 token**, như phần mới sau mỗi lần gọi tool. Lô 500 token đã đụng tới khoảng 80% expert, nên thời gian chủ yếu là chép: nếu làm như lô dài thì 740 token còn lâu hơn 1.200 token. Hai việc bớt khoản đó:

- CPU tính expert nguội (`ffn/cold_host.rs`) trong lúc card chép và tính phần còn lại. Expert ít token nhất đi trước, tới khi số lượt nhân trên CPU bằng số expert còn phải chép. Chọn chỉ theo số token, nên kết quả không phụ thuộc expert nào đang nằm trên card. Activation tách thành phần thô và phần dư, mỗi phần 8 bit, vì chỉ phần thô như lúc viết thì trượt cổng KL (95,5 bước vượt trần). Lượt nhân thứ hai lấy trọng số từ cache nên gần như không chậm thêm.
- Expert của lớp đã xong bị đẩy trước (`keep_later`). Đẩy theo LRU thường thì expert của các lớp sau bị mất ngay trước khi tới lượt: lô 500 token chỉ dùng lại được 400 trong 2.750 expert đang có trên card, giờ là khoảng 2.000.

**Nối tiếp từ 32 token trở xuống** (`STEP_MAX`), như kết quả của một lần gọi tool ngắn, không đi đường lô ở trên: lô ngắn tốn gần bằng lô dài và đổi expert đang nằm trên card. Các token này đi theo lô tiếp sức 7 token (`FEW_LOT`, `decoder/known.rs`). Đó là đường của lượt kiểm token đoán, nhưng không tính đầu ra: card tính cả lô, CPU tính expert trượt. Kết quả trùng bit với đi từng token khi expert trên card không đổi (test `a_short_follow_up_reads_in_lots`). Một lô tốn khoảng 10 ms cộng 11 ms mỗi token và dồn khoảng 5 ms chép expert sang bước kế, còn một bước tốn 17,5 ms, nên phần lẻ dưới 4 token (`FEW_LOT_MIN`) vẫn đi từng token. Lô dài hơn không lợi thêm vì mỗi token mang theo expert trượt riêng: với 22–32 token mới, đọc mất 0,50 giây khi đi từng token, 0,41 với lô 5, 0,38 với lô 7, 0,41 với lô 9, 0,43 với lô 11 và 0,77 với lô 15. Đoạn khuôn bắt buộc của lời gọi tool dùng cùng hàm: đoạn 5 token 92 → 64 ms, chưa kể khoảng 5 ms dồn sang bước kế.

**Cuối lô.** Cache card hạ về sức chứa dùng khi viết, rồi nạp các expert hay dùng trong 128 token cuối.

**Ghim RAM.** Đăng ký RAM với CUDA cho card đọc thẳng. Driver dừng ở khoảng 15 GiB trên máy 32 GB, phần còn lại chép qua vùng đệm.

## Viết token

Mỗi token đi một mạch qua mọi lớp, card không dừng đợi CPU giữa các lớp:

1. Đầu token: nới K/V theo nấc của `drv::kv_step`, 2.048 vị trí với Qwen4 và 256 khi card không có cache expert từ 1.024 ô (công thức ở mục [Ước lượng tốc độ](#ước-lượng-tốc-độ)). Thiếu VRAM thì đẩy expert ở đây, không bao giờ đẩy giữa token.
2. Host xếp lệnh của cả 40 lớp. Router chạy trên card và ghi kết quả vào hộp thư trong RAM ghim.
3. **Tiếp sức.** Card tính shared và expert có sẵn. Cùng lúc một luồng CPU tính các expert trượt rồi trả qua hộp thư, và card cộng vào.
4. **Băng ghi** (`gpu/drv/tape.rs`). Đoạn lệnh gặp lần đầu chạy từng lệnh, lần hai được dựng thành CUDA Graph, sau đó phát lại khi mọi tham số trùng từng byte.
5. **Chọn token trên card.** Chấm thô mọi hàng LM head bằng bản phác 2 bit (129 MB thay cho 417 MB), rồi chấm thật các hàng còn cơ hội đứng đầu. Đây là cận thống kê ở 10 độ lệch chuẩn; lệch lớn nhất đo được là 7,9 trên 18 triệu điểm của Qwen4 và 8,4 trên 48 triệu điểm của sáu model dense. `sketch.ptx` đóng sẵn 2.048 cột; `sketch_any.ptx` nhận mọi bội số của 256 và chấm từng đoạn 2.048 cột, vì shared memory tĩnh tối đa 48 KB một khối.
6. Cuối token: nối K/V vào RAM và chọn expert trượt nào được chép lên card.

Tiếp sức cần mọi expert trong RAM và router 256/8. Không đủ thì card đợi CPU ở từng lớp.

**Cache expert.** Card 8 GB giữ khoảng một phần tư số expert. Mỗi token dùng 320 expert, trung bình khoảng 50 cái không có trên card. Một expert được chép lên khi trượt lần thứ ba trong 16 token, tối đa 2 expert mỗi lớp mỗi token. Đo trên 24 câu trả lời: `ms mỗi token = 10,9 + 0,063 × số expert trượt`.

**Đoán trước nhiều token.** Khi model đang chép lại một đoạn của ngữ cảnh, llmk đoán tối đa 6 token bằng n-gram rồi kiểm cả lô trong một lượt. Chỉ đoán khi hậu tố khớp 16 token và đã đoán đúng 12 token liên tiếp, vì đoán sai tốn hơn một bước thường. Sai thì trạng thái quay về sau token đúng cuối cùng nhờ mốc lưu trên card.

**CPU bị nghẽn** quá khoảng một giây thì card bỏ cuộc. llmk lùi về mốc cuối của hội thoại, chỉ đọc lại phần sau mốc, và cho tiếp sức nghỉ. Tiếp sức chạy lại sau 64 token trôi chảy liên tiếp, nghẽn lại thì lần sau đợi gấp đôi (`relay/pause.rs`). Với tài liệu 18.000 token và một lần nghẽn giả lập 4 giây, câu trả lời viết tiếp sau 5,1 giây thay vì 27,4.

## Hội thoại, tài liệu dài và nhường máy

**Giữ hội thoại.** DeltaNet cộng dồn trạng thái nên không cắt lùi về chỗ bất kỳ được. llmk lưu tối đa 4 mốc mỗi chuỗi, mỗi mốc 66 MB, và lùi về mốc gần nhất. Kệ (`decoder/shelf.rs`) cất tối đa 8 chuỗi trong 6 GB; đổi chuỗi mất khoảng 20 ms. Các câu trả lời song song được viết xen kẽ 24 token một lượt.

**Tài liệu dài.** Quá 16.384 token, K/V chuyển sang 8 bit trong RAM (khoảng 10,7 KB mỗi token), card chỉ giữ 8.704 hàng mỗi lớp mà attention đang nhìn. Khi đọc, kernel `pick_scan` chấm khối bằng số nguyên nên trùng bit với CPU. Lô lớn hơn (8.192 hoặc 12.288 token) để chia chi phí chép expert. Sai số thêm do 8 bit ở cùng mức với prefill FP16 mặc định. Tài liệu từ 32.768 token được ghi xuống đĩa, mỗi khối 4 MB có mã kiểm (`decoder/books.rs`). Đọc 400.000 token trong một phút là không thể trên RTX 4060: riêng phép nhân đã cần 77 giây ở đỉnh lý thuyết.

**Nhường máy** (`decoder/share.rs`). Windows cho xin quá VRAM thật rồi lặng lẽ đẩy sang RAM. llmk đọc bộ đếm hiệu năng mỗi nửa giây để biết ai đang thiếu, gỡ expert cũ nhất giữa hai token, và lấy lại sau 5 giây yên. RAM còn dưới 1,5 GB thì trả expert cho Windows tới khi còn 2,25 GB, hoặc 4 GB nếu đã dưới 0,75 GB. Đừng trả nhiều hơn mức cần.

**Trả RAM mà không phải đọc lại** (`decoder/share/ram.rs`, `gpu/rt/sole.rs`). Trả trước là các expert card đang giữ, nóng nhất trước, tối đa ba phần tư cache card. Bản trên card thành bản duy nhất: nó bị đẩy sau mọi expert khác, và lô dùng nó mà không hỏi byte (`MissJob::solo`). RAM đang ghim thì không trả được, nên llmk bỏ ghim từng vùng từ các lớp cuối, phần còn lại vẫn ghim. Nếu thiếu RAM trước khi kịp ghim thì expert trả đi được dồn vào các lớp cuối, rồi ghim ngay các lớp còn đủ. Phần đã trả giữ nguyên cỡ tới khi máy dư RAM: expert bị prompt dài đọc lại sẽ được trả tiếp khi phần vào lại quá 256 MB. Trên Windows trang được trả bằng `MEM_RESET` rồi `VirtualUnlock`: `DiscardVirtualMemory` tốn khoảng 2 ms mỗi lệnh, mà mỗi cụm expert là một lệnh. Trả 1 GiB mất 0,17–0,28 giây và 3 GiB mất 0,52 giây, trước là 0,94–1,15 và 1,90 (RTX 4060, 02/01/2027). Ba vòng đọc nối (khoảng 45, 140, 500 và 720 token) mất chừng này, theo RAM trống trước khi mở model 19 GB:

| RAM trống | Trước | Sau |
|---:|---:|---:|
| 19 GB | 36,7 giây, trả RAM 11 lần | 17,0 giây, 2 lần |
| 18 GB | 37,8 giây, 7 lần | 17,7 giây, 3 lần |
| 17 GB | 32,7 giây cho một vòng, RAM trống về 0 | 6,3 giây cho một vòng, không dưới 2,1 GB |
| Đủ | 13,7 giây | 13,4 giây |

Để 2 GB nằm ngoài RAM ở cả 12 đoạn văn, cổng KL cho 49,25 / 2,25 / 7 (cho phép 60 / 4 / 8). Đủ RAM thì logits không đổi.

**Nhớ thói quen** (`exp/habit.rs`). Dấu vết của câu hỏi là số lần từng expert được chọn. Câu mới giống một note cũ (cosine, expert hiếm nặng cân hơn) thì expert của câu trả lời cũ được chép lên trước. Số expert trượt mỗi token giảm từ 47,6 xuống 37,4 trong mô phỏng.

**Chạy lặp lại được** (`gpu/drv/mem/budget.rs`). Mọi câu hỏi "còn trống bao nhiêu" trả lời bằng sổ cấp phát với ngân sách cố định, tổng VRAM trừ 1,25 GiB.

## Điều phải giữ khi sửa

**Thứ tự trên card**

- Chép expert phải đợi các kernel đã xếp; kernel đọc expert phải đợi lệnh chép. Lệnh nào động tới stream phải xả băng ghi trước (`tape_flush`).
- Expert ít token ghi đè trước, expert nhiều token cộng sau. Đảo lại là mất phần đã cộng.
- Bảng expert đứng yên trong một token.
- Nguồn chép ở RAM thường không chắc đã đọc xong khi hàm trả về: dùng `htod_bytes`.
- Lệnh chép nhỏ trong lô đi bằng kernel `host_copy`, vì bộ chép PCIe là một hàng chung và sẽ xếp sau các expert.
- CUDA từ chối lệnh chép vắt qua hai vùng cấp phát, kể cả khi chúng nằm sát nhau.

**Thiếu VRAM**

- Chỉ được thử lại khi lỗi xảy ra trước mọi launch. Sau đó phải bọc `no_retry`, nếu không residual bị cộng hai lần.
- Trên Windows, `cuMemAlloc` vẫn thành công khi VRAM đã hết và vùng mới nằm ở RAM, chậm 6–30 lần. Phải dọn chỗ trước khi cấp.
- Trên Windows, `cuMemGetInfo` báo phần còn lại của hạn mức VRAM mà Windows cấp cho tiến trình, không phải VRAM trống của card. Hạn mức co lại khi ứng dụng khác dùng thêm VRAM, và tiến trình vượt hạn mức thì bị chuyển bớt vùng nhớ trên card sang RAM mà không có lỗi nào. `mem_info` vì vậy trừ sẵn `WDDM_SPARE` (256 MiB).
- Driver giữ khoảng 8,6 KB VRAM cho mỗi lệnh của một CUDA Graph, ngoài sổ cấp phát, tới khi graph bị huỷ. Băng ghi chỉ giữ `GRAPH_OPS` lệnh và huỷ graph lâu chưa phát trước.
- `cuMemFree` đợi mọi DMA, `cuMemGetInfo` chặn host.

**Trạng thái và làm tròn**

- Đường lùi chỉ hợp lệ khi chưa ghi trạng thái. Sau đó phải báo lỗi.
- CPU lỗi giữa token vẫn phải trả lời hộp thư, không thì card đợi mãi; Windows dừng driver sau 2 giây.
- Lượt kiểm tối đa 15 token. Từ 16 sẽ rơi vào kernel FP16 của prefill và cho số khác.
- Chỉ đổi thứ tự cộng cũng làm đổi số lẻ cuối. Nền không phải Windows tính `exp`, `ln` ở f64 vì glibc lệch 1 ulp ở khoảng 0,7% giá trị.

**Kernel.** Mỗi file `.ptx` do một script `gen_*.py` cạnh nó ghi ra, tên script ở đầu file; sửa script rồi chạy lại. CI xoá trắng các file, sinh lại và so từng byte. `gen_gemv.py` liệt kê các kernel của `gemv.ptx`, còn nội dung nằm ở các module `gemv_*.py`; hai kernel gần trùng nhau dùng chung một khuôn (`ptx_text.py`). Sửa `moe_route` thì chạy lại cả `gen_route_n.py`. PTX chỉ được chứa ASCII, kể cả chú thích. Kernel mới lấy chỉ số kế tiếp trong `llmk_consts::decoder::gpu::kernel`. PTX nhắm `sm_80` nên cần card từ đời Ampere.

## Kiểm một thay đổi

```powershell
python -X utf8 ref/check.py
```

Phải in `ĐẠT`. Lệnh cần card, model Qwen4 và khoảng 24 GB RAM trống; tắt `llmk` đang chạy trước.

| Nhóm | Kiểm gì | Thời gian |
| --- | --- | ---: |
| `code` | định dạng, giới hạn code, thông báo đủ hai thứ tiếng, PTX khớp script, clippy, biên dịch cho ARM | 20 giây |
| `unit` | `cargo test`, có kernel trên card | 45 giây |
| `chat` | giữ, lùi, lưu và xen kẽ hội thoại trên model thật | 3 phút |
| `prompts` | 12 đoạn văn, 32 bước ép token, logits trùng từng byte | 2 phút |
| `loading` | như trên, trong lúc model còn đang nạp | 2 phút |
| `configs` | 14 cấu hình RAM, VRAM và ghim | 5 phút |
| `kl` | độ lệch so với FP32, chỉ chạy khi gọi tên | 17 phút |

Chọn nhóm bằng tên, ví dụ `ref/check.py code unit`; chọn đoạn văn bằng `--only docs,rust`. Không có card thì chạy `code` và ghi rõ phần chưa kiểm. CI trên GitHub cũng chỉ chạy phần không cần card.

**Kết quả.** `trùng` là giống tới từng bit. `KHÁC` thường là lỗi thật: sai thứ tự cộng, đọc vùng chưa ghi xong, nhầm kernel. Phép so rất nhạy: đổi hệ số `2.0` thành `2.0000002` là bắt được.

**Cố ý đổi số lẻ** thì phải qua nhóm `kl`. Bốn bản FP32 chỉ khác thứ tự cộng cho biết mức nhiễu không tránh được, và bản mới không được lệch hơn mức đó: tối đa 60 bước vượt trần, 4 đoạn vượt trung bình, 8 lỗi token đứng đầu mới. **Không nới.** Bản hiện tại đã dùng 54,5 / 3,0 / 7,0. Đạt rồi thì lưu mã mới bằng `--save --exe BẢN_ĐÃ_ĐẠT` và ghi số KL vào patch.

**Máy khác.** Mã băm gắn với card và CPU. Máy chưa có mã thì so với bản dựng từ `main`: `ref/check.py prompts configs --old llmk-main.exe`. Nhóm `kl` cũng vậy: bản FP32 phụ thuộc card và CPU, nên trên máy khác nó báo bản FP32 không trùng bản đã khoá. Ngày 02/01/2027, trên RTX PRO 4000 Blackwell 24 GB với EPYC 7443 (Linux, container 24 GB RAM): lấy mã bằng `--save` rồi chạy lại thì `prompts`, `loading` và `configs` đều trùng, `unit` và `chat` đạt; không mã nào trùng mã của RTX 4060.

**Chưa được kiểm tự động:** Qwen3.6, model FFN thường, chạy CPU, router khác 256/8, và GPU trên Linux. Đổi phần dùng chung thì so tay các đường này. `ref/sub/make_sub.py` cắt được model nhỏ để thử, `ref/sub/make_qwen3.py` tạo model `qwen3moe` trọng số ngẫu nhiên.

Test cần model thật đều `#[ignore]`; dòng `ignore` ghi biến cần đặt. Test chuỗi ép so với llama.cpp cần `ref/fixtures/greedy_128_ids.txt`, tự tạo theo [ref/LLAMACPP_BASELINE.md](../ref/LLAMACPP_BASELINE.md).

## Đo tốc độ

- Chạy xen kẽ hai bản, báo trung vị và khoảng, không lấy lượt nhanh nhất. Hai lượt đơn lẻ có thể lệch vài phần trăm.
- Dùng `docs_4000` cho văn bản thường. Prompt lặp cho số đẹp hơn vì dễ đoán và ít trượt.
- Chỉ so tốc độ viết khi hai bên sinh cùng token. Văn bản khác thì expert khác.
- Xem RAM trống trước khi đo. Thiếu RAM từng kéo tốc độ viết xuống 7–12 token/s.
- Không dịch code trong lúc đo, không bật `LLMK_PROFILE` hay `LLMK_GPU_KERNEL_PROFILE`, và không lấy số của chế độ tất định để công bố.

**Vì sao greedy có thể tách nhánh.** CPU và card làm tròn khác nhau, tối đa khoảng 0,00016 logit. Nơi tính một expert đổi thì logits đổi, và ở bước có hai token sát nhau thì câu trả lời rẽ hướng khác. Ứng dụng khác chiếm thêm 20 MiB VRAM trước khi mở model là đủ. Muốn so từng bit thì dùng `LLMK_DETERMINISTIC=1`.

## Thêm model mới

1. Thêm kiến trúc vào `llmk-core/src/spec.rs`. Tensor có tên lạ thì sửa phần phân loại.
2. Viết bộ đọc cấu hình như `exp/config/qwen35.rs`, kiểm đủ kích thước.
3. Ánh xạ tên tensor ở `exp/weights.rs`.
4. Thêm loại tokenizer và mẫu chat vào `llmk-tok`.
5. Chỉ viết kernel khi có phép tính mới. Viết kernel riêng, đừng sửa kernel model khác đang dùng.

**Ràng buộc.** Mọi lớp là MoE có shared expert và cổng, chọn 1–8 expert, tối đa 256 expert và 64 lớp trên card, có `output.weight` riêng.

**Đường nhanh cần:** router 256 chọn 8; gate, up, down của expert là Q4_K hoặc Q6_K; DeltaNet và attention đúng kích thước ở trên. Router 128/8 không có shared expert chỉ chọn trên card khi đọc prompt. Router khác vẫn chạy trên card nhưng CPU chọn expert, và không có đoán trước nhiều token. Lượt kiểm tiếp sức của các token đoán trước còn cần shared expert cùng kiểu nén với expert của lớp (`FfnWeights::one_type`); lệch kiểu thì kiểm bằng đường lô thường.

**Kiểm.** `LLMK_PLAN=1` in đường của từng lớp và số token đi từng đường: rơi khỏi đường lô dự kiến là chưa đạt, dù logits đúng. So CPU với llama.cpp bằng chuỗi ép trước, rồi so card với CPU. Thử lô lẻ, hai phía mốc 2.048 vị trí, cache nóng và lạnh, và chạy lại sau reset.

## Tokenizer và chat

- BPE mức byte cho GGUF `gpt2` với `pre` là `qwen4`, `qwen35`, `qwen2` hoặc `llama-bpe`, và SentencePiece cho file `llama` (Mistral). Tách đoạn viết tay, bảng Unicode sinh bằng `ref/gen_tok_unicode.py`.
- `qwen4` tra nguyên đoạn trong từ vựng trước, không có mới ghép; `qwen35` luôn ghép; `qwen2` (Qwen3, Qwen2.5) luôn ghép và không coi dấu tổ hợp là chữ.
- Chín mẫu chat (Qwen4, 3.6, 3.5, 3 và 2.5, Llama 3.1 và 3.2, Mistral v0.3, gpt-oss) viết cứng, nhận ra bằng mã của template trong file. Không chạy Jinja: hỗ trợ nửa vời sẽ cho prompt sai mà không báo. Mẫu lạ thì báo lỗi.
- Qwen3.6 bỏ phần suy nghĩ trước câu hỏi cuối và chỉ nhận `system` ở đầu.
- Với Mistral, `system` đứng trước câu hỏi đầu như llama.cpp; template trong file thì từ chối nó.
- gpt-oss viết câu trả lời thành nhiều lượt: `analysis` là phần suy nghĩ, `final` là câu trả lời, và lượt có người nhận `to=functions.tên` là lời gọi tool. `text/turns.rs` đọc các lượt đó, `form/turns.rs` ép tên tool ở đầu lượt rồi ép tham số. Khai báo tool viết bằng TypeScript (`tools/typescript.rs`), giữ cả khoảng trắng lạ của template. Lúc tắt suy nghĩ mà có tool, prompt mang sẵn một câu suy nghĩ ngắn (`OSS_DECIDE`): để trống thì bản 20b gọi tool cho hơn nửa số câu hỏi thường.
- Khuôn câu trả lời (`api/form.rs`) dùng cho `response_format` và lời gọi tool của các model Qwen và gpt-oss. `form/schema.rs` và `form/call.rs` dựng một văn phạm trên byte, `form/grammar.rs` đi theo từng byte bằng một tập ngăn xếp. Decoder chỉ thấy trait `Mold`: token nào được phép, và đoạn nào bắt buộc. Khi token điểm cao nhất bị cấm thì thử tiếp trong 32 token đứng đầu, không có mới xét cả từ vựng. Đoạn bắt buộc được viết thẳng, không chạy LM head (từ 4 token thì theo lô tiếp sức, như phần nối tiếp ngắn), nhưng chỉ tới trước token có thể dính với chữ tự do: viết sẵn dấu `"` mở chuỗi làm Qwen3-4B sai ký tự đầu của nội dung file (đúng 9/20 so với 17/20), vì nó quen viết `"@` thành một token. `Format::tell` báo cho model cần JSON một dòng; bỏ câu đó thì Qwen4 mở khối mã, bị chặn, rồi nhặt token vô nghĩa.
- Lời gọi tool có hai dạng. Qwen4, 3.6 và 3.5 viết thẻ XML (`TagCall` trong `api/tools.rs`); các model khác viết JSON (`api/tools/json_call.rs`). `Tokenizer::call_shape` cho biết model mở và đóng lời gọi thế nào. Tham số được gửi dần ngay khi model viết; JSON đúng và đúng kiểu đã khai báo thì ra nguyên từng byte. Llama có thể gọi mà không viết thẻ mở: câu trả lời bắt đầu bằng `{` được giữ lại tới khi biết chắc nó gọi một tool đã khai báo, không phải thì gửi đi như chữ thường. Template trong file Mistral không có tool, nên phần này theo `mistral-common`. Prompt mẫu nằm ở `ref/fixtures/chat/tools_dense.json`; `dense_tool_prompts_match_the_reference` so từng token trên model trong `LLMK_GGUF`.
- Chưa có chuẩn hoá NFC và ảnh.
- 115 mẫu tách đoạn chạy trong CI. 498 mẫu lấy từ `llama-tokenize` cần file model.

## Ước lượng tốc độ

`llmk plan` tính từ RAM và SSD đo được, chưa tính card. Ký hiệu: `W` là byte thường trú đọc mỗi token, `N` byte tra bảng, `A` = 320 lượt expert mỗi token, `E` byte một expert, `M` số lượt trượt RAM.

| Công thức | Ý nghĩa |
| --- | --- |
| `S = W + N + A·E` | Byte phải đọc cho một token. Không cách sắp xếp nào giảm được |
| `T ≥ max(S/B_ram, (N + M·E)/B_ssd)` | Cận dưới, khi đọc SSD chồng hết lên lúc tính |
| `T = S/B_ram + (N + M·E)/B_ssd` | Đọc SSD xong mới tính. Dùng để dự trù |
| `T = (W + (A−M)·E)/B_ram + (N + M·E)/B_ssd` | Tính thẳng trên byte vừa đọc |

Code ở `llmk-core/src/plan/perf.rs`. Các kết luận dùng được:

- Expert phải giữ trọn mới trừ được lần đọc trong trường hợp xấu nhất. LRU chỉ giúp trung bình.
- Muốn chắc chắn tránh đọc `G` khối mỗi token thì phải ghim `G + (n−k)·⌈G/k⌉` khối, với `n` expert mỗi lớp và `k` được chọn (`plan/theorem.rs`).
- Vừa RAM thì nạp hết là tốt nhất.
- Cùng băng thông thì tốc độ tỉ lệ nghịch với số byte mỗi trọng số.
- Giới hạn tính theo lượt chạy, nên đoán nhiều token mỗi lượt vượt được giới hạn trên mỗi token.

Trên card: RTX 4060 có 272 GB/s VRAM trên giấy, GEMV lớn đạt 160–195. PCIe 4.0 x8 đạt 12–13 GB/s. Mỗi lần host đợi card tốn khoảng 25 µs.

**Ba công thức chi phí trên card**, đo với Qwen4 trên RTX 4060 ngày 01/01/2027. Hai công thức đầu cho lại đúng hằng số đang dùng, công thức thứ ba đổi nấc nới K/V.

| Quyết định | Công thức | Kết quả |
| --- | --- | --- |
| Nối tiếp tới bao nhiêu token thì còn đi lô tiếp sức (`STEP_MAX`) | Lô lớn tốn `F + b·n`, lô tiếp sức tốn `a·n`, hoà vốn ở `n = F/(a − b)`. Đo được `F` = 0,43 giây, `b` = 3,4 ms, `a` = 15–17 ms | `n` = 32–37. Đo thẳng: 34 token thì hai đường bằng nhau (0,57 giây), 47 token thì lô tiếp sức chậm hơn (0,82 so với 0,50). Giữ 32 |
| CPU nhận bao nhiêu expert nguội của lô ngắn (`COLD_PER_COPY`) | Mỗi lớp CPU tốn `2,0 + 0,071·p` ms cho `p` lượt nhân, chép một expert tốn 0,216 ms. Cân thời gian hai bên thì CPU nhận khoảng 2 lượt nhân cho mỗi expert còn phải chép | Tỉ lệ 1, 2 và 3 đọc mất 2,66, 2,81 và 3,06 ms mỗi token trên 36 lượt 65–1.200 token. Mô hình sai ở chỗ coi hai bên độc lập: CPU và đường chép cùng đọc RAM. Giữ 1 |
| Nấc nới K/V (`drv::kv_step`) | Mỗi lần nới tốn `R` ms dựng lại băng ghi. Nấc `s` giữ thừa trung bình `s/2` vị trí, mỗi byte thừa lấy của cache expert `c` ms mỗi token. Chi phí mỗi token `R/s + c·row·s/2` nhỏ nhất ở `s = √(2R/(c·row))`. `R` = 50 ms, `c` = 3e-10, `row` = 40 KB mỗi vị trí | `s` ≈ 2.850, làm tròn xuống 2.048; trước đó là 256. Một phiên agent nới 3 lần thay vì 15 |

**Đo lại các hệ số trên máy khác: `llmk tune --costs`** (`llmk-cli/src/tune/costs.rs`). Mỗi vòng đo chạy ba phiên `llmk serve` trên cùng một chuỗi 40 lượt `next`, mỗi lượt đọc 24 token và viết 8: phiên nền với nấc K/V 4.096, phiên nấc 256, và phiên cache expert còn 3/4. Phiên nền chạy thêm 24 lượt đọc 8 tới 128 token. Ép nấc K/V bằng `LLMK_GPU_KV_STEP`.

| Hệ số | Cách đo | RTX 4060, 02/01/2027, ngữ cảnh 1.400–2.600 token | RTX PRO 4000 Blackwell 24 GB, Linux, cùng ngày |
| --- | --- | --- | --- |
| `R` | Lượt mà chỉ phiên nấc 256 nới K/V chậm hơn lượt cùng chỗ của phiên nền bao nhiêu, trừ trung vị chênh lệch của các lượt không nới. Card báo sức chứa K/V ở trường `kv_cap` của dòng `LLMK_GPU_MEM` | 22 ms (19,8–24,4 qua ba vòng, mỗi vòng 5 lần nới). Một vòng chạy riêng cho 14,1 | 20 ms (18,8–23,9) |
| `c` | Phần chậm thêm của phiên cache nhỏ, chia cho số token và số byte cache bị bớt | 7,6e-10 ms (7,4–7,8e-10 qua ba lần chạy ba vòng). Một vòng chạy riêng cho 5,3e-10 | 3,5e-11 ms (3,3–4,7e-11) |
| `a` | Các lượt đọc tới 32 token của phiên nền: tổng giây chia tổng token | 10,4 ms | 5,1 ms |
| `F`, `b` | Các lượt đọc 48 tới 128 token: khớp đường thẳng | 272–289 ms và 2,3–2,4 ms | 149 ms (141–167) và 1,8 ms |

Các số này cho hoà vốn ở 34–36 token, khớp `STEP_MAX` = 32, và cho nấc K/V 1.024 ở ngữ cảnh ngắn. Trên card 24 GB chứa đủ expert, hoà vốn ở 44 token và nấc K/V là 4.096: `c` nhỏ hơn khoảng 20 lần, vì cache bớt 1/4 vẫn giữ 8.407 trong 10.240 expert. Mặc định vẫn là 2.048, nằm giữa hai máy. Trên RTX 4060 còn ba điều phép đo ngắn không thấy:

- `R` lớn dần theo ngữ cảnh: 22 ms ở khoảng 2.000 token, 50 ms ở khoảng 10.000 token. Từng lần nới cũng khác nhau: năm lần liên tiếp tốn 0, 22, 9, 30 và 31 ms, và hai cặp phiên cho hai dãy gần như nhau.
- `c` cao hơn giá của byte cuối cùng, vì thời gian theo cỡ cache là đường lồi. Bớt 459 ô đầu thì mỗi byte giá 8,0e-10 ms, bớt tiếp 765 ô thì 1,3e-9 ms.
- Mỗi lần nới đổi địa chỉ K/V, nên mọi đoạn băng ghi phải dựng graph mới, và driver giữ VRAM của graph cũ tới khi nó bị huỷ: khoảng 23 MiB mỗi lần nới trên Windows. Ép nấc 32 thì sau khoảng 15 lần nới VRAM đã dùng lên 7.915 MiB và mọi lượt chậm đi 3–5 lần. Băng ghi huỷ graph lâu chưa phát khi tổng số lệnh vượt `GRAPH_OPS`.

Đừng tính `R` bằng tổng thời gian của hai phiên: một lượt bất kỳ có thể lệch ±50 ms, lớn hơn chính `R`, và tổng của hai phiên cùng cấu hình lệch nhau tới 0,3 giây.

## Số đo

| Việc | Tốc độ | Điều kiện |
| --- | ---: | --- |
| Đọc `docs_4000` | 1.320 token/s (1.305–1.327) | 8 lượt, 24/12/2026, `--ram 22GiB`, có ghim RAM |
| Đọc 16.000 token | 1.470 token/s (1.451–1.487) | 4 lượt, 29/12/2026, trước đó 1.073; cùng phiên đo, `docs_4000` từ 1.227 lên 1.312 |
| Viết sau `docs_4000` | 61,7 token/s (59,2–62,1) | 4 lượt, 160 token |
| Viết sau prompt 500 token | 63,7 token/s (62,4–65,2) | 4 lượt, 200 token |
| Viết văn bản lặp | 122–123 token/s | 2 lượt, 256 token, nhờ đoán trước |
| Qwen3.6, đọc `docs_4000` | 1.317 token/s | 3 cặp, 17/12/2026 |
| RTX 4090, Linux, đọc `docs_4000` | 2.570 token/s | 23/12/2026 |
| RTX 4090, Linux, viết | 156–179 token/s | card chứa đủ expert, trước bản phác LM head |
| RTX PRO 4000 Blackwell 24 GB, Linux, đọc `docs_4000` | 2.752 token/s (2.654–2.766) | 5 lượt, 02/01/2027, container 24 GB RAM, card chứa đủ expert |
| RTX PRO 4000 Blackwell, Linux, viết | 129 token/s (128–130) | cùng phiên đo, 160 token; sau prompt 500 token là 140, trên văn bản lặp là 130 |
| RTX PRO 4000 Blackwell, Linux, đọc `docs_4000` với `--ram 8GiB` và `11GiB` | 2.435–2.477 token/s | RAM không chứa hết expert: lô dùng bản trên card và không đọc đĩa (`exp/ffn/flow.rs::card_first`, `session/late_stream.rs`); trước đó 730–820 |

**Các bước tăng tốc lớn nhất khi đọc.** Mỗi dòng là một phiên đo riêng, không nối các dòng với nhau.

| Thay đổi | Từ | Tới |
| --- | ---: | ---: |
| Tính dense theo lô | 99 | 316 |
| Gom hàng PLE cả lô, đọc song song | 209 | 292 |
| Residual, HC, attention theo lô, chép chồng lên lúc tính | 290 | 389 |
| Ghim RAM | 382 | 431 |
| Chép trước expert lớp kế | 786 | 863 |
| Chép trước hai lớp, lệnh nhỏ rời bộ chép PCIe | 1.068 | 1.307 |

**Các bước tăng tốc lớn nhất khi viết**

| Thay đổi | Kết quả |
| --- | --- |
| Chuyển residual, attention và chọn expert lên card (12/12) | 31 → 46 token/s |
| CPU và card tiếp sức trong một token | ×1,07–1,17 |
| Đoán trước nhiều token, văn bản lặp | 44 → 83, rồi 121–124 khi kiểm bằng tiếp sức |
| Bản phác LM head và lấp chỗ card chờ | ×1,04–1,08 |

So với llama.cpp b13171 cùng máy, cùng file, đo ngày 12/12: viết sau prompt 400 token 45,9 so với 29,1 token/s. Bảng đầy đủ ở [README](../README.md#detailed-benchmarks).

**Việc agent thật** (31/12/2026). OpenCode 2.6.7 làm ba việc nhỏ trên code Python, hai vòng xoay, mỗi việc có test ẩn chấm. Khoảng 22 GB RAM trống trước khi mở, mọi máy chủ nhận cùng tham số, không suy nghĩ, ngữ cảnh 32.768.

| Máy chủ | Tổng 6 lượt | Đạt | Đợi mỗi yêu cầu | Viết |
| --- | ---: | ---: | ---: | ---: |
| Strata 0.1.96, bản Q4 của nó, có MTP | 230 giây | 6/6 | 1,0 giây | 63 token/s |
| llmk, file của `llmk shrink` | 233 giây | 5/6 | 1,6 giây | 63 token/s |
| llmk, `Q4_K_M` | 424 giây | 6/6 | 2,4 giây | 45 token/s |
| llama.cpp b13171, tự chia lớp | 532 giây | 6/6 | 1,5 giây | 31 token/s |

Số token mỗi bên viết khác nhau (8.400 tới 12.400), nên tổng thời gian chỉ so được ở mức lớn. `Q4_K_M` chậm vì máy hụt RAM giữa chừng. Lượt trật là model quên một điều kiện của đề; llama.cpp cũng quên đúng điều đó ở một lượt thử. llmk còn thua Strata ở đọc nối vài trăm token sau mỗi lần gọi tool. Đo lại ngày 01/01/2027 sau khi lô ngắn được CPU gánh bớt, riêng việc sửa lỗi, llmk với file `shrink`: đợi trung bình 1,51 → 1,27 giây; lượt đọc khoảng 460 token 2,01 → 1,60 giây (Strata 1,52), khoảng 700 token 2,27 → 1,85 (Strata 1,60), 22 token vẫn 0,6 (Strata 0,4). Cũng ngày đó, sau khi phần nối tiếp ngắn đi theo lô tiếp sức: phát lại 8 yêu cầu đã ghi của một phiên OpenCode rồi thêm 8 lượt nối ngắn, ba vòng xen kẽ với bản 0.1.1, mỗi bản 30 lượt đọc 22–32 token. Đọc 0,52 → 0,39 giây, đợi tới mẩu trả lời đầu 0,62 → 0,49 giây (riêng lượt 22–23 token 0,64 → 0,50). Tốc độ viết và các lượt đọc dài hơn không đổi. Sau khi nấc nới K/V tính theo công thức (2.048 vị trí thay cho 256), cùng phép phát lại với 12 lượt nối ngắn, ba vòng xen kẽ, mỗi bản 42 lượt: đợi 0,478 → 0,466 giây, riêng lượt 20–25 token 0,499 → 0,476. Cả ba vòng bản mới đều nhanh hơn (2,5% tới 5,7%); đọc dài hơn và tốc độ viết nằm trong nhiễu. K/V giữ thừa trung bình thêm khoảng 37 MB VRAM, bằng 22 trong 3.057 ô expert.

**Cũng việc đó lúc máy hụt RAM** (01/01/2027). Một tiến trình khác giữ bớt RAM để máy còn 19 GB trống trước khi mỗi máy chủ mở. OpenCode làm việc sửa lỗi 6 lượt mỗi máy chủ, hai vòng xoay, mỗi lượt tối đa 5 phút.

| Máy chủ | Xong | Trung vị lượt xong | Đợi mỗi yêu cầu | Viết | RAM trống thấp nhất |
| --- | ---: | ---: | ---: | ---: | ---: |
| llmk 0.1.0, file `shrink` | 6/6 | 36 giây | 1,49 giây | 60 token/s | 0,9 GB |
| Strata 0.1.96, bản Q4 của nó, có MTP | 5/6 | 91 giây | 3,98 giây | 20 token/s | 3,6 GB |
| llmk ở `a4005ea`, file `shrink` | 3/6 | 63 giây | 5,56 giây | 15 token/s | 0,3 GB |

Mọi lượt không xong đều chạm mức 5 phút. Lượt của Strata là model lặp một lệnh gọi tool (28 yêu cầu), nên với 6 lượt thì số lượt xong của hai dòng đầu chưa cho thấy khác biệt. llmk ở `a4005ea` trả RAM 60 và 143 lần trong hai vòng, llmk 0.1.0 trả 3 lần mỗi vòng. Strata luôn chừa ít nhất 3,6 GB trống và viết 20 token/s, so với 63 khi đủ RAM. Khi đủ RAM, Strata vẫn đợi ít hơn mỗi yêu cầu (1,0 so với 1,27 giây).

**Phiên agent dài, trước và sau khi giữ VRAM dưới hạn mức của Windows** (02/01/2027, RTX 4060). Phát lại 20 yêu cầu của một phiên OpenCode đã ghi qua `llmk api`: ngữ cảnh lớn dần từ 2.500 tới 14.000 token, file `shrink`, `--ctx 32768`, hai vòng xen kẽ. Bản trước là `ef6ec2f`.

| | Đọc cả phiên | Viết cả phiên | Đọc, yêu cầu 13–20 | Viết, yêu cầu 13–20 |
| --- | ---: | ---: | ---: | ---: |
| Trước | 55,1 và 58,7 giây | 57,6 và 53,1 token/s | 189 và 154 token/s | 39,3 và 37,9 token/s |
| Sau | 29,1 và 29,8 giây | 63,0 và 62,6 token/s | 456 và 431 token/s | 61,0 và 59,5 token/s |

Bản trước lấp VRAM tới khi `cuMemGetInfo` còn 64 MiB. Trong một phiên, mức dùng vượt hạn mức ở 29 trên 157 lần đo (nhiều nhất 269 MiB), hạn mức tự đổi trong khoảng 6.854–7.049 MiB, và 131 CUDA Graph không được huỷ giữ thêm 675 MiB. Ở lô chậm, từng kernel chậm hẳn đi: `part_rows8_fast` mất 1.093 ms thay vì 117 ms cho 50 lần gọi, `mma_proj_t64` mất 2.915 ms thay vì 65 ms cho 330 lần gọi. Chừa 700 MiB bằng `LLMK_GPU_VRAM_LIMIT=6000` thì không còn lô chậm nào, dù RAM trống chỉ 1,5–2,3 GB, nên nguyên nhân là VRAM chứ không phải RAM. Với một prompt trên máy sạch (ba vòng xen kẽ, trước rồi sau): đọc 4.000 token 1.211–1.237 và 1.218–1.284 token/s, viết 300 token sau đó 64,0–65,7 và 63,1–64,6 token/s, viết sau prompt 400 token 123,8–125,5 và 120,5–121,5 token/s.

**gpt-oss** (31/12/2026, RTX 4060, viết 150 token sau prompt ngắn hoặc 100 token sau prompt dài; llama.cpp b13171 với `-ub 2048` trên cùng prompt 2.766 token):

| | llmk | llama.cpp |
|---|---|---|
| 120b, đọc 2.766 token | 153 token/s | 23 |
| 120b, đọc 78 token | 10,0 s | khoảng 30 s |
| 120b, viết | trung vị 128 ms, khoảng 7,5 token/s | 2,0–3,3 token/s |
| 20b, đọc 2.766 token | 732 token/s | 220 |
| 20b, viết | trung vị 29 ms | 26–28 token/s |

Bản 120b (59 GiB, trần 21 GiB RAM) dùng 144 expert 13,2 MB mỗi token; khoảng 18 cái phải đọc từ SSD, và CPU còn phải đợi chúng 47 ms. Mô phỏng trên router thật: card giữ expert theo tần suất và RAM không giữ bản trùng thì còn trượt 16,6, so với 22,6 khi chỉ có LRU trong RAM. SSD đạt 4,3 GB/s, nhưng chỉ còn 3,3–3,7 khi file đang được ánh xạ, nên mỗi lần đọc lấy trọn một ma trận. Chạy không ánh xạ lại không nhanh hơn, vì phải giữ thêm 1,7 GiB trong RAM. Trong RAM, mỗi ma trận nằm lệch đúng bằng chỗ của nó trong file, để ổ đĩa ghi thẳng vào mà không qua buffer (`session/spread.rs`): viết nhanh hơn khoảng 6%.

Expert được đọc bởi sáu luồng giữ sẵn (`session/early.rs`), mỗi luồng một ma trận. Trong lúc tính một lớp, `ffn/foresee.rs` đưa đầu vào MoE của lớp đó qua norm và router của hai lớp sau để đoán expert, rồi đọc sớm những expert đoán chắc. Đọc sớm mọi expert đoán được thì không lợi: một lớp trước, bốn expert đứng đầu trúng 78% số phải đọc nhưng kèm 0,33 lần đọc thừa cho mỗi expert đó, và lần đọc thừa tranh SSD với lần đọc đang cần. Chỉ lấy expert có điểm hơn hẳn (`SOON_GAPS`) và chừa một nửa số luồng cho việc gấp thì mỗi token bớt khoảng 11 ms. Expert đọc sớm nằm ngoài cache tới khi được dùng thật, và phần của mỗi expert được cộng theo thứ tự cố định, nên logits trùng từng byte dù đoán trúng hay trật và RAM nhiều hay ít. VRAM trống khác nhau thì logits vẫn có thể lệch ở mức làm tròn, vì card và CPU tính expert bằng hai cách. Trên bản 20b, KL so với FP32 là 0,00003 qua 150 token.

## Đã thử và bỏ

Đọc mục này trước khi thử một ý tưởng mới. Số là token/s trừ khi ghi khác.

**Chép và giữ expert**

| Ý tưởng | Kết quả | Vì sao |
| --- | --- | --- |
| Đoán expert lớp kế khi viết | 43,1 so với 43,4 | Chỉ 8 trên 41 lần tải trước dùng được |
| Đoán expert để nạp vào cache L3 | 39–47 so với 47–49 | Phủ được 66% lượt trượt nhưng tranh băng thông RAM |
| Nhận nhiều expert hơn, LRU, ưu tiên theo tần suất | trong nhiễu | Số lượt trượt đã sát đáy của dung lượng card |
| Cache card lớn hơn 1.664 → 2.432 ô | khoảng +2% | |
| Chép trước bằng chính luồng chép đang dùng | 759 → 716 | Chiếm bộ chép lúc card cần |
| Chép trước 3–4 lớp, hoặc hơn 128 expert | không hơn | Phải chép lại expert hay dùng |
| Chép trước hai lớp cho lô dưới 1.024 token | 135 token 1,29 → 1,65 giây, 500 token 1,89 → 1,82 | Chép cả expert mà lô không dùng |
| CPU nhận mọi expert dưới 10 hay 16 token của lô ngắn | 500 token 1,53 → 1,87 và 2,23 giây | Card phải đợi CPU |
| Chạy trước expert nào chép xong trước | 4,17 so với 4,12 giây | Khoảng chờ chỉ dời chỗ |
| Đổi thứ tự ghim RAM (bốn cách) | −1,3% tới dưới +1% | Như trên |
| Khoá phần RAM không ghim được | 45–48 so với 49–50 | Mất RAM trống mà không nhanh hơn |
| CPU nhận expert nguội của lô ngắn theo tỉ lệ 2 hay 3 lượt nhân mỗi expert phải chép | đọc 2,66 → 2,81 và 3,06 ms mỗi token | CPU và đường chép PCIe cùng đọc RAM |
| Chỉ mục LRU trên card | đọc +1,5%, viết văn bản lặp −1,6% | |

**Đoán trước token**

| Ý tưởng | Kết quả | Vì sao |
| --- | --- | --- |
| Lớp MTP của Qwen4, chạy trên card | 58,7 → 55,7 (hỏi đáp), 58,6 → 46,2 (kể chuyện) | Đoán đúng 45–84%, nhưng một lượt hai token tốn 1,9 lượt thường. Hai token liền nhau ít dùng chung expert |
| Luật đoán lỏng hơn | ×0,64–0,92 trên văn bản thường | Đoán sai đắt hơn đoán đúng được lợi |
| Tính mọi expert của lượt kiểm trên CPU | 22 so với 49 | |
| Gom token theo expert trong lượt kiểm | 41,5 → 41,2 ms | Expert trượt thường chỉ có một token dùng |
| Nối tiếp tới 200 token theo lô tiếp sức | 47 token: 0,50 → 0,82 giây | Lô tiếp sức tốn 15–17 ms mỗi token, lô lớn chỉ thêm 3,4 ms |
| Nạp cả đoạn JSON bắt buộc thành một lô | 14 token: 194 → 546 ms | Mỗi token có expert trượt riêng, CPU trả lời không kịp. Lô tối đa 7 token thì nhanh hơn đi từng token |

**Kernel và lịch chạy**

| Ý tưởng | Kết quả | Vì sao |
| --- | --- | --- |
| CUDA Graph riêng cho HC | +5%, +1%, −8% ở ba độ dài | Thay bằng băng ghi cả token |
| Vùng đệm ghim cho lệnh chép nhỏ | 44,2 → 36,2 | |
| Chia kernel ra hai stream | không nhanh hơn | |
| `cuStreamQuery` để đẩy lệnh sớm | bằng nền | |
| Trải vòng lặp GEMV | dưới 0,1 ms mỗi token | GEMV không còn nằm trên đường găng |
| HC FP16 không tách phần thấp | trượt cổng KL | |
| Chiếu DeltaNet bằng số nguyên 8 bit (`Gemm::Int8`) | đọc +5%, trượt cổng KL | 136 bước vượt trần, cho phép 60 |
| Các hàng liền kề đọc chung K/V trong attention thưa | chưa viết | 16 hàng liền kề nhìn số khối gấp 2,2–2,9 lần một hàng |
| Chiếu DeltaNet và attention bằng FP16 cộng dồn | bớt 41 ms, chạm trần lỗi | |
| Kernel attention riêng cho một token, mỗi warp 16 hàng thay vì 32 | dưới 0,7% | Đo rời nhanh gấp đôi; trong model thì băng thông VRAM quyết định |
| Chia attention của một token thành 24–96 khối, hoặc mỗi khối giữ mọi head K/V | trong khoảng nhiễu | Như trên |
| Bản phác LM head 1 bit | phải chấm lại 54.000–101.000 hàng | Sai số gấp 1,7 lần |

**Kiểu nén trọng số**

| Ý tưởng | Kết quả | Vì sao |
| --- | --- | --- |
| `hc_*_up` của Qwen4 nén lại từ trọng số gốc, mỗi mã 4 bit chọn một trong 16 mức không đều (T4, cùng cỡ Q4_K) | loss 2,755 → 2,663, nhưng đúng 279 so với 280 trên 342 lượt câu hỏi, toán và code | Chỉ 80 ma trận, 0,3% file; tốc độ bằng nhau mà thêm một kernel, một kiểu GGUF riêng |
| T4 cho expert | sai số 0,39% so với 0,53% của Q4_K; loss hơn 0,010 ± 0,008 | Expert ít nhạy: 20 ma trận `down` từ Q6_K xuống Q4_K loss cũng không đổi. Từ đó có `llmk shrink` |

**CPU, đĩa**

| Ý tưởng | Kết quả | Vì sao |
| --- | --- | --- |
| Ghim luồng CPU vào lõi | ×0,76–1,00 | Tranh lõi với luồng điều khiển card |
| Thêm luồng CPU | 8 ngang 12, từ 14 chậm hẳn | Hết băng thông RAM |
| Đọc hàng PLE không đệm | 105–120 so với 11 µs mỗi hàng | |
| Đọc hàng PLE bằng mmap | 290 so với 250 ms | |
| Hơn 48 luồng đọc hàng PLE | không hơn | |

**Cố ý không làm:** chạy Jinja của template; quy mọi trọng số dense về một kiểu (tốn VRAM hoặc đổi kết quả); chạy lại bằng đường khác sau khi đã ghi trạng thái; nới ngưỡng KL; phỏng theo cách làm của engine khác.

## Việc còn mở

- Đoán trước nhiều token chưa chạy cho hội thoại quá 16.384 token.
- Lúc trả RAM, câu trả lời còn dừng 0,2 tới 0,5 giây: trả trang và bỏ ghim chạy ngay trên luồng viết.
- Trả RAM trên Windows dựa vào việc trang đã `MEM_RESET` được giữ như trang thường sau khi ghi lại. Tài liệu của Microsoft không nói rõ điều này; mới kiểm bằng một phép thử ép thiếu RAM trên Windows 11. Hàm vô hướng `f32_to_f16` cố ý làm tròn số dưới chuẩn theo GGML, khác F16C.
- `LLMK_PROFILE` ở đường tiếp sức chỉ in `relay_ms`, nên `ref/decode_cache_check.py --profile` có thể không đọc được. Suy từ code, chưa chạy.
- Các hằng chỉnh theo RTX 4060 (số luồng đọc PLE, cỡ cửa sổ, số expert chép trước) chưa đo trên card lớn. `llmk tune --costs` đã đo `R`, `c`, `a`, `b`, `F` trên RTX 4060 và RTX PRO 4000 Blackwell 24 GB.
- Nhóm `kl` chỉ chạy được trên máy đã lấy mã FP32.
- `WDDM_SPARE` mới đo trên một máy (RTX 4060, Windows 11, đang mở trình duyệt và IDE). Chưa biết hạn mức VRAM lên xuống bao nhiêu trên máy khác. Linux không dùng khoảng chừa này, và chưa đo ở đó.
- Giữ VRAM dưới hạn mức làm cache expert nhỏ đi 5–13%: trong phép đo một prompt, viết chậm đi 2–4%.
- Chưa đo: đọc không đệm khi mở model trên ổ quay, Qwen3.6 sau 17/12.
- Card trước Ampere, nhiều card, ảnh, NFC.

## Nguồn gốc và tài liệu cũ

llmk bắt đầu từ ý tưởng một kernel riêng cho LLM trên Linux, viết bằng C, lấy cảm hứng từ [llm.asm](https://github.com/alesha-pro/llm.asm): tốc độ bằng băng thông RAM chia cho số byte đọc mỗi token, nên phải giảm byte, dùng hết băng thông, hoặc gộp nhiều token vào một lượt. Bản Rust giữ các ý chính: expert đọc từ SSD, planner chia tầng nhớ, đoán nhiều token, API chuẩn OpenAI. Kernel tự boot, driver NVMe riêng, Vulkan và model 80B chưa bao giờ được làm.

Ngày 24/12/2026, 50 file nhật ký và kế hoạch được gộp vào hai trang này. Bản đầy đủ, gồm số đo từng lượt và lý do từng quyết định, còn ở commit `ddd56b2`: [xem trên GitHub](https://github.com/pudo58/llmk/tree/ddd56b2/docs), hoặc `git show ddd56b2:docs/PREFILL_1200.md`.
