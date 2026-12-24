# Thiết kế: model MoE mới dùng được đường chạy nhanh ngay từ đầu

**Đề xuất:** tách đường chạy nhanh của llmk thành bốn khối dùng chung. Đó là bộ đọc model, kế hoạch trọng số, kế hoạch chạy và lịch chép expert, nối với nhau qua một bảng mô tả model theo từng lớp. Khi đó thêm một model MoE mới gồm một bộ đọc và một bảng mô tả. Chỉ phép tính thật sự mới mới cần kernel mới. Việc tách chia thành 8 patch nhỏ, mỗi patch giữ Qwen4 trùng byte.

Bản thiết kế này dựa trên nhánh Qwen3.6 (`claude/determined-golick-d24bee`, đến `d9e4a44`). Đường dẫn file dưới đây tính từ `crates/llmk-qwen4/src/` của nhánh đó; `core/` là `crates/llmk-core/src/`. Ý kiến độc lập của astra (GPT 6.3, mức high) nằm ở `v3_1213/gpt/arch-40.md`. Các chỗ trích từ đó được ghi rõ.

## Qwen3.6 cho thấy gì

Đường CPU từng token chạy Qwen3.6 ở 14,4 tok/s. Đưa sang đường theo lô của Qwen4 thì đạt 1.278 tok/s (`docs_4000`, trung vị 3 lượt), nhanh hơn Qwen4 (khoảng 1.050) vì không có PLE, HC hay indexer. Để có kết quả này phải làm bốn việc. Bốn việc đó chính là những chỗ đường nhanh đang gắn chặt với Qwen4:

| Việc đã làm cho Qwen3.6 | Loại khác biệt | Trong thiết kế chung |
|---|---|---|
| Luồng residual đơn biểu diễn thành HC=1, inject 0, gain 1 (`gpu/drv/plain.rs`) | Cấu trúc residual | Tham số của bảng mô tả |
| Cổng DeltaNet và gated RMSNorm dùng SiLU thay sigmoid (kernel 86, 87) | Hàm cổng | Tham số của phép DeltaNet |
| Nối `attn_qkv` với `attn_gate`, `ssm_beta` với `ssm_alpha` lúc nạp lên card | Bố cục tensor | Kế hoạch trọng số |
| Dense Q8_0 giải sang F16 khi ghim | Kiểu lượng tử | Kế hoạch trọng số; kernel Q8_0 để sau |

Cả bốn việc hiện được bật bằng cách hỏi tên kiến trúc. Ví dụ `ExpConfig::plain()` trả `arch == Arch::Qwen35Moe` (`exp/config.rs:61-64`), và hàm này quyết định luôn cả residual lẫn hàm cổng. Với model thứ ba, mỗi chỗ như vậy lại phải sửa tay.

## Ba hướng ban đầu, sau ý kiến của astra

Claude đề xuất ba hướng. Astra đồng ý cả ba nhưng sửa hai chỗ, và tôi nhận cả hai.

1. **Tách lịch chép expert khỏi model.** Hai bên đồng ý. Astra chỉ rõ thêm ranh giới: đọc SSD và cache RAM ở lại `core/session`, ghim RAM ở lại `gpu/rt`; phần tách ra là quyết định chép expert nào và chép lúc nào. Có một điểm phụ: prewarm hiện chỉ chạy trong lúc chờ PLE sau lớp 0 (`exp/forward/chunk.rs:272-312`), nên model không có PLE không được hưởng. Mặc định tắt prewarm cho model đó cho tới khi đo được một khoảng chờ khác để chèn vào.
2. **Chuẩn hoá bố cục, không chuẩn hoá kiểu lượng tử.** Đây là chỗ sửa của astra. Ép mọi dense về F16 tốn 2 byte mỗi trọng số thay vì 1,06 của Q8_0, và lấy mất ô expert trên card. Lượng tử lại thì làm đổi số. Vì vậy chỉ thống nhất thứ tự và cách nối tensor; mỗi kiểu (Q4_K, Q6_K, Q8_0, F16, F32) giữ nguyên và chọn kernel theo kiểu. Qwen3.6 chứng minh điều này: dense F16 chiếm 3,65 GiB nên chỉ còn 1.916 ô expert, và gen chỉ đạt 20,8 tok/s so với 42 của Qwen4.
3. **Bảng mô tả theo lớp, mỗi khác biệt là một trường riêng.** Hai bên đồng ý. Astra nhấn mạnh phải tách từng khác biệt thành trường riêng: residual, hàm cổng và indexer không được dồn vào một cờ "model này là gì" như `plain()` hiện nay.

## Chỗ vướng lớn nhất: router cố định 256/8

Đây là phát hiện quan trọng nhất của astra, và tôi đã kiểm lại trong code. `chunk_ready` chỉ trả `true` khi `experts == 256 && top_k == 8` (`exp/ffn/chunk.rs:5-8`). Nếu sai, `ExecPlan::load` tắt `gpu_route`, kéo theo HC theo lô, DeltaNet theo lô, PLE theo lô và combine (`exp/plan.rs:95-116`). Tức là một MoE 128 expert dùng 4 sẽ rơi về đường từng token, dù attention và DeltaNet của nó chạy được trên card.

Con số 256/8 còn nằm ở nhiều chỗ khác:
- kết quả router cố định 8 ID, 8 trọng số, 8 cờ trúng;
- cache decode dùng ID 8 bit;
- bảng trên card có cỡ 64 × 256;
- shared expert bắt buộc có cổng và cùng độ rộng.

Astra liệt kê đủ chỗ ở mục "Chỗ tốn công nhất". Cả Qwen4 và Qwen3.6 đều 256/8, nên chưa model nào vấp phải. Nhưng đây là rào cản đầu tiên với họ MoE khác.

Các chỗ vướng khác, xếp theo công giảm dần:
1. **Kernel và trạng thái:** DeltaNet dense và attention theo lô đòi đúng một bộ kích thước (16/2 head, chiều 256, hidden 2048).
2. **Bố cục và ngân sách:** core coi mọi lớp ngoài MTP là MoE. Model có vài lớp FFN dense ở đầu sẽ làm `expert_layout` trả `None` (`core/plan/file.rs:124-139`).
3. **Nhận diện file:** tên kiến trúc liệt kê rải ở core và decoder. Model dùng chung embedding với lớp output sẽ vướng yêu cầu có `output.weight` riêng.

## Bốn khối và bảng mô tả

```
GGUF ─► Bộ đọc model ─► ModelSpec ─┬─► Kế hoạch trọng số ─► ghim / nạp card
                                   ├─► Kế hoạch chạy (từng phép, prefill và decode)
                                   └─► Lịch chép expert ─► gpu/rt (địa chỉ, DMA)
```

**Bộ đọc model** (mỗi kiến trúc một bộ): đọc metadata GGUF, ánh xạ tên tensor, trả `ModelSpec` *trước khi* core tính RAM và VRAM. Hiện `Session::open` lập catalog trước khi biết model là gì (`core/session/mod.rs:265-282`). Đổi thứ tự này thì RAM, VRAM và preload dùng đúng danh sách lớp MoE thật.

**ModelSpec**, gồm các trường:
- **Toàn model:** hidden, vocab, embedding và lớp output (riêng hay dùng chung), epsilon, residual (`Single` hoặc `Hc { count, rank }`), PLE và ngram (có hay không).
- **Mỗi lớp:** thứ tự norm và cộng, rồi một trong hai loại:
  - Attention: số head Q/KV, chiều head, có cổng hay không, kiểu RoPE, có indexer hay không.
  - DeltaNet: số head QK/V, cỡ state, conv, hàm cổng (`Sigmoid` hoặc `Silu`).
- **FFN của mỗi lớp:**
  - Dense: độ rộng, activation.
  - MoE: E, k, hàm tính điểm, cách phá hoà, chuẩn hoá trọng số, activation, độ rộng, shared expert và cổng của nó.

Phần tính toán riêng của từng phép (hash PLE, chọn khối sparse, cập nhật state) vẫn nằm trong module của phép đó, không đưa vào bảng.

**Kế hoạch trọng số:** mỗi tensor ghi vai trò, lát nguồn, kiểu nguồn và kiểu đích, stride, căn lề, số byte. Chỉ nối khi cùng kiểu, cùng số cột và đúng biên khối. Dùng một kế hoạch chung cho cả dự toán VRAM lẫn lúc ghim. Astra thấy kế hoạch dense hiện chỉ xét ba kiểu chính nên có thể sót tensor khác kiểu (`exp/weights.rs:242-261`, `gpu/layout.rs:80-109`).

**Kế hoạch chạy:** chọn cách chạy prefill và decode cho từng phép sau khi đã biết bố cục thật. Phép nào khớp kernel chuyên biệt thì dùng kernel đó. Không khớp thì dùng đường dự phòng cho riêng phép đó, không tắt cả lô. Ví dụ: router không phải 256/8 thì chiếu cả lô trên card, kéo logits router về CPU chọn top-k, rồi đưa (token, expert, trọng số) vào `miss_plans` như một lô toàn trượt. Kiểm khả năng chạy trước khi ghi KV hay state. Nếu lỗi xảy ra sau khi đã ghi thì dừng chuỗi, không chạy tiếp.

**Lịch chép expert:** nhận danh sách expert có thứ tự, ngân sách ô và các mốc có thể chép. Lịch quyết định giữ expert nào và chép lúc nào; `gpu/rt` lo địa chỉ và đợi DMA. Giữ nguyên `MissJob`, `ExpertHold`, `CopyGuard`, thứ tự cộng (phần nguội trước phần nóng) và dấu LRU, để Qwen4 vẫn trùng byte.

## Lộ trình

Theo đề xuất của astra, tôi đổi thứ tự một chỗ: router 128/4 để cuối và chỉ làm khi có model thật cần. Patch dời code và patch đổi phép tính luôn tách riêng (`docs/QUY_TAC_CODE.md`).

| # | Patch | Công (ngày) | Rủi ro chính |
|---|---|---:|---|
| 0 | Đếm số lần mỗi phép chạy trên card hay rơi về CPU, cạnh `LLMK_PLAN` | 1–2 | Thấp; không thêm đồng bộ |
| 1 | Tách hàm cổng, residual, indexer khỏi tên kiến trúc; PTX giữ nguyên | 1–2 | Thấp; chọn nhầm cổng ở decode |
| 2 | Bộ đọc cho Qwen4 và Qwen3.6 trả `ModelSpec` trước `Session::open` | 2–3 | Vừa; đếm nhầm lớp MTP hoặc số ô |
| 3 | Kế hoạch trọng số chung cho nối và ghim | 1–2 | Vừa; sai thứ tự hàng |
| 4 | Router đọc đúng k mục qua lát mượn, giữ định dạng 256/8 bên trong | 1–2 | Vừa; lệch ID, cờ trúng hoặc LRU |
| 5 | Tách lịch chép khỏi FFN, giữ nguyên điểm gọi | 2–3 | Cao; nhả ô sớm hoặc đổi thứ tự cộng |
| 6 | Bật lô theo khả năng từng phép thay vì một cờ chung | 1–2 | Cao; đồng bộ thừa hoặc ghi state hai lần |
| 7 | Router dự phòng cho E/k khác, thử với 128/4 | 2–3 | Vừa; sai chuẩn hoá hoặc phá hoà. Chỉ làm khi có model cần |

Tổng khoảng 11–19 ngày công cho một người, chưa tính thời gian chờ máy. Có thể giao xen kẽ giữa Claude, astra và Neon như các vòng tối ưu trước, mỗi bên làm một patch trong bản sao riêng.

## Điều kiện ghép mỗi patch

- **Qwen4:** nghiệm thu `run_acc.sh` 0/14 lệch, m5 trùng 12/12.
- **Qwen3.6:** với patch chỉ dời code, dump logits CPU và GPU phải trùng byte với mốc `d9e4a44`. Số phép rơi về CPU (đếm ở patch 0) không được tăng.
- **Tốc độ:** A/B xen kẽ có cổng RAM (≥ 22 GB trống), ít nhất 5 cặp sạch. Astra đề nghị chặn khi trung vị tỷ lệ mới/cũ dưới 98%. Máy này hiện nhiễu khoảng ±5% khi các ứng dụng chiếm RAM, nên phải đủ cặp sạch thì ngưỡng 98% mới có nghĩa.
- **Quy tắc code:** fmt, clippy `-D warnings`, test, kiểm ARM, `ref/limits.py` 0/0/0/0.

## Kiểm một model mới tự động

Đề xuất của astra, tôi giữ gần nguyên:
1. Mỗi model có một bản ghi gồm SHA của GGUF, tokenizer, phiên bản tham chiếu độc lập và đường chạy mong đợi (phép nào phải chạy trên card).
2. Bộ chạy chung tự sinh các ca:
   - prompt ngắn, lô lẻ, hai phía ngưỡng context;
   - cache nóng và lạnh, reset, chia prompt.
   Mỗi ca so CPU với tham chiếu, rồi GPU với CPU, và ghi bước đầu tiên lệch.
3. Nếu bộ đếm ở patch 0 báo một phép rơi khỏi đường lô dự kiến thì đánh trượt, dù logits đúng.

Ngưỡng astra đề xuất cho decode là trùng top-1 và |Δlogit| lớn nhất dưới 0,05. Cho prefill là trùng top-1, trùng ID greedy và KL lớn nhất tối đa 0,0005 (theo `ref/prefill_check.ps1`). Đây mới là đề xuất. Ngưỡng chính thức phải được người dùng duyệt trước khi dùng, và không nới theo kết quả. Qwen3.6 cho thấy cần quy định trước cách xử lý những chỗ hai token gần ngang nhau: nhánh hiện trượt 95/96 ở prompt ngắn vì đúng một chỗ như vậy.

## Tình trạng

Nhánh Qwen3.6 đã vào `main` (`37883bf`). Patch 0 đến 4 đã làm:

- **Patch 2:** `llmk-core/src/spec.rs` thêm `Arch` và `ModelSpec`. `gguf::open` đọc `ModelSpec` một lần ngay sau metadata, trước khi phân loại tensor MTP, và lưu trong `GgufIndex::spec()`. Kế hoạch RAM (`plan_file`, `plan_token_estimate`), catalog expert, cỡ ô expert trên card (`gpu::layout::expert_slot`), lựa chọn đường `exp` trong decoder và `ExpConfig::load` đều đọc từ đây, không còn tự liệt kê tên kiến trúc. Patch chỉ dời code: mỗi trường vẫn dò độc lập qua bốn tiền tố như cũ, MTP vẫn theo quy tắc riêng (astra chặn bản đầu vì chốt một tiền tố cho mọi trường, làm đổi kết quả với file trộn tiền tố; review `v3_1213/gpt/review-42.md`, `review-43.md`). Dò theo đúng tên kiến trúc sẽ là patch đổi hành vi riêng. Stack cũ (`model.rs`, `stack_map.rs`) chưa chuyển. Dump Qwen3.6 (GPU ba prompt và CPU), dump Qwen4 và các dòng kế hoạch bộ nhớ trùng bản trước.
- **Patch 3:** `gpu/weight_plan.rs` lập kế hoạch cho mọi ma trận dense ghim lên card: tensor nào, nối với tensor nào (`JOIN_SUFFIXES`), byte nguồn, dạng trên card (`DevForm`: f32, Q4_K, Q6_K hoặc giải sang f16) và số byte. Dự toán VRAM (`vram_layout`) cộng số byte của kế hoạch, còn lúc ghim (`ExpertCache::pin`, phần chép tách sang `rt/cache/pin.rs`) làm đúng dạng kế hoạch chọn và báo lỗi nếu byte thật khác byte nguồn, nên hai bên không lệch được. Chỉ nối khi cùng kiểu, cùng số cột và tensor đầu hết đúng biên khối. Q4_K/Q6_K lệch số khối báo lỗi ngay lúc lập kế hoạch thay vì dự toán một đằng rồi ghim lỗi. Với GGUF qua bộ đọc hiện tại thì tập ma trận, thứ tự hàng, dạng và số byte không đổi (astra review `v3_1213/gpt/review-44.md`). Việc để sau: kế hoạch chạy `dense_delta` (`exp/plan.rs`) vẫn suy từ kiểu nguồn, nên đọc `then` và `form` của kế hoạch này.
- **Patch 4:** `exp/ffn/routed.rs` thêm `Routed`, lát mượn `k` ô đầu (`cfg.top_k`) của khối kết quả router trên card. Khối vẫn giữ định dạng 25 từ `[id; 8] [trọng số; 8] [trúng; 8] [..]` (`ROUTE_SLOTS`, `ROUTE_WORDS` trong `llmk-consts`). Mọi chỗ đọc ID, trọng số và cờ trúng ở prefill (`chunk`, `miss`, `chunk_ffn`) và decode (`step`, `decode_cache`) đi qua lát này theo thứ tự ô, nên thứ tự trượt, thứ tự cộng và dấu LRU giữ nguyên. Bảng dự báo decode (G1) ghi số ô có nghĩa, để đuôi lát ngắn không thành phiếu cho expert 0 (astra nêu ở `review-45.md`). Đường lô vẫn chỉ bật với 256/8 (`chunk_ready`); router dự phòng cho E/k khác là patch 7.
- **Đổi tên crate:** `llmk-qwen4` thành `llmk-decoder`, module `llmk_consts::qwen4` thành `llmk_consts::decoder` (tên do astra đề xuất ở `review-45.md`). Chỉ đổi đường dẫn và định danh crate; tên model thật (`qwen4exp`, khoá `qwen4.*`, `LLMK_QWEN4_GGUF`) giữ nguyên. Đường dẫn ở dòng đầu tài liệu này trỏ vào nhánh cũ nên giữ tên cũ.
- **Patch 5 (theo thiết kế của astra ở `v3_1213/gpt/design-47.md`):** tách thành 6 bước 5a–5f, mỗi bước trùng byte. Module mới `exp/copy_plan/` giữ quyết định thuần (không `Session`, không gọi GPU); `ffn`/`forward` vẫn giữ thời điểm chạm, chép, đợi DMA và tài nguyên. **5a:** `copy_plan/heat.rs` (`Heat`: đếm expert cửa sổ cuối lô, chọn ứng viên đổi dấu LRU, danh sách làm nóng card/RAM cuối lô, điều kiện `keep_warm`, cắt đuôi `hot_tail`/`ram_tail`). **5b:** `copy_plan/admit.rs` (`Admission`, ghost, `insert_budget`, `admit_window`, `admit` trả `Take/Skip/Stop` cho cả ba vòng nhận expert trượt; nhánh G1 để nguyên tới 5c). **5c:** bảng dự báo decode chuyển nguyên sang `copy_plan/g1.rs` (hằng `HISTORY` sang `llmk_consts::decoder::exp::copy_plan::g1`). **5d–5e:** `copy_plan/ahead.rs` (`fixed_copy`: điều kiện chung của PF48 và nạp sẵn, hỏi theo thứ tự cũ; `prefetch_keys`; `layer_keys` và `pick_step` cho vòng chọn nạp sẵn). **5f:** `copy_plan/miss.rs` (`miss_path` chọn CPU, chép thường hay chép gối GEMM, hỏi VRAM sau cùng; `x_contiguous`; `is_hot`). Rủi ro astra nêu là slot `Prewarm`/`Prefetch` có thể rò trên đường lỗi; việc này để patch riêng. Một lần chạy Qwen4 với `LLMK_GPU_G1=2` cho dump khác ở bản cũ, chạy lại 9 lần trên ba bản đều trùng: G1=2 có lệch hiếm giữa các lần chạy, có từ trước patch 5.
- **Patch 6 và 7 (thiết kế của astra ở `v3_1213/gpt/design-48.md`):** chia 6a–6c, 7a–7c. **6a:** `exp/plan/flags.rs` tính mọi cờ lô bằng hàm thuần `batch_flags(gpu, shape8, Toggles)`; test so với công thức cũ trên cả 1024 tổ hợp công tắc. `ExecutionPlan` thêm `prefill` (`Off`/`Fixed`) và `verify_chunk`, ba chỗ chặn ở `forward/prefill.rs` đọc hai cờ này thay cho `gpu_route`. Model khác 256/8 vẫn tắt mọi cờ lô. **7a:** `exp/ffn/router.rs` thêm `RouterSpec` (hàm điểm `Softmax`/`Sigmoid`, có chuẩn hoá top-k không) vào `ExpConfig`; hai bộ đọc đặt `softmax_norm()`. `select_row` thay thân `step::route`, trùng bit với đường cũ (test 7 cặp E/k). `pack_route` đóng gói k ID và trọng số vào khối 25 từ. Đường nhanh trên card đòi cả hình dạng 256/8 lẫn luật `softmax_norm`. **6b–6c:** model khác 256/8 (hoặc luật router khác) có lịch `Prefill::HostToken`: HC, PLE, indexer, DeltaNet, attention và combine vẫn theo lô với công tắc riêng, FFN mỗi token qua `ffn::step_dev` rồi combine ngay (`forward/chunk_ffn.rs::chunk_ffn_token`). Với 256/8, `LLMK_GPU_ROUTE=0` vẫn tắt cả lô như trước. Lượt kiểm (D5) chỉ có trên đường cố định. **7b:** lịch `HostRows` (mặc định khi HC theo lô và `LLMK_GPU_MOE_ROUTE_BATCH` bật): HC theo lô, chiếu router cả lô một lần (`try_gemv_rows_dev`, cùng kernel GEMV với decode), chọn top-k trên CPU, shared từng token qua `moe_routed_begin`, rồi đi đường expert trượt theo lô như A2 (`ffn/host_rows.rs`). Lớp nào card không nhận, hoặc cache RAM không chắc đủ `min(E, n·k)` ô cùng lúc (`ExpertCache::available`), thì lớp đó về `HostToken` và danh sách làm nóng cuối lô bỏ đi. Hai lịch này không dùng G1 (ID 8 bit, ngưỡng theo 8 ô), không nạp sẵn, và từ chối lô quá 65.535 token trước khi đổi residual. Sửa theo review của astra (`v3_1213/gpt/review-49.md`).

Kiểm bằng model thử cắt từ Qwen3.6 (`ref/sub/make_sub.py`: 8 lớp đầu, 128 expert đầu, k=4; bản 256/8 cùng cách cắt làm đối chứng). Với `docs_4000`, prefill 128/4 từ 176 tok/s (từng token) lên 810 (`HostToken`) và 1.900 (`HostRows`); 256/8 theo lô cố định là 6.000. KL hàng logits đầu so với đường từng token: `HostRows` 8,6e-5, `HostToken` 5,4e-5, 256/8 cố định 2,0e-5; top-1 trùng ở mọi hàng của `docs_4000`. Cache RAM 1,1 GiB (LRU): 548 tok/s, KL 4,7e-5. Kết quả lặp lại trùng byte. Chưa có model 128/4 thật, nên luật router của nó vẫn là giả định `softmax_norm`.

**Còn mở:** 7c (đưa shared và cổng của `HostRows` lên card theo lô thay vì từng token) chỉ làm khi có model thật cần. Lỗi có sẵn của đường lô cũng áp vào hai lịch mới: lần cấp SSM đầu của DeltaNet hết VRAM thì báo lỗi thay vì về từng token.
- **Patch 1:** bỏ `ExpConfig::plain()` và `enum Arch`. Thay bằng hai trường `residual` (`Hc`, `Single`) và `delta_gate` (`Sigmoid`, `Silu`), do bộ đọc từng model đặt. Indexer vốn đã theo dữ liệu (`indexer_dim`, `compress`, `Option<Indexer>`), nên không đổi. Còn một chỗ ghép ngầm do astra chỉ ra: `Residual::Single` chọn `load_plain`, mà `load_plain` đặt `ple: None`. Model một luồng có PLE sẽ cần tách chỗ này.
- **Patch 0:** `exp/path_stats.rs` đếm token × lớp của prefill theo bốn đường khối (`delta_batch`, `delta_2pass`, `attn_batch`, `token`) cộng số token bị trả về chạy từng token. In bằng `LLMK_PLAN=1` lúc đóng model. Trên Qwen3.6 với `docs_4000`, 30 lớp DeltaNet đi `delta_batch`, 10 lớp attention đi `attn_batch`, không token nào rơi về từng token. Chưa đếm riêng `tails_done`, GEMM QKV hay lõi attention chạy trên host. Tách thêm khi cần.
- **Dọn cờ đợt 4 (24/12/2026):** `exp/plan/flags.rs` và lịch `HostToken` đã bỏ. `ExecutionPlan::prefill` còn `Off`, `Fixed`, `HostRows`; các phép theo lô luôn chạy khi có card. FFN từng token chỉ còn là đường lùi của từng lớp trong `HostRows`.

## Việc còn mở

Chưa có việc mở. Lỗi lệch giữa các lần chạy của Qwen3.6 đã sửa, ghi ở mục dưới.

## Đã sửa: Qwen3.6 lệch giữa các lần chạy

**Triệu chứng.** Với cùng prompt, dòng logits của prefill luôn trùng, nhưng decode lệch từ một bước bất kỳ (|Δ| tới 0,46, argmax không đổi). `docs_2000` cho tới 4 dump khác nhau trong 6 lần chạy, kể cả khi cố định cache (`LLMK_GPU_PIN_RAM=0`, `LLMK_GPU_EXPERT_CAP=2048`, `LLMK_GPU_HC_MMA=0`).

**Nguyên nhân.** Decode tính expert trúng cache trên card và expert trượt trên CPU, rồi cộng hai phần theo thứ tự khác nhau. Vì vậy kết quả phụ thuộc expert nào đang nằm trên card. Bản dò cho thấy hai lần chạy chọn cùng 8 expert ở cùng lớp, nhưng một expert lúc trúng lúc trượt. Tập expert trên card khác nhau vì hai lẽ:
- Số ô cache dừng ở lúc VRAM thật chạm sàn. Mức trần 1916 tính ngay sau khi nạp trọng số dày, chưa trừ vùng làm việc của prefill và driver (khoảng 290 MB với Qwen3.6). Arena vì thế cạn VRAM ở 1.743–1.786 ô, tuỳ lần chạy.
- Expert còn trên card sau prefill tuỳ thời điểm chép xong (1.548–1.595 expert, hash khác nhau mỗi lần). Bước làm nóng chỉ ghi đè hết khi danh sách làm nóng dài hơn số ô.

Qwen4 không lệch ở nghiệm thu vì trần 2048 chạm trước sàn VRAM (còn khoảng 900 MB trống) và danh sách làm nóng dài bằng trần.

**Sửa.** `gpu::settle_decode`, gọi đầu `prefill_warm`:
- hạ sức chứa cache khi decode về `decode_cap`: VRAM trống lúc nạp trừ `RESERVE`, `SSM_BUDGET` và `DECODE_WORK` (512 MiB), làm tròn xuống bội 32 ô;
- chỉ giữ phần đuôi nóng nhất của danh sách làm nóng, vừa sức chứa đó, và gỡ mọi expert khác.

Bước làm nóng sau đó chỉ chạm hoặc nạp phần đuôi này theo thứ tự, rồi đợi chép xong. Tập và thứ tự LRU trên card vì thế chỉ còn phụ thuộc đầu vào. Làm nóng cả danh sách như trước cũng ra đúng trạng thái này, vì LRU chỉ giữ các khoá cuối, nhưng phải chép phần đầu rồi đẩy ra. Prefill giữ nguyên sức chứa cũ; lượt prefill sau (`reset`) lấy lại sức chứa đó.

**Kiểm.** Bản `ND1` (làm nóng cả danh sách), Qwen3.6:

| Prompt | Cấu hình | Lần chạy | Dump khác nhau |
|---|---|---:|---:|
| `docs_2000` | cố định cache | 6 | 1 |
| `docs_400` | cố định cache | 6 | 1 |
| `docs_2000` | mặc định (`LLMK_GPU_PIN_RAM=16`) | 4 | 1 |
| `docs_4000` | mặc định | 3 | 1 |

Cố định cache và mặc định cho cùng dump `docs_2000`. Bản `ND2` và `ND3` (chỉ làm nóng phần đuôi) cho đúng các dump đó (`9928fd15` với `docs_2000`, `14dcecaf` với `docs_400`). Qwen4: `lệch=0/14`, `m5 trùng 12/12` ở cả ba bản.

**Tốc độ.** `docs_4000`, `LLMK_GPU_PIN_RAM=16`, 64 token sinh, 3 cặp xen kẽ với `P01B` (mốc `f69d492`), mỗi lượt đợi RAM trống ít nhất 22 GB. Trung vị:

| Model | Prefill `P01B` → `ND3` | Sinh `P01B` → `ND3` |
|---|---|---|
| Qwen3.6 | 1.273 → 1.317 tok/s (+3,5%) | 21,15 → 20,57 tok/s (−2,7%) |
| Qwen4 | 1.054 → 1.074 tok/s (+1,9%) | 41,9 → 40,2 tok/s (−4%, một cặp ngược lại) |

Prefill nhanh hơn vì bước làm nóng bỏ được các lượt chép rồi đẩy ra. Sinh chậm hơn vì sức chứa khi decode nhỏ hơn: Qwen4 2.432 ô thay vì 2.719, số expert trúng card mỗi token giảm từ 248 xuống 240. Một lượt `ND3` Qwen3.6 sinh chỉ 14,8 tok/s, log không có lỗi; trung vị đã loại ảnh hưởng của lượt này.

Bản `ND2` chưa đợi chép xong: đồng hồ prefill dừng khi còn khoảng 1,9 GB đang chép, nên prefill trông nhanh hơn 5–6% còn sinh chậm đi tương ứng. `ND3` đợi chép xong trong prefill để số đo so được với các số cũ.
