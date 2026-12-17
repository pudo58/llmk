# Baseline llama.cpp (mốc 7)

So sánh **128 token greedy** với cùng file GGUF Q4_K_M, MTP tắt.

## Yêu cầu máy

- File model (~36 GB) theo `llmk plan`.
- RAM đủ theo cùng `--ram` đã `can_run: yes`.

## Lệnh tham chiếu

Commit llama.cpp **`d521ac526c4a`** (2026-12-10), backend CPU. KV cache f32 để bớt một nguồn lệch số. Prompt là token id, MTP tắt.

```text
llama-cli -m Qwen4-35B-A3B-Q4_K_M.gguf ^
  --ctx-size 4096 ^
  -ngl 0 ^
  -t <threads> ^
  --temp 0 ^
  --seed <seed> ^
  -ctk f32 -ctv f32 ^
  --simple-io ^
  -p "<prompt token id>"
```

Ghi `-t`, `--seed`, prompt dạng token id, rồi danh sách 128 id. Fixture lớn để ngoài repo; trong repo chỉ checksum và đường dẫn. Test đọc `LLMK_QWEN4_GGUF` hoặc `LLMK_GGUF`.

## Tiêu chí khớp

### Vì sao không đòi trùng từng id

Decode thật lượng tử hoá activation sang Q8_K trước mỗi GEMV, như llama.cpp CPU (`ActMode::LlamaCompat`). Activation có outlier lớn (amax/rms 15–89), nên mỗi GEMV lệch 0,4–1,8% so với activation f32. Sai số này cộng qua khoảng 400 GEMV mỗi token và qua state DeltaNet.

Đo trên `Qwen4-35B-A3B-Q4_K_M.gguf`, prompt 12 token (2026-12-12):

| Nhiễu | `LlamaCompat` | `LLMK_ACT_F32=1` |
|---|---|---|
| 1 ulp ở embedding token đầu | logit không đổi | lệch ~1e-5 |
| sigmoid vector ↔ scalar (lệch ≤ 2 ulp) ở mọi lớp | logit top-1 lệch 0,22; residual cuối lệch 6–24% | lệch < 1e-5 |
| GEMV AVX2 ↔ scalar (`LLMK_FORCE_SCALAR=1`) | logit top-1 lệch 0,11 | — |
| `LlamaCompat` ↔ `LLMK_ACT_F32=1` | logit top-1 lệch 0,12; residual cuối lệch 18–43% | — |

Hiệu chỉnh τ: lấy 128 id greedy của llmk `LlamaCompat` (prompt `9707`) làm fixture, rồi chạy test teacher-forced với `LLMK_ACT_F32=1`. Hai bản cùng đúng này trùng top-1 ở 115/127 bước (90,6%). Ở 12 bước lệch, id của fixture cách top-1 từ 0,017 đến 1,107 logit; 4 bước vượt 0,75.

Nhiễu cỡ ulp chỉ cần lật vài phép làm tròn Q8 là logit dịch 0,1–0,55. llama.cpp có `expf` vector, thứ tự cộng SIMD và cách chia luồng riêng, nên hai bản cài đúng vẫn chọn khác nhau ở các bước mà top-1 và top-2 gần nhau. Ví dụ đã gặp: một bước có khoảng cách top-1/top-2 là 0,015. Từ đó greedy tách sang hai chuỗi khác nhau. Vì vậy:

- So **teacher-forced**: đưa đúng chuỗi id của llama.cpp vào llmk, xét từng bước riêng. Một lần lệch không kéo theo các bước sau.
- Ngưỡng tính theo **logit tuyệt đối**, không theo sai số tương đối, cũng không theo ε = 1e-3.

### Tiêu chí

Gọi `ℓ` là logit của llmk ở bước *i*, sau khi đã nạp `ids[0..=i]` của llama.cpp. Gọi `a = ids[i+1]` là id llama.cpp chọn.

1. **Mọi bước**: `max(ℓ) − ℓ[a] < τ`, với **τ = 1,5**. Id llama.cpp chọn phải nằm trong vùng nhiễu Q8 quanh top-1 của llmk. Lần hiệu chỉnh ở trên đo được tối đa 1,11, còn lại là biên.
2. **Tỷ lệ trùng**: số bước có `argmax(ℓ) == a` phải ≥ 85%. Lần hiệu chỉnh đạt 90,6%. Ngưỡng này bắt lỗi graph làm lệch đều mà mỗi bước vẫn dưới τ.
3. **Logits 4 bước đầu** (khi fixture có top-32 `(id, logit)` của llama.cpp): `|ℓ[id] − logit_llama[id]| ≤ 1,0` trên cả 32 id, trung bình ≤ 0,3.
4. Bước nào trượt tiêu chí 1, chạy lại llmk với `LLMK_ACT_F32=1` (activation f32, ổn định tới ~1e-5):
   - Nếu llmk F32 cũng cho id khác `a`, và cách `a` hơn τ: lỗi graph hoặc kernel. Tìm theo lớp.
   - Nếu llmk F32 gần `a`, chỉ `LlamaCompat` xa: lỗi nằm ở đường lượng tử hoá activation (`quantize_row_q8_k`, dot Q8_K).

`LLMK_FORCE_SCALAR=1` không còn là bước phân xử: GEMV scalar và AVX2 khác nhau ở thứ tự cộng, bản thân điều đó đã làm logit lệch ~0,1.

### Hồi quy nội bộ

Dùng `LLMK_ACT_F32=1` khi so hai bản build llmk với nhau. Ở chế độ này, thay đổi cỡ ulp chỉ làm logit lệch ~1e-5. Lệch lớn hơn 1e-3 là dấu hiệu thay đổi thật trong graph. `LlamaCompat` không dùng được cho việc này: một tối ưu đúng (sigmoid vector) cũng đã đổi chuỗi id từ token sinh thứ 4.

## Kiểm tra llmk

Fixture `ref/fixtures/greedy_128_ids.txt` là 128 id llama.cpp sinh ra: id đầu là prompt, 127 id sau là greedy. Tự thêm sau khi chạy baseline.

Test teacher-forced đọc fixture, đưa từng id vào llmk và kiểm tiêu chí 1–2. Khi chạy, test in từng bước lệch kèm `max(ℓ) − ℓ[a]`.

```text
set LLMK_GGUF=C:\...\Qwen4-35B-A3B-Q4_K_M.gguf
cargo test --release -p llmk-decoder --test llamacpp_greedy_128 -- --ignored --nocapture
```

`LLMK_RAM` (byte) đổi trần RAM, mặc định 24 GiB. `llmk run ... --max-new 128` vẫn dùng để xem chuỗi greedy tự do, nhưng chuỗi đó được phép tách khỏi fixture sau bước lệch đầu tiên.

## Test Rust (bỏ qua trong CI)

`llmk-decoder/tests/llamacpp_greedy_128.rs`: `#[ignore]`; đặt `LLMK_QWEN4_GGUF` hoặc `LLMK_GGUF` trỏ file thật.
