# Baseline llama.cpp (mốc 7)

So sánh **128 token greedy** với cùng file GGUF Q4_K_M, MTP tắt.

## Yêu cầu máy

- File model (~36 GB) theo `llmk plan`.
- RAM đủ theo cùng `--ram` đã `can_run: yes`.

## Lệnh tham chiếu (commit llama.cpp chưa ghim)

Chưa có file GGUF trong repo, nên commit llama.cpp, `-t` và `--seed` để trống cho tới lần chạy baseline.

```text
llama-cli -m Qwen4-35B-A3B-Q4_K_M.gguf ^
  --ctx-size 4096 ^
  -ngl 0 ^
  -t <threads> ^
  --temp 0 ^
  --seed <seed> ^
  --simple-io ^
  -p "<prompt token id>"
```

Ghi commit llama.cpp, backend CPU, `-t`, `--seed`, prompt dạng token id, rồi danh sách 128 id.

## Tiêu chí khớp

1. Logits 4 bước đầu: cùng top-1, sai số tương đối logit < 1e-2 trên top-32 `(id, logit)` trong `ref/fixtures/`.
2. 128 id giống nhau. Nếu lệch ở bước *i*, chỉ chấp nhận khi khoảng cách logit top-1 và top-2 của llama.cpp ở bước đó < 1e-3 (ghi ε trong fixture), và báo lý do tới chỗ lệch.
3. Chạy `LlamaCompat`. Nếu lệch, chạy lại với `LLMK_FORCE_SCALAR=1` trước khi tìm lỗi trong graph.

## Kiểm tra llmk

```text
llmk run --model ... --ids-file ... --ctx 4096 --max-new 128 --ram ...
```

So từng id với file fixture `ref/fixtures/greedy_128_ids.txt` (tự thêm sau khi chạy baseline).

## Test Rust (bỏ qua trong CI)

`llmk-qwen4/tests/llamacpp_greedy_128.rs` — `#[ignore]`; đặt biến môi trường `LLMK_GGUF` trỏ file thật.