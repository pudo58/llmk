# Baseline llama.cpp (mốc 7)

So sánh **128 token greedy** với cùng file GGUF Q4_K_M, MTP tắt.

## Yêu cầu máy

- File model (~36 GB) theo `llmk plan`.
- RAM đủ theo cùng `--ram` đã `can_run: yes`.

## Lệnh tham chiếu (cập nhật commit khi nghiệm thu)

```text
llama-cli -m Qwen4-35B-A3B-Q4_K_M.gguf ^
  --ctx-size 4096 ^
  -ngl 0 ^
  --temp 0 ^
  --simple-io ^
  -p "<prompt tokens via --ids-file equivalent>"
```

Ghi lại `llama.cpp` commit / tag và danh sách 128 id in ra.

## Kiểm tra llmk

```text
llmk run --model ... --ids-file ... --ctx 4096 --max-new 128 --ram ...
```

So từng id với file fixture `ref/fixtures/greedy_128_ids.txt` (tự thêm sau khi chạy baseline).

## Test Rust (bỏ qua trong CI)

`llmk-qwen4/tests/llamacpp_greedy_128.rs` — `#[ignore]`; đặt biến môi trường `LLMK_GGUF` trỏ file thật.