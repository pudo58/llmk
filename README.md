# llmk

CPU inference runtime for Qwen4 MoE. The planner decides what stays in RAM before the decode graph runs. This is not a llama.cpp clone.

Runtime suy luận CPU cho Qwen4 MoE, thiết kế planner trước. Forward thật nằm ở `llmk-qwen4`. `Session::step_token` trong `llmk-core` cố ý trả `ForwardPending`.

## Crate

| Crate | Vai trò |
| --- | --- |
| `llmk-core` | GGUF, planner, cache expert, probe băng thông |
| `llmk-cpu` | GEMV CPU, dot kiểu llama.cpp, pool luồng |
| `llmk-qwen4` | Đồ thị decode Qwen4 và greedy |
| `llmk-cli` | Lệnh `llmk` |

## Lệnh

```text
llmk probe [--ssd-file-mib 1024]
llmk tensors --model MODEL
llmk plan --model MODEL --ram 24GiB [--state 256MiB] [--ssd-file-mib 1024]
llmk run --model MODEL --ids-file IDS --ctx 4096 --max-new 128 --ram 24GiB [--state 256MiB]
llmk bench --model MODEL --ids-file IDS --ctx 4096 --max-new 128 --ram 24GiB [--state 256MiB] [--json]
```

`probe` in băng thông RAM một luồng và nhiều luồng, cùng đọc đĩa tuần tự và ngẫu nhiên. Planner dùng RAM nhiều luồng và tốc độ đọc ngẫu nhiên. File thử SSD mặc định 1 GiB.

## Kiểm tra

```text
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

Mốc 7 cần file GGUF Q4_K_M ngoài repo. Test `greedy_128_matches_llamacpp_fixture` đang `#[ignore]` và chỉ chạy khi có `LLMK_GGUF` cùng `ref/fixtures/greedy_128_ids.txt`. Tiêu chí khớp ghi trong `ref/LLAMACPP_BASELINE.md`.

Định lý và kế hoạch nằm trong `docs/`. Fixture và baseline nằm trong `ref/`.
