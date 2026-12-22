# Decode chạy liền (`LLMK_GPU_FLOW`)

Trong một token decode, host xếp lệnh của mọi lớp rồi chỉ đợi card ở vài chỗ, thay vì đợi ở từng lớp. Kết quả trùng từng bit với đường thường trên Windows.

| Mức | DeltaNet và attention | MoE |
|---|---|---|
| không đặt | chạy liền trên mọi card | chạy liền khi card giữ đủ mọi expert |
| `0` | đợi host như trước | đợi host như trước |
| `1` | chạy liền | đợi host như trước |
| `2` | chạy liền | chạy liền dù card thiếu expert; expert trượt thì token báo lỗi. Chỉ để kiểm |

## Vì sao

Đường thường đợi card khoảng 95 lần mỗi token:

| Chỗ đợi | Số lần | Host cần gì |
|---|---:|---|
| MoE | 40 | ID expert router chọn, `inject` của HC, `x` cho expert trượt |
| DeltaNet | 30 | `beta` để tính sigmoid và softplus, `inject` |
| Attention | 10, hoặc 20 khi quá 2.048 vị trí | K/V mới cho bản sao trên host, `inject`; khoá indexer để chọn block |
| PLE, đầu ra, LM head | khoảng 5 | |

Trên L40 48 GB, mọi expert nằm trên card nên CPU không tính gì, vậy mà mỗi token vẫn mất khoảng 9 ms. Phần lớn là thời gian đợi này.

## Cách hoạt động

- **Cổng trên card.** Kernel `flow_gate` tính cổng DeltaNet (`g`, `beta`) và gain của HC. `exp` và `ln` tính ở f64 rồi làm tròn về f32. `expf` và `logf` của UCRT bằng đúng bản f64 làm tròn trên toàn miền dùng (đã so mọi giá trị f32), nên kết quả trùng bit với host. libc khác có thể lệch 1 ulp ở vài giá trị.
- **K/V về cuối token.** K, V và khoá indexer mới của từng lớp chép vào một buffer ghim. Host nối chúng vào bản sao KV sau lần đợi cuối. Quá 2.048 vị trí, host vẫn đợi khoá indexer ở mỗi lớp attention để chọn block.
- **Router không về host.** Kernel `moe_route` vốn đã tự tra bảng expert trên card. Kết quả của mọi lớp ghi vào một bảng, đọc một lần ở cuối token để kiểm mọi expert đã trúng và cập nhật LRU.
- **Nạp đủ expert.** Khi sức chứa decode đủ cho mọi expert, llmk nạp hết lên card lúc mở model, và nạp bù sau prefill nếu vùng tạm của lô đã đẩy vài expert ra. Qwen4-35B-A3B Q4_K_M cần khoảng 21 GiB cho expert và trọng số cố định, cộng vùng làm việc.

MoE chỉ chạy liền khi card giữ đủ expert, vì khi có expert trượt host phải biết router chọn gì để tính phần đó trên CPU. Card nhỏ hơn vẫn đi đường MoE cũ.

## Kiểm tra

- `flow_gate_matches_host_bits`: 800.000 cặp cổng trên bốn khoảng giá trị, lệch 0 bit so với công thức host.
- `flow_matches_the_waiting_path` (model thật, RTX 4060): so logits của chuỗi ID cố định, sau khi mọi expert của chuỗi đã trên card. Chuỗi ngắn (attention dense) và chuỗi 2.060 vị trí (sparse) trùng bit ở mức 1 và 2. Chuỗi vắt qua mốc 2.048 trùng bit ở mức 1.

```powershell
$env:LLMK_GGUF = 'model.gguf'; $env:LLMK_GPU_INSERT = '8'; $env:LLMK_GPU_ADMIT = '0'; $env:LLMK_GPU_G1 = '0'
cargo test --release -p llmk-decoder --test flow -- --ignored --nocapture
```

## Đo trên RTX 4060 8 GB

Card này giữ 2.376 trong 10.240 expert, nên MoE vẫn đi đường cũ; chỉ DeltaNet và attention chạy liền. So `LLMK_GPU_FLOW=1` với `0` trên cùng binary, chế độ tất định, 256 token sinh, các cặp xen kẽ thứ tự. Mọi cặp trùng 256/256 ID.

| Prompt | Cặp | Trung vị | Khoảng | Máy |
|---|---:|---:|---:|---|
| `docs_4000` | 6 | 1,072x | 1,039–1,098 | rảnh |
| `docs_400` | 3 | 1,100x | 0,916–1,119 | có tải |
| `docs_2000` | 3 | 1,175x | 1,096–1,180 | có tải |
| `rep400x10` | 3 | 0,951x | 0,861–1,024 | có tải |

Khi máy rảnh, decode `docs_4000` từ 39,6–40,9 lên 42,5–43,7 tok/s. Ba dòng sau đo khi ứng dụng khác đang dùng CPU và card. Lúc đó prefill (không đi qua đường mới) cũng chênh tới 20% giữa các lượt, nên ba dòng này chỉ để tham khảo. `rep400x10` cần đo lại khi máy rảnh.

Cổng nghiệm thu với mặc định mới: accept `LLMK_GPU_HC_MMA=0` lệch 0/14, m5 lệch 0/12.

Trên card chứa đủ expert (như L40 48 GB), MoE cũng chạy liền. Phần này chưa đo vì cần thuê card.

Code: `gpu/gen_flow.py`, `gpu/drv/flow.rs`, `gpu/rt/flow.rs`, `exp/forward/flow.rs`.
