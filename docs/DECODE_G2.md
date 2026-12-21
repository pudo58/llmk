# G2 — Sparse attention khi sinh token

Áp dụng trên đường GPU của Qwen4-35B-A3B khi vượt 2.048 vị trí, có indexer nén và bật cả `LLMK_GPU_ATTN` lẫn `LLMK_GPU_ATTN_SPARSE`. Với context ngắn, decode vẫn dùng attention dense. G1 tiếp tục quản lý cache expert độc lập.

| `LLMK_GPU_G2` | Đường chạy |
|---|---|
| 0 | GPU gom K/V trước split-K như G1. |
| 1 | Dùng kernel `part_rows` và `merge_rows` của prefill cho một hàng, đọc trực tiếp K/V. Giữ prefix trên card bằng hai lệnh DtoD khi tăng dung lượng KV. |
| 2 (mặc định, nay là đường duy nhất) | Như 1, tính K/Q indexer trước, đọc sớm qua bộ nhớ ghim, tính Q/K/V trên GPU trong lúc CPU chọn block. Dùng lại K indexer của bước đó. |

Đợt dọn cờ 3 (21/12/2026, `docs/DON_CO_LLMK.md`) bỏ biến `LLMK_GPU_G2`: decode luôn chạy mức 2. Lệnh đo bên dưới chỉ còn giá trị lịch sử.

Hai event trên cùng stream dùng chung một handle, lần đầu xác nhận bản đọc indexer, lần sau xác nhận KV, inject và bảng vị trí. Callback chọn block chỉ được tính trên CPU vì runtime CUDA đang giữ khoá. Khi driver từ chối hoặc trả lỗi, khôi phục độ dài lịch sử indexer. Nếu sau này thêm thao tác cắt KV, cần cắt cả `idx_k`, `idx_blk` và xoá `idx_lanes` để dựng lại.

Indexer dùng chung bảng RoPE cho bốn head và dùng phép chọn top-k từng phần với ID phá hoà. Phần tính điểm AVX dùng mul và add riêng để cùng thứ tự với CPU gốc, có đường dự phòng khi thiếu AVX. Các tối ưu CPU dùng chung cho cả ba mức. Do đó mức 0 là đối chứng cho cách đọc KV và lịch chạy GPU. Trong profile mức 2, `g2_pick_ms` nằm trong `attn_wait_ms`, không cộng hai số này.

## Đo trên RTX 4060 8 GiB

Windows, Qwen4-35B-A3B Q4_K_M, RAM 24 GiB, context 4.352, 256 token sinh. Tắt profile, không giới hạn số expert, mỗi độ dài một cặp trên cùng binary. Thứ tự 0 rồi 2 ở 400 và 4.000 ID, đảo lại ở 2.000.

| ID prompt | Mức 0 (tok/s) | Mức 2 (tok/s) | Thay đổi | Token sinh trùng |
|---:|---:|---:|---:|---:|
| 400 | 53,41 | 53,40 | xấp xỉ 0% | 256/256 |
| 2.000 | 49,63 | 51,08 | +2,9% | 256/256 |
| 4.000 | 47,25 | 49,97 | +5,8% | 256/256 |

Đây là kết quả trên ba prompt, có thể dao động theo tải máy. Khi bật profile và giới hạn 2.048 expert ở 4K, thời gian attention trung bình từ 4,00 ms/token ở binary G1 xuống 2,83 ms/token ở G2. Chọn block CPU mất 0,68 ms/token. Cả hai dùng trung bình 21,70 expert CPU/token.

Đo lại trong PowerShell với đường dẫn model và file ID tương ứng.

```powershell
foreach ($mode in 0,2) {
    $env:LLMK_GPU_G2 = "$mode"
    ./target/release/llmk.exe bench --model $model --ids-file $ids --ctx 4352 --max-new 256 --ram 24GiB --gpu --json
}
Remove-Item Env:LLMK_GPU_G2
```

Kiểm tra 4.000 ID với 2.048 slot expert, logits 8 bước của mức 0 và 2 trùng từng byte. Bài GPU riêng đối chiếu ba mức sau khi tăng KV từ 4.096 lên 4.097 vị trí cũng trùng bit. Lượt xác nhận release mặc định sau khi bổ sung cập nhật nhóm khoá cuối đạt 48,11 tok/s, hash 256 token sinh cùng prompt trùng mốc G1.
