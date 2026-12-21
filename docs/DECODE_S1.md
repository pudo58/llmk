# S1: ba patch CPU cho decode và lượt kiểm D5 (không merge)

Ba patch S1 đều giữ logits trùng byte nhưng không làm decode từng bước nhanh hơn. Ghim pool vào P-core làm decode chậm đi. Không merge patch nào. Diff được giữ ở `v3_1213/gpt/s1a.diff`, `s1b.diff` và `s1c.diff`.

| Patch | Nội dung |
|---|---|
| S1a | `gpu_route_rest`, nhánh G1: chỉ những expert đã ghim được xếp DMA trước phép tính expert trượt. Expert chưa ghim cần chép qua staging bằng pool GEMV nên được xếp sau `routed_batched`. Thứ tự giữ/thả và thời điểm công bố `etab` không đổi. |
| S1b | Thêm `LLMK_CPU_CORES=all\|p\|p1` để ghim luồng pool vào mọi lõi, vào P-core, hoặc một luồng cho mỗi P-core vật lý. Thêm hai bộ đếm `pool_wake_n` và `join_tail_us`. |
| S1c | Lượt kiểm D5: các token cần tính trên CPU được gom lại. Mỗi hàng trọng số của một expert trượt chỉ đọc một lần, rồi dùng cùng hàm dot và cùng `Q8kAct` cho mọi token dùng expert đó. |

## Đo ngày 21/12/2026

Máy đo: RTX 4060, i5-13400F, Qwen4-35B-A3B Q4_K_M, prompt `docs_4000`, ép 64 ID, RAM 24 GiB. Năm vòng xen kẽ thứ tự. Tỉ số tính trên tốc độ của bản trước patch trong cùng vòng.

| Cấu hình | Trung vị token/s | Trung vị tỉ số | Khoảng tỉ số |
|---|---:|---:|---:|
| Trước patch | 41,47 | 1 | |
| S1a | 41,66 | 1,002 | 0,965–1,042 |
| S1a+S1b, `all` | 41,25 | 1,000 | 0,969–1,049 |
| S1a+S1b, `p` | 31,61 | 0,763 | 0,696–0,791 |
| S1a+S1b, `p1` | 39,99 | 0,957 | 0,865–0,974 |

Cổng logits với S1a, S1a+S1b ở `p`, và S1a+S1b+S1c đều trùng byte. Cổng chạy hai model: Qwen3.6 với `LLMK_GPU_EXPERT_CAP=1500` và Qwen4 với 2048.

Lượt kiểm D5 với draft từ oracle, 59 lượt mỗi cấu hình: ID ra giống hệt bản trước patch. Chi phí trung vị của một lượt (lô cộng LM head) như sau.

| Số hàng | Trước patch | S1c |
|---|---:|---:|
| 2 hàng | 41,5 ms | 41,2 ms |
| 3 hàng | 54,3 ms | 52,6 ms |

## Vì sao không có lợi

- **S1c:** trong lượt kiểm, phần lớn expert trượt chỉ có một token dùng (cột `k1` của `moe_hist`). Gom theo expert vì thế hầu như không bớt được lần đọc RAM nào. Với lượt 2 hàng, `moe_cpu_ms` là 14,3 ms cho 162 expert, tức khoảng 0,088 ms mỗi expert, ngang decode từng bước (4,85 ms cho 56,5 expert).
- **S1a:** decode từng bước gần như không chép staging trên đường găng. Đo trước đó cho thấy chờ DMA trước router là 0 ms.
- **S1b:** luồng chờ đuôi `join_n` mất 0,6–1,7 ms mỗi token. Khi ghim vào P-core, các luồng pool tranh lõi với luồng điều khiển GPU. Thử `LLMK_THREADS` không ghim lõi cũng cho cùng chiều: 6, 8 và 12 luồng cho 38–40 token/s, còn 16 luồng tụt xuống 8–14 token/s.

## Việc còn lại

Một lượt kiểm 2 hàng tốn khoảng 41 ms, cộng 21 ms rewind và replay mỗi khi có token đoán sai. Phần replay này là mục tiêu của S2.
