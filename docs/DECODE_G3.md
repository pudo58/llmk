# G3 — CUDA Graph cho HC và kernel DeltaNet khi decode

Đường chạy Windows dùng CUDA Driver API của máy. Chọn chế độ bằng `LLMK_GPU_G3` trước khi khởi động tiến trình.

**Tài liệu này là kết quả đo cũ.** Từ 23/12/2026 token tiếp sức gói cả token bằng [băng ghi](DECODE_FLOW.md#băng-ghi-cả-token-trong-vài-cuda-graph), bật mặc định; `LLMK_GPU_G3=0` tắt nó. Graph riêng cho HC mô tả dưới đây (`LLMK_GPU_G3=3`) chưa bao giờ nhanh hơn ổn định, nên đã bỏ ngày 24/12/2026. Code nằm ở commit `ccc989a`. `delta_fused` vẫn dùng trong đường tiếp sức.

| Mức | HC | DeltaNet |
|---|---|---|
| 0 | Từng kernel | Convolution, SiLU, L2 riêng như G2 |
| 1 | Từng kernel | Gộp ba phép tính |
| 2 | CUDA Graph | Ba kernel riêng |
| 3 | CUDA Graph | Gộp ba phép tính |

Đợt dọn cờ 3 (21/12/2026, `docs/DON_CO_LLMK.md`) bỏ mức 1 và 2: `LLMK_GPU_G3=3` bật cả hai phần, giá trị khác tắt.

## Cách hoạt động

- Mỗi bước decode Qwen4-35B-A3B chạy 81 lần HC. Mỗi Graph ghi lại RMS (có thể kèm combine), hai GEMV và bước mix. Dữ liệu mới được đọc từ các địa chỉ trên GPU. Khoá cache gồm địa chỉ residual, vùng tạm, nguồn combine, trọng số, kiểu dữ liệu, kích thước, cờ inject và epsilon. Không đưa bảng expert hay bản sao bộ nhớ host vào Graph.
- Giới hạn 256 Graph mỗi device. Lần đầu cần ghi và khởi tạo từng cấu hình, vì vậy câu trả lời ngắn có thể chịu chi phí cao hơn. Giải phóng các Graph cũ khi đổi vùng nhớ tạm. Attention chừa chỗ cho đủ tám phần split-K để tránh tạo lại Graph khi số phần tăng.
- Thiếu hàm driver, hết chỗ cache hoặc không khởi tạo được Graph thì chạy các kernel thường. Khi đã gửi Graph mà driver trả lỗi, trả lỗi cho caller để tránh cộng residual lần thứ hai. `LLMK_GPU_KERNEL_PROFILE=1` tắt Graph để có thể đo từng kernel riêng. Với `LLMK_PROFILE=1`, `hc_graphs` là số Graph đang lưu, `hc_graph_launches` đếm tích luỹ các lần chạy từ khi mở device.
- `delta_fused` dùng 64 block, 128 thread mỗi block. Mỗi thread cập nhật một kênh của lịch sử convolution bốn hệ số, sau đó tính SiLU. 32 block Q/K chuẩn hoá L2 theo đúng thứ tự cộng cũ. Phần V chỉ tính convolution và SiLU, phần Z giữ nguyên. Áp dụng ở 30 lớp DeltaNet có đúng hình dạng trên, giảm 60 lần gọi kernel mỗi token. Giữ nguyên các kernel prefill theo lô.

## Đo và kiểm tra

```powershell
cargo build --release
cargo test --workspace --release
python ref/decode_cache_check.py --stage G3 --model $model --ids $ids --pairs 3
python ref/decode_cache_check.py --stage G3 --model $model --ids $ids --profile --cap 2048
```

Test `delta_fused_matches_three_launches_and_preserves_z` so từng bit đầu ra và lịch sử qua 6 bước với đường ba kernel. Test `graph_replays_with_new_inputs_and_separate_destination` đổi đầu vào và địa chỉ đích giữa các lượt. Script A/B đối chiếu từng ID của prompt và phần sinh, đảo thứ tự mỗi cặp.

### Lượt thử đầu có profile

Prompt 400 ID, sinh 256 token, 2.048 slot expert. Bốn mức 0/1/2/3 cho 43,41 / 45,31 / 42,78 / 30,21 tok/s. Mức 3 chạy 20.736 lượt Graph, thời gian HC từ 2,29 xuống 1,20 ms/token nhưng thời gian MoE trên CPU từ 3,42 lên 12,69 ms/token. Đây là lượt đo trước khi xử lý cấp lại vùng tạm. Không dùng lượt này để suy ra tốc độ ở tải ổn định.

### Bản đã xử lý cấp lại vùng tạm

RTX 4060 8 GiB, Qwen4-35B-A3B Q4_K_M, RAM 24 GiB, context 4.352, 256 bước decode. Cùng binary, G1 và G2 mặc định, không đặt trần expert, không bật profile. Mỗi độ dài một cặp, thứ tự 0 rồi 3 ở 400 và 2.000, đảo lại ở 4.000.

| ID prompt | Mức 0 (tok/s) | Mức 3 (tok/s) | Thay đổi | Token sinh trùng |
|---:|---:|---:|---:|---:|
| 400 | 44,47 | 46,82 | +5,3% | 256/256 |
| 2.000 | 49,47 | 50,13 | +1,3% | 256/256 |
| 4.000 | 47,10 | 43,19 | −8,3% | 256/256 |

**Mặc định giữ mức 0.** Các lượt đo chưa cho thấy lợi ích ổn định. Mức 3 có chi phí tạo Graph ở những token đầu. Khi so sánh, cần chạy lại nhiều cặp trên cùng máy, cùng prompt và theo dõi cả thời gian expert CPU. Các lượt đo trùng ID chưa đủ để khẳng định logits giống từng byte.

Đo lại 4.000 ID theo thứ tự 0 rồi 3, bật profile và đặt `LLMK_GPU_EXPERT_CAP=2048`. Mức 0 đạt 45,25 tok/s và mức 3 đạt 46,66 tok/s (+3,1%), trùng 256/256 ID. Cả hai có 21,70 lượt expert CPU và 1,35 lần nạp mỗi token. Mức 3 giữ 121 Graph và chạy 20.736 lượt. Điều kiện khác cặp không giới hạn cache, nên hai cặp được báo cáo riêng.
