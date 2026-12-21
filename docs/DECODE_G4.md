# G4 trên Windows với CUDA

`LLMK_GPU_G4` điều khiển vòng greedy trong `decode_timed` của `run` và `bench`. Mặc định là 0. Khi có `LLMK_PROFILE`, `LLMK_LOGITS_DUMP` hoặc khi chạy CPU, decoder dùng đường cũ.

| Mức | Cách chạy |
|---|---|
| 0 | Tải toàn bộ logits về CPU và chọn token. |
| 1 | Giữ nguyên GEMV của LM head. Mỗi warp lấy điểm cao nhất và ID trong 1.024 hàng. CPU chọn kết quả cuối từ các nhóm. |
| 2 | Đã bỏ ở Đợt dọn cờ 3 (21/12/2026, `docs/DON_CO_LLMK.md`). Như mức 1, thêm chuẩn bị embedding và PLE cho một token đoán bằng n-gram. |

Với 248.320 hàng, dữ liệu tải về giảm từ 993.280 xuống 1.944 byte mỗi bước. Khi bằng điểm, ID lớn hơn thắng, kể cả khi so sánh hai dấu của số 0. Gặp NaN hoặc thiếu ma trận resident thì chạy lại đường lấy logits đầy đủ.

Mức 2 tìm hậu tố dài nhất từ 2 đến 16 ID trong 8.192 ID gần nhất của prompt và phần đã sinh. Nếu có nhiều kết quả dài bằng nhau, lấy lần gần nhất. Trong lúc đợi GPU, CPU đọc và giải lượng tử embedding cùng các hàng PLE cho token dự đoán. Chỉ dùng lại khi token trùng với kết quả greedy. Nếu trượt, dữ liệu tạm bị bỏ, các hàng đã đọc có thể vẫn nằm trong cache RAM. Không chạy trước các lớp Transformer, không ghi trước KV hoặc trạng thái DeltaNet. Mỗi token vẫn cần một forward đầy đủ. Chưa có xác minh nhiều token trong một lượt.

Dòng `LLMK_GPU_G4=2 attempts=... reused=...` đếm số lần có dự đoán và số lần đã chuẩn bị thành công cho token đúng. Bỏ qua dự đoán ở bước cuối.

## Đo lại

```powershell
python -X utf8 ref/decode_cache_check.py --stage G4 --mode 2 --model MODEL.gguf --ids ids_400.txt --tokens 256 --pairs 3
```

Đổi sang `--mode 1` để đo riêng phần chọn token. Script đảo thứ tự sau mỗi cặp và kiểm tra từng ID. Đóng các tác vụ nặng khác trước khi so tốc độ.

## Kiểm tra ngày 13/12/2026

RTX 4060, Qwen4-35B-A3B Q4_K_M, context 4.352. Với RAM 24 GiB, prompt 400 ID, mức 2 trùng 256/256 ID với bản trước G4. Tái sử dụng 255/255 dự đoán trên mẫu lặp. Hai lượt chạy ở tải hệ thống khác nhau, prefill giảm từ 95,61 xuống 12,83 token/s và decode từ 48,70 xuống 10,56 token/s. Dừng chuỗi đo 24 GiB vì áp lực RAM khi nhiều tiến trình FFmpeg cùng chạy. Không dùng hai lượt này để kết luận về hiệu năng G4.

Với RAM 8 GiB, cache expert LRU trên SSD, prompt 20 ID và 64 token sinh, ba mức 0/1/2 lần lượt đạt 4,52 / 5,34 / 3,15 token/s. Cả ba trùng từng ID. Mức 2 dùng lại 58/60 dự đoán, có hai lần đoán sai. Mỗi mức chỉ chạy một lượt, máy vẫn chịu tải và thời gian prefill cùng prompt dao động từ 15,41 tới 23,57 giây. Đây là kiểm tra tính đúng, chưa đủ để bật G4 mặc định.

Đo riêng LM head bằng `cargo test --release -p llmk-decoder --lib gpu_timing -- --ignored --nocapture`. Dùng ma trận Q6_K giả lập 248.320 × 2.048 trên GPU, cùng vector đầu vào, 100 cặp xen kẽ sau làm nóng, kiểm tra ID mỗi cặp. Trung vị thời gian GEMV và chọn token giảm từ 2,358 xuống 1,823 ms ở mức 1, tiết kiệm 0,535 ms (22,7%). Phép đo không gồm các lớp trước LM head hay chuẩn bị token dự đoán.
