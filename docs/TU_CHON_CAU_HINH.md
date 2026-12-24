# Tự chọn cấu hình

**23/12/2026.** Chỉ cần file model, llmk tự chọn card, RAM và ngữ cảnh cho máy đang chạy:

```powershell
llmk run --chat --model $m --prompt "Xin chào"
llmk serve --model $m
llmk plan --model $m
```

Lúc mở, llmk in những gì đã chọn; `run` in thêm tốc độ đo được khi xong. Cờ nào bạn tự đặt thì llmk giữ nguyên.

## Luật chọn

| Thứ được chọn | Luật | Đặt tay |
|---|---|---|
| Card | Dùng card khi card từ đời Ampere (RTX 30xx) và VRAM trống chứa được phần nền của model (1,6 GiB với Qwen4-35B Q4_K_M). Không cần giữ hết expert. Không đạt thì chạy CPU và in lý do. | `--gpu`, `--cpu` |
| RAM | Mức nhỏ nhất nạp hết model, làm tròn lên GiB. Không đủ thì LRU: lấy RAM trống trừ 1 GiB. | `--ram 24GiB` |
| Ngữ cảnh | Prompt cộng số token mới, làm tròn lên 256. `serve` và `api` dùng 32.768 khi có card và RAM vẫn nạp hết model ở mức đó, không thì 8.192. `plan` dùng 4.096. | `--ctx` |
| Số token mới | Văn bản 1.024, chat 4.096 (dừng sớm ở EOS); file ID, `bench` và `tune` 128. | `--max-new` |
| Cấu hình `LLMK_*` | Áp mục `llmk tune` đã lưu nếu khớp đúng card, driver, model và RAM. | đặt biến môi trường |

Số luồng CPU vẫn là 3/4 số luồng logic, độ rộng lô kiểm tra và số expert trên card vẫn do runtime tự tính.

Đặt `--ram` bằng số mà không có `--gpu` thì chạy CPU như trước, để script cũ không đổi hành vi. `--gate-list` bắt buộc đặt đủ `--ctx`, `--max-new` và `--ram`, vì các dump phải so được với nhau.

**RAM trống không đủ thì sao.** Trên Windows, llmk chấp nhận vượt phần trống tới 1/8 RAM của máy và in cảnh báo: hệ điều hành sẽ đẩy ứng dụng khác ra đĩa. Trên Linux thì không vượt, vì máy có thể không có swap và container vượt giới hạn sẽ bị kill. Luôn chừa cho hệ điều hành 1/8 RAM, trong khoảng 1 đến 4 GiB. Code: `llmk_core::pick_ram`.

## Số đo dẫn tới các luật

RTX 4060 8 GB, i5-13400F, 32 GB RAM, Qwen4-35B-A3B Q4_K_M. Bảng RAM và số luồng dùng prompt 500 token.

| Trần RAM (1 lượt mỗi mức) | Đọc prompt, token/s | Viết, token/s |
|---|---:|---:|
| 24 GiB, nạp hết | 289 | 56,4 |
| 22 GiB, nạp hết | 285 | 58,7 |
| 20 GiB, LRU | 56 | 39,6 |
| 16 GiB, LRU | 55 | 42,6 |
| 12 GiB, LRU | 43 | 30,6 |

Thiếu RAM để nạp hết là mất nhiều nhất, còn RAM dư không thêm tốc độ.

| VRAM llmk được dùng (1 lượt, prompt 29 token) | Viết, token/s |
|---|---:|
| 6.000 MiB | 48,6 |
| 4.000 MiB | 40,3 |
| 2.500 MiB | 26,7 |
| 2.000 MiB | 30,8 |
| CPU | 11,1 |

Card chỉ giữ được khoảng 200 expert vẫn nhanh gần gấp ba CPU.

| Số luồng (3 lượt) | Thời gian mỗi token so với 12 luồng |
|---|---:|
| 6 | +5,4% |
| 8 | +1,3% |
| 10 | −0,3% |
| 15 | +122% |

## Kiểm tra

- Tự chọn so với đặt tay (`--ram 22GiB --gpu --ctx 4352`), 4 cặp xen kẽ, 120 token: viết 56,8 so với 56,7 token/s (trung vị), đọc 282 so với 278. Token sinh ra giống hệt nhau ở cả 8 lượt.
- Giả lập bằng biến môi trường, chạy thật trên model 35B: không có card và card 1.500 MiB đều chuyển sang CPU (trước đây trường hợp sau báo lỗi rồi thoát); card 2.000 và 6.000 MiB dùng card.
- Máy 8, 16, 32, 64, 128 và 512 GB RAM kiểm bằng test đơn vị của `pick_ram`, chưa chạy trên máy thật. Luật cho card đời cũ cũng chưa thử trên card thật.
