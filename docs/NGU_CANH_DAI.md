# Ngữ cảnh dài

`llmk api` đọc được tài liệu tới 400.000 token (khoảng 1,2 triệu ký tự mã nguồn và tài liệu) trên máy 32 GB RAM và card 8 GB:

```powershell
llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --ctx 400000
```

Không đặt `--ctx` thì llmk tự chọn 32.768 nếu máy vẫn nạp hết model vào RAM, không thì 8.192. Qwen4-35B-A3B khai báo ngữ cảnh gốc 1.048.576 token.

## Số đo

RTX 4060 8 GB, i5-13400F, 32 GB RAM, Qwen4-35B-A3B Q4_K_M. Tài liệu là mã nguồn và tài liệu của llmk, giấu ba mật mã ở 10%, 50% và 90%, rồi hỏi cả ba. Mỗi dòng một lần chạy.

| Tài liệu | Đọc | Viết câu tiếp theo | RAM llmk dùng nhiều nhất | Mật mã tìm đúng |
| ---: | ---: | ---: | ---: | ---: |
| 23.624 token | 23 giây (1.026 token/s) | 64 token/s | 19,6 GB | 3/3 |
| 102.640 token | 1,8 phút (951 token/s) | 57 token/s | 19,9 GB | 3/3 |
| 377.317 token | 8,6 phút (735 token/s) | 46 token/s | 22,6 GB | 3/3 |
| 396.545 token | 9,7 phút (683 token/s) | 42 token/s | không đo | xem dưới |

Lần 396.545 token còn thử thêm: một chat ngắn chen vào sau khi đọc xong (1,2 giây), quay lại tài liệu (giữ đủ 396.605 token), rồi mở cuộc chat mới hỏi câu khác về cùng tài liệu (giữ 393.216 token, trả lời đúng). Lần này llmk xếp ba mật mã vào bảng nên câu trả lời bị cắt ở 60 token, chỉ thấy được mật mã đầu; mật mã ở giữa tài liệu đúng khi hỏi riêng.

Lúc đó máy đang mở thêm ứng dụng khác nên RAM trống có lúc còn 0,4 GB. llmk trả bớt 2,6 GB expert để nhường máy, và câu cuối mất 33 giây vì phải đọc lại expert từ đĩa. Muốn đọc sát 400.000 token cho nhanh thì nên có khoảng 26 GB RAM trống trước khi mở llmk.

- **Trước đây** llmk báo lỗi khi hội thoại vượt khoảng 16.000 token. Riêng K/V ở f32 đã tốn 60–68 KB RAM và 40 KB VRAM mỗi token, tức 27 GB RAM và 16 GB VRAM cho 400.000 token.
- **Bây giờ** mỗi token tốn khoảng 10,7 KB RAM. VRAM lúc viết không tăng theo độ dài. Lúc đọc, card cần thêm một vùng 4 KB mỗi token (1,6 GB ở 400.000) và nhường lại cho expert khi đọc xong.
- **Hỏi tiếp** thì chỉ đọc câu mới. **Hỏi câu khác về cùng tài liệu** (sửa câu hỏi, hay mở cuộc chat mới dán lại tài liệu) thì chỉ đọc lại từ ranh giới lô cuối, tối đa khoảng 4.096 token: với tài liệu 27.500 token là 3,7 giây thay cho 33 giây.

## Cách làm

Lớp attention của Qwen4 có indexer: từ vị trí 2.049 trở đi, mỗi token chỉ nhìn 512 khối 4 vị trí có điểm cao nhất. Vì vậy K/V của cả chuỗi không cần nằm sẵn trên card. Hội thoại dài hơn `LLMK_LONG_CTX` (16.384) chuyển sang cách giữ khác:

- **RAM** giữ K/V ở 8 bit, mỗi head của mỗi vị trí một hệ số (1.040 byte một lớp), và khoá của từng khối cũng ở 8 bit. Các hàng nằm trong khối 1.024 hàng dùng chung được, nên sao một cuộc chat không phải chép lại (`exp/long.rs`).
- **Chọn khối** chạy trên CPU bằng AVX-VNNI, không có thì dùng mã thường. Lấy mẫu 1/16 số khối để đoán ngưỡng điểm rồi quét một lượt. 4.096 token chọn trong 100.000 khối mất 0,4 giây một lớp, một token mất 0,4 ms (`exp/long/index.rs`).
- **Lúc đọc theo lô**, cả lô cộng lại nhìn gần hết chuỗi. K/V của lớp đang chạy được chép lên một vùng tạm rồi nhường chỗ cho lớp kế. Card tự bung 8 bit thành f32 (`gen_long.py`).
- **Lúc viết**, token kế nhìn gần như cùng chỗ với các token trước. Mỗi lớp giữ 8.704 hàng trên card và chép thêm phần thiếu: khoảng 140–350 hàng, mỗi hàng 1 KB. Đầy thì bỏ hàng lâu không ai nhìn.

Hội thoại từ 16.384 token trở xuống không đi qua đường này và cho kết quả như cũ, trùng từng byte.

## Độ chính xác

Ép đường mới chạy từ 2.100 token trên sáu prompt của cổng KL, 32 bước mỗi prompt, so với bản FP32 chính xác:

| Prompt | KL của đường mới | KL của prefill mặc định | Token đứng đầu trùng nhau |
| --- | ---: | ---: | ---: |
| docs | 0,0109 | 0,0095 | 32/32 |
| rep | 0,00026 | 0,00012 | 32/32 |
| rust | 0,0044 | 0,0051 | 31/32 |
| python | 0,0040 | 0,0044 | 32/32 |
| csv | 0,000001 | 0,000001 | 32/32 |
| batch | 0,0088 | 0,0085 | 30/32 |

Số trong bảng là trung bình 32 bước. Cột cuối so đường mới với đường mặc định. Sai khác thêm do 8 bit ở cùng mức với sai khác vốn có của prefill FP16 mặc định.

Khi chính sách expert cố định, chạy đường này từ token đầu tiên thì lùi về mốc, chat xen kẽ và đọc trước đều trùng từng bit với chạy một mạch (`resume_tests.rs` với `LLMK_LONG_CTX=1`). Để được vậy, hàng K/V mà card vừa tính được thay bằng bản 8 bit ở token kế.

## Giới hạn

- **Chỉ cho Qwen4 chạy bằng card.** Model không có indexer (Qwen3.5, Qwen3.6) và máy chạy CPU vẫn dùng cách cũ, tốn nhiều RAM hơn.
- **Tốc độ đọc giảm dần theo độ dài**, vì mỗi lô phải chép lại K/V cũ của từng lớp qua PCIe.
- **Đọc tài liệu rất dài chiếm máy.** Trong lúc đó câu hỏi khác phải đợi. Bên gọi bỏ ngang thì phần đã đọc vẫn được giữ, gửi lại là đọc tiếp.
- **Cuộc chat 400.000 token giữ khoảng 4,3 GB RAM.** Đang chat chuyện khác mà máy còn dưới 1,5 GB trống thì llmk có thể bỏ nó, lần sau phải đọc lại từ đầu.
- **Không đoán trước nhiều token** (D5) khi hội thoại dài.
- Đã thử tới 396.545 token. Phép thử là tìm lại chi tiết trong tài liệu và tóm tắt ngắn, chưa phải bài kiểm tra suy luận trên toàn bộ tài liệu.
