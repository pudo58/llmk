# Ngữ cảnh dài

`llmk api` đọc được tài liệu tới 400.000 token (khoảng 1,2 triệu ký tự mã nguồn và tài liệu) trên máy 32 GB RAM và card 8 GB:

```powershell
llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --ctx 400000
```

Không đặt `--ctx` thì llmk tự chọn 32.768 nếu máy vẫn nạp hết model vào RAM, không thì 8.192. Qwen4-35B-A3B khai báo ngữ cảnh gốc 1.048.576 token.

## Số đo

RTX 4060 8 GB, i5-13400F, 32 GB RAM, Qwen4-35B-A3B Q4_K_M. Tài liệu là mã nguồn và tài liệu của llmk. Mỗi dòng một lần chạy, "bản đầu" là lúc mới có ngữ cảnh dài (`4df6a83`).

| Tài liệu | Đọc | Bản đầu | Viết câu tiếp theo |
| ---: | ---: | ---: | ---: |
| 38.032 token | 31 giây (1.241 token/s) | | 50–54 token/s |
| 120.733 token | 1,5 phút (1.330 token/s) | 951 token/s ở 102.640 token | 43 token/s |
| 393.824 token | 6,0 phút (1.092 token/s) | 9,7 phút (683 token/s) ở 396.545 token | 45 token/s |

**Tìm chi tiết.** Giấu ba mật mã ở 10%, 50% và 90% tài liệu rồi hỏi cả ba: bản đầu tìm đúng 3/3 ở 23.624, 102.640 và 377.317 token. Bản này thử lại ở 393.824 token: câu trả lời bị cắt ở 60 token nên chỉ thấy mật mã đầu, mật mã ở giữa đúng khi hỏi riêng.

**Dùng xen kẽ**, sau khi đọc 393.824 token: một chat ngắn chen vào mất 1,0 giây; quay lại tài liệu và viết 300 token mất 7,6 giây; mở cuộc chat mới hỏi câu khác về cùng tài liệu mất 6,7 giây.

RAM llmk dùng nhiều nhất là 22,6 GB ở 377.317 token. Lần chạy 393.824 token, máy đang mở thêm ứng dụng khác nên RAM trống xuống còn 1,4 GB, và llmk trả bớt 2,6 GB expert để nhường máy. Nên có khoảng 26 GB RAM trống trước khi mở llmk với tài liệu cỡ này.

- **Trước đây** llmk báo lỗi khi hội thoại vượt khoảng 16.000 token. Riêng K/V ở f32 đã tốn 60–68 KB RAM và 40 KB VRAM mỗi token, tức 27 GB RAM và 16 GB VRAM cho 400.000 token.
- **Bây giờ** mỗi token tốn khoảng 10,7 KB RAM. VRAM lúc viết không tăng theo độ dài. Lúc đọc, card cần thêm một vùng 4 KB mỗi token (1,6 GB ở 400.000) và nhường lại cho expert khi đọc xong.
- **Hỏi tiếp** thì chỉ đọc câu mới. **Hỏi câu khác về cùng tài liệu** (sửa câu hỏi, hay mở cuộc chat mới dán lại tài liệu) thì chỉ đọc lại từ ranh giới lô cuối, tối đa khoảng 4.096 token: với tài liệu 38.000 token là 3,0 giây thay cho 31 giây.

## Cách làm

Lớp attention của Qwen4 có indexer: từ vị trí 2.049 trở đi, mỗi token chỉ nhìn 512 khối 4 vị trí có điểm cao nhất. Vì vậy K/V của cả chuỗi không cần nằm sẵn trên card. Hội thoại dài hơn `LLMK_LONG_CTX` (16.384) chuyển sang cách giữ khác:

- **RAM** giữ K/V ở 8 bit, mỗi head của mỗi vị trí một hệ số (1.040 byte một lớp), và khoá của từng khối cũng ở 8 bit. Các hàng nằm trong khối 1.024 hàng dùng chung được, nên sao một cuộc chat không phải chép lại (`exp/long.rs`).
- **Chọn khối lúc đọc** chạy trên card. Kernel `pick_scan` nhân số nguyên 8 bit bằng Tensor Core và trả về những khối đạt ngưỡng của từng query, khoảng 1.024 khối; CPU lấy 512 khối cao nhất trong đó. Ngưỡng được đoán từ một phần nhỏ số khối. Điểm là số nguyên nên trùng từng bit với cách chấm trên CPU, và danh sách thiếu hay tràn thì CPU chấm lại hàng đó (`exp/long/card.rs`, `gpu/drv/pick.rs`).
- **Chọn khối lúc viết** chạy trên CPU bằng AVX-VNNI, không có thì dùng mã thường: một token mất 0,4 ms một lớp (`exp/long/index.rs`).
- **Lúc đọc theo lô**, cả lô cộng lại nhìn gần hết chuỗi. K/V của lớp đang chạy được chép lên một vùng tạm rồi nhường chỗ cho lớp kế. Card tự bung 8 bit thành f32 (`gen_long.py`). Vùng tạm được cấp đủ cho cả tài liệu ngay từ đầu: xin thêm lúc card gần đầy thì Windows để vùng mới ở RAM, và một kernel attention từng mất 7,4 giây thay vì 0,9 giây.
- **Lô 8.192 hoặc 12.288 token** thay vì 4.096, tuỳ VRAM còn trống (`LONG_BATCHES`). Mỗi lô phải chép gần hết expert lên card, nên lô lớn chia chi phí đó cho nhiều token hơn. Tài liệu dài đi đường 8 bit từ token đầu.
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

Cỡ lô cũng làm lệch số lẻ. Hai tài liệu 20.000 token, ép cùng 32 token, so với bản FP32 chính xác; token đứng đầu trùng 32/32 ở mọi ô:

| Cách đọc | Tiếng Việt, KL trung bình | Mã Rust, KL trung bình |
| --- | ---: | ---: |
| Bản trước, lô 4.096 | 0,0045 | 0,000008 |
| Bản trước, lô 2.048 | 0,0054 | 0,000009 |
| Lô 8.192 | 0,0055 | 0,000030 |
| Lô 12.288 | 0,0078 | 0,000011 |

Với cùng cỡ lô, bản chấm điểm trên card cho logits trùng từng byte với bản chấm trên CPU (43.397 token, chế độ tất định).

Khi chính sách expert cố định, chạy đường này từ token đầu tiên thì lùi về mốc, chat xen kẽ và đọc trước đều trùng từng bit với chạy một mạch (`resume_tests.rs` với `LLMK_LONG_CTX=1`). Để được vậy, hàng K/V mà card vừa tính được thay bằng bản 8 bit ở token kế.

## Lưu tài liệu đã đọc

Trả lời xong một tài liệu từ 32.768 token trở lên, `llmk api` ghi phần đã đọc xuống đĩa ở nền. Lần sau gặp prompt bắt đầu bằng đúng tài liệu đó, kể cả sau khi tắt llmk, nó nạp vào RAM rồi chỉ đọc phần cuối.

Đo từ lúc gửi tới lúc trả lời xong một câu ngắn. Lần sau là sau khi tắt hẳn llmk, mở lại, và hỏi câu khác về cùng tài liệu:

| Tài liệu | Lần đầu | Lần sau | Nạp từ đĩa | File |
| ---: | ---: | ---: | ---: | ---: |
| 120.759 token | 99,8 giây | 4,3 giây | 0,3 giây | 1,3 GB |
| 393.356 token | 360,6 giây | 5,5 giây | 1,8 giây | 4,1 GB |

Mỗi dòng một lần chạy, chưa tính khoảng 7 giây mở llmk. File vừa ghi có thể còn một phần trong RAM của Windows nên sau khi khởi động lại máy thì nạp chậm hơn, chưa đo. Ghi 4,1 GB mất 22,6 giây ở nền.

- **Chỗ lưu** là thư mục `MODEL.llmk-books` cạnh file model. `LLMK_BOOKS` đổi chỗ lưu, `LLMK_BOOKS=0` tắt.
- **Dung lượng** khoảng 11 KB mỗi token, cộng 66 MB mỗi mốc. Các file dùng tối đa 16 GB và luôn chừa 5 GB trống trên ổ đĩa. Thiếu chỗ thì xoá tài liệu lâu không mở nhất; xoá hết vẫn không đủ thì không lưu và in lý do.
- **Riêng tư.** File chứa nguyên văn tài liệu ở dạng token, không mã hoá. Xoá thư mục là xoá hết.
- **Khi nào dùng lại được.** Mọi token từ đầu hội thoại tới hết tài liệu phải giống hệt, kể cả đoạn `system`. Trang chat vì thế không để ngày hôm nay và `--ctx` đứng trước một câu đầu dài từ 60.000 chữ: ngày được ghi thêm ở cuối câu đó. Gọi qua API thì bên gọi tự giữ phần đầu không đổi.
- **An toàn.** Mỗi khối 4 MB có mã kiểm; file hỏng thì bị xoá và llmk đọc lại tài liệu. File gắn với kích thước và ngày sửa của file model, nên đổi model thì không dùng nhầm. Mã đầu chuỗi chỉ để tìm nhanh, trước khi dùng luôn so lại từng token.

Tài liệu lấy từ đĩa cho logits trùng từng bit với khi nó còn trong RAM (`a_document_survives_a_restart`). Code: `decoder/books.rs`, `exp/forward/turn/volume.rs`.

## Vì sao lần đọc đầu chưa dưới một phút

Đọc 400.000 token trong một phút là 6.700 token/s. RTX 4060 không làm nổi:

- Mỗi token cần 2,89 tỷ phép nhân (đếm từ cỡ các ma trận, 8 trên 256 expert mỗi lớp), nên 400.000 token cần 2,31 triệu tỷ phép tính. Đỉnh lý thuyết của card ở FP16 khoảng 30 TFLOPS, tức 77 giây nếu Tensor Core chạy đủ 100% và không làm gì khác.
- Đo thật, các kernel mất khoảng 5–6 giây cho mỗi 8.192 token và card gần như không nghỉ. Riêng phần này đã khoảng 4,5 phút.

Phần đã bỏ được so với bản đầu (683 token/s ở 396.545 token):

| Việc | Trước | Sau |
| --- | --- | --- |
| Chọn khối cho cả lô, ở cuối tài liệu | khoảng 4 giây mỗi 4.096 token, trên CPU | 0,08 giây mỗi 8.192 token, trên card |
| Chép expert lên card | mỗi 4.096 token một lượt | mỗi 8.192–12.288 token một lượt |
| Xin thêm VRAM giữa chừng | có lô khựng 3–4 giây | xin đủ một lần từ đầu |

Phần còn tăng theo độ dài là chép K/V cũ lên card: tới 0,5 giây mỗi lô ở cuối tài liệu, cộng thời gian card chờ CPU chép.

## Giới hạn

- **Chỉ cho Qwen4 chạy bằng card.** Model không có indexer (Qwen3.5, Qwen3.6) và máy chạy CPU vẫn dùng cách cũ, tốn nhiều RAM hơn.
- **Tốc độ đọc giảm dần theo độ dài**, vì mỗi lô phải chép lại K/V cũ của từng lớp qua PCIe.
- **Đọc tài liệu rất dài chiếm máy.** Trong lúc đó câu hỏi khác phải đợi. Bên gọi bỏ ngang thì phần đã đọc vẫn được giữ, gửi lại là đọc tiếp.
- **Cuộc chat 400.000 token giữ khoảng 4,3 GB RAM.** Đang chat chuyện khác mà máy thiếu RAM thì llmk trả bớt expert trước để giữ nó (từ 32.768 token trở lên), và chỉ bỏ khi còn dưới 0,75 GB trống.
- **Không đoán trước nhiều token** (D5) khi hội thoại dài.
- Đã thử tới 396.545 token. Phép thử là tìm lại chi tiết trong tài liệu và tóm tắt ngắn, chưa phải bài kiểm tra suy luận trên toàn bộ tài liệu.
