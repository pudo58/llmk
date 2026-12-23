# Mở model nhanh

**23/12/2026.** llmk trả lời trước khi nạp xong model. Từ lúc gõ `llmk run` tới chữ đầu tiên của một câu chat ngắn còn 4–5 giây, trước đây là 26 giây. Đo trên RTX 4060, 32 GB RAM, SSD MSI M450, Qwen4-35B-A3B Q4_K_M (19,5 GB expert). Logits không đổi.

| Từ lúc gõ lệnh tới chữ đầu tiên | Ban đầu | Đọc song song | Vừa nạp vừa trả lời |
| --- | ---: | ---: | ---: |
| Chat ngắn, 30–47 token | 26 s | 7–8 s | 4–5 s |
| Prompt 500 token | – | 9,1 s | 7,4 s |
| Prompt 4.000 token | – | 10 s | 8 s |
| Chat ngắn, chỉ dùng CPU | 23 s | 9,3 s | 7,1 s |

Cả câu trả lời 200 token cũng xong sớm hơn cột giữa khoảng 1–2 giây. Trong vài giây đầu tốc độ viết chỉ khoảng 20–40 token/s vì còn đợi expert, sau đó trở lại như cũ.

## Đọc song song

Mỗi lớp là một khối RAM: expert theo ID, mỗi expert là gate, up, down nối nhau. Các luồng đọc chép thẳng từ file vào chỗ cuối cùng của từng phần (`read_pieces` trong `llmk-core/src/io/pieces.rs`). Bốn luồng đã chạm trần của SSD, 3,3–3,5 GB/s; bản cũ đọc một luồng được khoảng 1 GB/s.

Lượt nạp nền đọc không đệm, để page cache không giữ thêm một bản và đẩy ứng dụng khác ra đĩa. File model đang được ánh xạ (tensor resident) nên Windows đồng bộ page cache ở mỗi lần đọc không đệm, và lần đọc nhỏ bị chậm hẳn:

| Mỗi lần đọc | Không đệm | Qua page cache |
| ---: | ---: | ---: |
| khoảng 0,7 MiB, rải rác | 1,7 GB/s | 3,5 GB/s |
| 4 MiB | 2,6 GB/s | 3,5 GB/s |
| 32 MiB | 3,3 GB/s | – |

Vì vậy lượt nền đọc từng cụm lớn không đệm, còn expert đang có người đợi thì đọc qua page cache. RAM trống từ 2,5 lần số byte cần đọc thì lượt nền cũng đi qua page cache, để lần mở sau lấy từ RAM. Linux luôn đi qua page cache.

Card nhận trọng số resident trong lúc các luồng nền đọc expert. Tensor resident được xin nạp trước bằng một lệnh (`PrefetchVirtualMemory`, `madvise`), không thì từng lần lỗi trang nhỏ sẽ xếp hàng sau các lần đọc lớn.

## Vừa nạp vừa trả lời

Một câu chat 30 token chỉ dùng khoảng 26% số expert (5 GB). `LazyExperts` (`cache/lazy.rs`) cấp sẵn chỗ cho mọi expert và đưa hết vào cache từ đầu, dù byte chưa có. Ai lấy byte của một expert thì đợi đúng expert đó, nên phần còn lại của llmk không phải biết model đang nạp dở.

`ExpertLoad` (`session/preload.rs`) chạy các luồng đọc, làm hai loại việc:

- **Việc gấp:** expert đang có người đợi. `ExpertCache::want` báo trước cả danh sách của một lớp để đọc song song.
- **Việc nền:** cụm expert kề nhau, làm lần lượt từ lớp đang tính trở đi rồi vòng lại. Chỉ nhận cụm mới khi không còn việc gấp.

Lớp cần quá nửa số expert (prompt dài) thì không xếp việc gấp mà dời việc nền tới đó, cụm 32 expert. Đang có người đợi expert lẻ thì cụm nền còn 8 expert và hai luồng, để không giữ ổ đĩa lâu.

Hàng của bảng PLE là các lần đọc 4 KB. Xếp chung với các lần đọc lớn, lượt gom của prompt 4.000 token tăng từ 0,35 lên 2,4 giây. `LazyExperts::hush` cho việc nền nghỉ tới khi gom xong. Luồng đọc hàng giữ `Hush`, không phải luồng chính: luồng chính có thể đi đợi một expert nằm trong phần việc nền.

Kết quả không phụ thuộc expert nào vào RAM trước: mọi quyết định của cache đều coi expert là đã có. Lượt nạp hỏng (ổ đĩa lỗi, file bị cắt) thì người đang đợi nhận lỗi.

`bench`, `gate` và `tune` đợi nạp hết rồi mới đo (`DecodeRequest::wait_load`).

## Ghim RAM

`run` không ghim RAM: ghim chỉ giúp viết nhanh hơn 4% mà mất gần 1 giây. `serve` ghim khi model đã nạp xong và nửa giây không có yêu cầu nào. `bench` ghim từng lớp trong lúc đợi nạp. Luật của `LLMK_GPU_PIN_RAM=auto` giữ nguyên: nạp xong mà RAM trống dưới 2 GiB thì không ghim.

## Kiểm tra

- Dump logits trùng byte: 12 prompt của cổng m5 chạy bằng `run` trong lúc đang nạp, 12 prompt chạy bằng `bench`, và 14 cấu hình của `accept.sh`.
- `serve` trả lời ba câu giống hệt bản đợi nạp xong. Model nhỏ nằm trọn trên card, chế độ LRU (`--ram 8GiB`) và máy bị chiếm thêm 2 GB RAM đều chạy.
- Test đơn vị: thứ tự việc gấp và việc nền, mỗi expert chỉ đọc một lần, byte đúng khi hỏi giữa lúc nạp, lượt nạp hỏng hoặc bị bỏ giữa chừng.

Chưa đo trên Linux, trên ổ cứng quay, và trên máy đủ RAM để đọc qua page cache.

**Chưa rõ nguyên nhân.** Khi máy đang chạy ứng dụng khác, khoảng một phần ba số lượt đọc prompt 4.000 token đứng thêm 2–3 giây. Bản cũ cũng bị với tỉ lệ tương tự, có lượt đứng khi model đã nạp xong, và chừa thêm VRAM không hết. Bảng trên lấy các lượt không bị đứng.
