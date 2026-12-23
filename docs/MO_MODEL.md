# Mở model nhanh

**23/12/2026.** Từ lúc gõ `llmk run` tới chữ đầu tiên của một câu chat ngắn giảm từ khoảng 26 xuống khoảng 7 giây trên RTX 4060, 32 GB RAM, SSD MSI M450 (Qwen4-35B-A3B Q4_K_M, 19,5 GB expert). Tốc độ đọc prompt, tốc độ viết và logits không đổi.

| Bước | Trước | Sau |
| --- | ---: | ---: |
| Đọc mục lục, tokenizer, hỏi card | 0,5 s | 0,5 s |
| Nạp expert vào RAM | 19,5–24 s | 6,0 s |
| Chép trọng số lên card | 2,5 s | chạy chồng với bước nạp |
| Ghim RAM | 1,7 s | chạy chồng với bước nạp |
| Đọc prompt 30 token | 0,6 s | 0,6 s |

## Cách làm

**Đọc song song, chép một lần.** Mỗi lớp là một khối RAM: expert theo ID, mỗi expert là gate, up, down nối nhau. `ExpertLoad` (`llmk-core/src/session/preload.rs`) chia khối thành các đoạn đích, `read_pieces` (`io/pieces.rs`) gộp các đoạn liền nhau trong file thành lần đọc 32 MiB rồi chép thẳng vào chỗ cuối cùng. Trước đây một luồng đọc cả tensor vào buffer rồi mới xếp lại. Hai làn nạp hai lớp cùng lúc, mỗi làn hai luồng, nên ổ đĩa không phải chờ lúc một lớp sắp xong.

**Lần đọc phải lớn.** Expert đọc không đệm để page cache không giữ thêm một bản và đẩy ứng dụng khác ra đĩa. Nhưng file model đang được ánh xạ (tensor resident) và có handle đọc qua page cache, nên Windows đồng bộ cache ở mỗi lần đọc không đệm. Đo trên file này:

| Mỗi lần đọc | Không ai ánh xạ file | File đang ánh xạ |
| ---: | ---: | ---: |
| 1 MiB, 8 luồng | 3,2 GB/s | 1,8 GB/s |
| 4 MiB, 8 luồng | 3,6 GB/s | 2,6 GB/s |
| 16 MiB, 8 luồng | – | 3,2 GB/s |
| 32 MiB, 4 luồng | – | 3,3 GB/s |

RAM trống chứa nổi thêm một bản (từ 2,5 lần số byte cần đọc) thì đọc qua page cache, để lần mở sau lấy từ RAM. Linux luôn đọc qua page cache.

**Card không phải chờ.** Luồng chính tạo runtime CUDA và chép trọng số resident trong lúc các luồng nền đọc expert. Tensor resident được xin nạp trước bằng một lệnh (`PrefetchVirtualMemory`, `madvise`), không thì từng lần lỗi trang nhỏ sẽ xếp hàng sau các lần đọc lớn.

**Ghim theo từng lớp.** Mỗi lớp vào RAM là ghim luôn, nên lúc driver từ chối ở khoảng 15 GiB và phải thử chừa chỗ, ổ đĩa vẫn đang đọc. Luật của `LLMK_GPU_PIN_RAM=auto` giữ nguyên: chỉ ghim sớm khi RAM trống trừ phần còn phải nạp đủ 2 GiB, và nạp xong thì xét lại bằng RAM trống thật. Thiếu thì huỷ hết.

Expert vào cache theo thứ tự trong file, không theo lớp nào đọc xong trước, nên thứ tự LRU giống bản cũ.

## Các chế độ khác

- **CPU** (`--cpu`): 23,0 xuống 10,2 giây. Tensor resident cũng đọc song song.
- **Ít RAM** (LRU, `--ram 8GiB`): 7,5 xuống 7,0 giây. Chế độ này không nạp trước expert nên chỉ được lợi ở bước chép trọng số lên card.
- **RAM thiếu lúc mở** (ứng dụng khác chiếm thêm 2,5 GB): vẫn mở được, 10 giây, không ghim.

`LLMK_LOAD_READ` đổi số luồng đọc, mặc định 4. Một luồng mất 9,8 giây cho phần nạp; 8 luồng không nhanh hơn 4 vì ổ đĩa đã chạm trần (3,5 GB/s).

## Kiểm tra

Dump logits trùng byte bản trước: 12 prompt của cổng m5 và 14 cấu hình của `accept.sh`. Test đơn vị so từng expert nạp nền với cách đọc từng expert, bỏ lượt nạp giữa chừng, và file bị cắt ngắn sau khi mở.

Chưa đo trên Linux, trên ổ cứng quay và trên máy đủ RAM để đọc qua page cache.

## Còn lại

Phần nạp giờ bằng tốc độ ổ đĩa. Muốn nhanh hơn nữa phải trả lời trước khi nạp xong: đọc riêng expert mà prompt cần rồi nạp phần còn lại trong lúc viết.
