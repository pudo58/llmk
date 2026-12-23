# Chọn token bằng bản phác LM head

**23/12/2026.** Khi sinh greedy, card không còn đọc cả LM head (417 MB, 248.320 hàng) cho mỗi token. Nó chấm thô mọi hàng trên một bản phác 2 bit (129 MB), rồi chỉ chấm thật những hàng còn cơ hội đứng đầu. Token được chọn luôn là token có điểm thật cao nhất trong các hàng đã chấm thật, tính bằng đúng thân kernel `q6gemv2`.

## Cách làm

**Bản phác.** Mỗi hàng `w` được xấp xỉ bằng `scale * v`, mỗi cột của `v` là `a + 0,538 * b` với `a, b = ±1`: bốn mức quanh ngưỡng 0,982 lần căn trung bình bình phương của hàng. `scale = |w|² / (w · v)` để phần của `x` cùng hướng với `w` không bị co lại; nếu lấy thang bình phương tối thiểu thì điểm của token đứng đầu bị chấm thấp có hệ thống. Kèm mỗi hàng là sai số `e = |w - scale * v| / sqrt(2048)`, nên `|x| * e` là độ lệch chuẩn của điểm thô.

**Ba kernel** (`gpu/gen_sketch.py`):

1. `sketch_scan` lập bảng tổng `±x` cho từng nhóm 4 cột (32 KB trong shared memory), rồi tra bảng cho mọi hàng. Ghi cận trên `điểm thô + 10 * |x| * e` của mỗi hàng và hàng thô tốt nhất của mỗi 256 hàng.
2. `sketch_seed` chấm thật 970 hàng tốt nhất đó. Khoá lớn nhất là điểm sàn.
3. `sketch_exact` chấm thật mọi hàng có cận trên chạm tới điểm sàn.

Khoá xếp như `greedy_tile`: điểm bằng nhau thì ID lớn hơn thắng, NaN thì quay về đường lấy cả logits.

**Nhiều token đứng đầu.** Khi bật [độ ngẫu nhiên](API.md#độ-ngẫu-nhiên) với `top_k` từ 1 đến 256, hai kernel sau được thay bằng ba kernel:

1. `sketch_seeds` ghi điểm thật của từng hàng trong 970 hàng tốt nhất.
2. `sketch_rank` lấy điểm hạng `k` trong số đó làm điểm sàn. Đó là điểm thật của `k` hàng có thật, nên không vượt điểm hạng `k` của cả bảng.
3. `sketch_lead` chấm thật mọi hàng có cận trên chạm tới sàn và ghi các hàng đạt sàn vào danh sách.

Host xếp danh sách, giữ `k` hàng đầu rồi bốc. Danh sách tràn 1.024 hàng, có NaN, hoặc `top_k` ngoài khoảng trên thì tải cả logits về như trước. Trên Qwen4, cùng một văn bản, tải cả logits tốn thêm 1,9 ms mỗi token so với greedy, còn lọc 20 token trên card tốn thêm 0,4 ms (78,2 còn 75,7 token/s, 6 cặp xen kẽ, 200 token). `sketch_lists_the_same_leaders_as_the_full_logits` so danh sách với logits đầy đủ, trùng từng bit.

## Có an toàn không

Đây là cận theo thống kê, không phải chứng minh. Token đúng chỉ bị bỏ sót khi điểm thô của nó thấp hơn điểm thật quá 10 độ lệch chuẩn. Đo trên logits thật của 12 prompt, 72 bước, khoảng 18 triệu điểm:

- lệch lớn nhất theo chiều nguy hiểm, trên mọi hàng: 7,9 độ lệch chuẩn;
- của chính token được chọn: 1,9;
- số hàng phải chấm lại: trung vị 26 và 215 trong hai nhóm prompt, nhiều nhất 45.406.

Số hàng chấm lại tự tăng khi các điểm sát nhau, nên trường hợp khó chậm đi chứ không sai đi.

Kiểm tra: 12 prompt, mỗi prompt 250 token, với số expert trên card cố định, `LLMK_GPU_G4=1` (quét hết) và `2` (bản phác) cho cùng 3.000 token. Test đơn vị so hai cách trên 200 vector ngẫu nhiên, gồm vector có vài chiều rất lớn, điểm bằng nhau, vector 0 và NaN.

## Giá phải trả

Bản phác cùng vùng làm việc chiếm 124 MiB VRAM, tức 64 slot expert trên RTX 4060 (2.432 còn 2.368), và 0,4 giây lúc mở model. Không dựng khi card còn dưới 1.024 slot expert, khi card vừa đủ giữ mọi expert mà thêm bản phác thì không đủ nữa, hoặc khi LM head không phải Q6_K 2.048 cột.

Mặc định `LLMK_GPU_G4=2`. Đặt `1` để quét hết, `0` để tải cả logits về CPU.

**Đã thử, không dùng.** Bản phác 1 bit (79 MB) có sai số gấp 1,7 lần: ở cùng ngưỡng, trung bình phải chấm lại 54.000 đến 101.000 hàng, tốn hơn phần tiết kiệm được.
