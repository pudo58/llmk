# G1 — Cache expert khi sinh token

Áp dụng cho Qwen4-35B-A3B, đường GPU top-8 trên 256 expert mỗi lớp sau prefill theo lô. Mỗi lần `prefill_warm` khởi tạo lịch sử decode riêng cho model. Bộ lọc mới không tham gia quá trình tính prompt theo lô.

| `LLMK_GPU_G1` | Hành vi |
|---|---|
| `0` | Tắt G1. Bộ lọc cũ nhận expert khi trượt lần thứ hai trong `LLMK_GPU_ADMIT` token, mặc định 16. |
| `1` | Cache theo lớp, xếp copy trước khi CPU tính phần trượt. Mặc định khi có danh sách làm nóng cache và người dùng không đặt `LLMK_GPU_ADMIT`. |
| `2` | Đã bỏ ở Đợt dọn cờ 3 (21/12/2026, `docs/DON_CO_LLMK.md`). Như 1, thêm dự đoán và tải trước tối đa một expert cho lớp kế; không nhanh hơn `1`. |

Nếu đặt cả hai biến, `LLMK_GPU_G1` điều khiển riêng nhánh decode có router trên GPU. Khi không có lô prefill cuối và không gọi `prefill_warm`, đường từng token cũ vẫn hoạt động. `LLMK_GPU_INSERT=0` chặn cả chèn và tải trước khi decode.

## Cách chọn expert

Mỗi lớp lưu hai lần trượt gần nhất của từng ID. Lần thứ ba được đưa vào cache nếu cả ba nằm trong khoảng 16 bước. Khi lớp đã có ít nhất 8 lượt trượt và dưới 1/8 trong số đó tái diễn trong 4 bước, khoảng này giảm còn 8. Hai bộ đếm giảm một nửa sau mỗi lần đạt 64 lượt trượt để thích nghi với thay đổi trong chuỗi sinh. Các lớp vẫn dùng chung vùng VRAM và chính sách loại LRU. Lớp ít tái sử dụng expert lấy ít slot mới hơn.

Sau khi router trả về ID và trọng số, G1 xếp DMA của các expert được nhận lên stream copy trước khi CPU nhân ma trận cho các lượt trượt. Phép tính hiện tại vẫn lấy phần trượt từ CPU. Stream copy đợi các kernel đang dùng slot cũ, router tiếp theo đợi bản copy rồi cập nhật bảng con trỏ expert.

Ở mức 2, xét 16 bước trước đó. Tìm những bước mà lớp hiện tại chọn ít nhất 6/8 ID giống lần này. Nếu hai bước đó cùng chọn một ID ở lớp kế và ID đủ điều kiện nhận khi trượt thêm một lần, có thể tải trước từ RAM. Chỉ tải khi đã có trong RAM và chưa có trên card. Không đọc SSD để dự đoán. Tính vào ngân sách chèn của lớp đích. Dự đoán sai chỉ thay đổi cache. Router vẫn chọn đủ 8 expert và trọng số. Phép tính CPU và GPU làm tròn khác nhau nên ID trên prompt khác có thể thay đổi.

## Đo lại

```powershell
cargo build --release
python ref/decode_cache_check.py --model $model --ids $ids --pairs 3
python ref/decode_cache_check.py --model $model --ids $ids --profile --cap 2048
python ref/decode_cache_check.py --model $model --ids $ids --profile --cap 2048 --mode 2
```

Script chạy tuần tự, đảo thứ tự mỗi cặp, so toàn bộ ID và báo tỷ lệ tốc độ theo cặp. Mặc định dùng 256 token sinh, context 4.352, RAM 24 GiB. Tiến trình con bỏ các biến `LLMK_*` kế thừa để tránh lệch cấu hình. Có thể đọc log `bench --json` có cả stdout và stderr bằng `--logs base.txt g1.txt`.

Trong profile, `moe_cpu_n` đếm expert tính trên CPU, `gpu_miss` đếm yêu cầu nạp mới vào GPU kể cả tải trước, `gpu_resident` là số slot thực tế đang dùng. `g1_mode` ghi chế độ đang bật. `g1_pf` đếm lượt tải trước thành công, `g1_hit` đếm số đó được router lớp tiếp theo dùng ngay trên GPU. Thời gian `moe_ins_ms` của G1 được đo trước phép tính CPU, nên có thể bao gồm cả thời gian lấy dữ liệu từ RAM.


## Kết quả trên RTX 4060 8 GiB ngày 13/12/2026

Model Qwen4-35B-A3B-Q4_K_M, mỗi lượt sinh 256 token, cùng bộ ID thử prefill, `--ctx 4352 --ram 24GiB --gpu`. Mỗi cấu hình khởi động lại tiến trình. Đọc dòng `generate`, không tính nạp model hay prefill vào tốc độ sinh.

### Giới hạn 2.048 expert, có profile, prompt 4.000 ID

| Chính sách | tok/s | Expert CPU/token | Yêu cầu nạp/token | Tải trước dùng ngay |
|---|---:|---:|---:|---:|
| Cũ | 39,70 | 25,36 | 6,68 | — |
| G1 mức 1 | 43,39 | 21,70 | 1,35 | — |
| G1 mức 2 | 43,10 | 21,77 | 1,50 | 8/41 |

Đây là các lượt phát triển có cùng trần VRAM. Cả hai mức G1 trùng 256/256 ID sinh với chính sách cũ. Mức 1 giảm khoảng 80% yêu cầu nạp. Trong 16 bước đầu số expert CPU tăng từ 54,12 lên 62,38 mỗi bước. Trong 240 bước sau giảm từ 23,44 xuống 18,98. Chi phí ở đoạn đầu quan trọng khi chỉ cần câu trả lời ngắn. Mức 2 chưa chứng minh được lợi ích nên giữ dạng thử nghiệm. Sau lượt đo này, mức 2 có thêm kiểm tra lịch sử khi lớp bị bỏ qua và trừ lượt dự đoán vào ngân sách chèn của lớp đích.

### VRAM tự động, tắt profile

Mỗi độ dài đo một cặp. Thứ tự cũ → mới ở 400 và 4.000, mới → cũ ở 2.000. Cache thực tế có thể thay đổi theo tải hệ thống. Mức tăng nhỏ cần được kiểm tra lại bằng nhiều cặp trên prompt khác.

| Số ID input | G1 tắt | G1 mức 1 | Chênh lệch | ID sinh trùng |
|---|---:|---:|---:|---:|
| 400 | 49,75 | 50,64 | +1,8% | 256/256 |
| 2.000 | 45,57 | 46,86 | +2,8% | 256/256 |
| 4.000 | 43,41 | 45,25 | +4,2% | 256/256 |

Sáu lượt tắt profile đều dùng cùng binary, thay đổi `LLMK_GPU_G1` giữa 0 và 1. Hash rút gọn của toàn bộ ID lần lượt là `BB-48-08-02-5A-F8`, `A7-1F-C4-39-4F-8A`, `59-DF-11-8F-3E-32`. Việc trùng các chuỗi greedy này không đảm bảo logits trùng từng byte.

### Xác nhận mặc định

Chạy lại bản release cuối với profile, trần 2.048 expert và không đặt `LLMK_GPU_G1` hay `LLMK_GPU_ADMIT`. Cả 256 bước báo `g1_mode=1`. Tốc độ 43,66 tok/s, trung bình 21,70 expert CPU và 1,35 yêu cầu nạp mỗi token, trùng 256/256 ID sinh với bản cũ cùng trần cache.
