# llmk v2 — Lộ trình và tiêu chí nghiệm thu

**Cập nhật 14/12/2026. D3–D6 đã triển khai; D7 mới có phần nhiều yêu cầu lần lượt trên một model (`llmk serve`).** [D0 và D1](D0_D1.md) đã có đối chứng và test reset. [D2](D2.md) dùng chung kế hoạch thực thi giữa các chuỗi và cho phép xem lựa chọn từng lớp bằng `LLMK_PLAN=1`. [D3](D3.md) thêm sổ bộ nhớ GPU và vòng đời vùng tạm, [D4](D4.md) đo MoE theo lớp, [D5](D5.md) thêm xác minh nhiều token (`LLMK_VERIFY`, mặc định tắt), [D6](D6.md) thêm `llmk tune`, [D7](D7.md) ghi phạm vi đã làm và phần chưa kiểm chứng được. Trên prompt đối chứng 4.000 ID (một đoạn 400 ID lặp 10 lần), mặc định đạt trung vị 48,8 output tok/s và `LLMK_VERIFY=14` đạt 64,3 (3 cặp, từng cặp ×1,31–1,33, ID trùng). Sau khi làm rẻ lượt kiểm (`D5k.exe`), cùng phép đo cho 82,8 khi bật so với 43,6 khi tắt (×1,89–2,00, ID trùng; hôm đo máy chậm hơn nên số mặc định thấp hơn); mốc 100 tok/s chưa đạt. Trên prompt ít lặp cả hai ở khoảng 39,9 tok/s: mốc 60 tok/s cho văn bản thường chưa đạt. Mục tiêu nghiên cứu đầu tiên là 60 tok/s cho một chuỗi greedy trên RTX 4060 8 GiB. Giữ riêng số đo một chuỗi và tổng thông lượng nhiều phiên. Xem [kiến trúc V2](ARCHITECTURE_V2.md).

## Điểm xuất phát

Mốc Git khi viết là `284910e` (Step B). Thư mục làm việc còn có các thay đổi prefill và G1–G4 chưa commit, gồm cả file chưa được Git theo dõi. **Chỉ checkout mốc đó sẽ thiếu các tối ưu đang đo.** Khi lập đối chứng, ghi cả mã nguồn thực dùng và SHA-256 của binary.

| Thành phần | Cấu hình hiện tại và bằng chứng |
|---|---|
| [Prefill](PREFILL_GPU.md) | Windows GPU mặc định dense stage 7. Một lượt 4.000 ID đạt 303,68 tok/s cho 3.999 token. KL tối đa so với đường từng token là 0,000720, vượt ngưỡng 0,0005 dù 8/8 ID trùng. |
| [G1](DECODE_G1.md) | Mức 1 tự bật sau prefill làm nóng cache đủ điều kiện nếu chưa đặt `LLMK_GPU_ADMIT`. Mức 2 thử tải trước expert lớp kế. |
| [G2](DECODE_G2.md) | Mức 2 mặc định trên nhánh sparse đủ điều kiện sau 2.048 vị trí. Lượt xác nhận 4.000 ID đạt 48,11 tok/s khi sinh 256 token. |
| [G3](DECODE_G3.md) | Mặc định 0. Mức 3 vừa gộp kernel DeltaNet vừa dùng CUDA Graph cho HC. Lợi ích thay đổi theo tải máy và chi phí khởi tạo. |
| [G4](DECODE_G4.md) | Mặc định 0. Mức 1 chọn top-1 theo nhóm trên GPU, mức 2 thêm dự đoán một token. Chưa có kết luận về tốc độ toàn model dưới tải ổn định. |

Khoảng 45–50 tok/s là tham chiếu lịch sử khi máy ít tải. Không dùng một con số cố định để chấm hồi quy trên máy đang chịu tải khác. Prompt 400 ID từng cho 255/255 dự đoán đúng ở G4, nên cần thêm mẫu ít lặp.

## Trình tự triển khai

| Giai đoạn | Tình trạng | Việc bàn giao | Tiêu chí nghiệm thu đề xuất |
|---|---|---|---|
| D0 · Đối chứng | Đã lưu đối chứng và tái hiện sai lệch KL | Bộ prompt, log gốc, thông tin môi trường, so sánh hai binary và báo cáo lỗi số học | Tái tạo được số đo, kiểm từng ID, tách prefill và decode, xác định trường hợp vượt KL và lưu được đầu vào tái hiện. |
| D1 · Quyền sở hữu | Đã triển khai, qua test reset CPU và GPU | Tách model, runtime, trạng thái chuỗi. Thêm reset và giữ API cũ | Nạp model một lần, chạy A → reset → B → reset → A. So với phiên mới khi cố định chính sách cache. Decoder khác không thể ghi đè hoặc xóa runtime đang dùng. |
| [D2 · Kế hoạch thực thi](D2.md) | Đã triển khai cho prefill và decode Qwen4exp | Lập kế hoạch theo lớp và pha, ghi rõ kernel đã chọn và đường dự phòng | Đối chiếu với đường cũ trên CPU, GPU, dense và sparse. Không còn tra lại metadata bất biến trong vòng lặp đã chuyển đổi. |
| [D3 · Bộ nhớ](D3.md) | Đã triển khai: sổ `LLMK_GPU_MEM`, giới hạn thử `LLMK_GPU_VRAM_LIMIT`, vùng tạm prefill, test reset qua mốc KV và thiếu VRAM | Thống kê đỉnh RAM/VRAM, gom vùng tạm, quản lý tuổi thọ Graph và slot | Chạy lặp prefill → decode → reset, tăng KV qua 4.096 → 4.097, thử thiếu VRAM. Không dùng địa chỉ cũ, không tăng bộ nhớ vô hạn, trả lại sức chứa expert. |
| [D4 · Lập lịch MoE](D4.md) | Đã đo theo lớp (`moe_layer`); 6 chính sách sẵn có không thắng G1 ổn định, mặc định giữ nguyên | Tách quyết định nơi tính khỏi quyết định giữ cache, theo dõi event và chi phí theo lớp | So với G1 cùng sức chứa. Không tính trùng hay thiếu expert, đo thời gian đợi combine và tok/s toàn vòng. Giữ chế độ cũ nếu chưa thắng ổn định. |
| [D5 · Xác minh nhiều token](D5.md) | Đã triển khai sau cờ `LLMK_VERIFY` (mặc định 0): ×1,89–2,00 trên prompt lặp sau khi làm rẻ lượt kiểm (trước là ×1,32), ×1,00 trên prompt ít lặp | Bản lưu phục hồi, verifier nhân quả, sau đó thử n-gram dài 2 rồi 4 token | Kiểm tra sai ngay, sai giữa, khớp hết, sát giới hạn context và `max_new`. So từng ID và trạng thái ở các bước sau phục hồi. Đo cả chi phí dự đoán sai. |
| [D6 · Tự hiệu chỉnh](D6.md) | Đã có `llmk tune` và `--tuned` | Đề xuất `llmk tune`, lưu cấu hình theo GPU, driver, model và ngân sách nhớ | Kết quả lặp lại được, cho phép ghi đè, bỏ cấu hình cũ khi phần cứng hoặc model đổi. |
| [D7 · Mở rộng](D7.md) | Mới có `DecodeSession` và `llmk serve` (nhiều yêu cầu lần lượt, dừng giữa chừng). CUDA Linux đã chạy trên RTX 4090 và L40 ([DECODE_FLOW](DECODE_FLOW.md)). Nhiều chuỗi đồng thời chưa làm | Tách riêng ba nhánh nhiều phiên, API và CUDA Linux | Kiểm thử cách ly phiên, hủy yêu cầu và thu hồi bộ nhớ. Kiểm chứng từng backend trên phần cứng tương ứng trước khi công bố hỗ trợ. |

Ưu tiên D0 → D1 → D2 → D3 → D4 → D5. Có thể đo và thiết kế vùng nhớ D3 ngay sau D1. D5 phụ thuộc cơ chế phục hồi của D1/D3 và độ chính xác của verifier. D6 và D7 có thể chia thành các đợt riêng. Giữ phạm vi từng đợt đủ nhỏ để quay lại đường chạy trước.

## D0 — Quy trình đối chứng

### 1. Chốt điều kiện thử

- [x] Ghi phiên bản source, hash binary, model, file ID, CPU, GPU, driver, RAM trống, VRAM trống, số slot expert thực cấp, chế độ preload/LRU và các biến `LLMK_*`. Lưu bản release đối chứng trước khi sửa code.
- [x] Dùng lại 400, 2.000 và 4.000 ID. Bổ sung văn bản tiếng Việt, mã nguồn, hội thoại ít lặp và trường hợp đi qua vị trí 2.048/2.049. Kiểm tra riêng 4.096/4.097 cho tăng KV. Chọn `ctx` đủ cho cả prompt và phần sinh.
- [x] Tách nhóm RAM 24 GiB preload và 8 GiB LRU. Không trộn hai nhóm khi tính tốc độ. Ghi nhận tải nền, tránh chạy hai bản model cùng lúc. Nếu tải thay đổi mạnh, lưu lượt đó kèm lý do và đo lại cặp.
- [x] Tách thời gian nạp, prefill, token đầu tiên và decode. Đặt `LLMK_TIMING=1` khi chạy riêng D1 để lấy thêm TTFT và phân vị p50/p95 từ token thứ hai.

### 2. Dùng công cụ hiện có

Các lệnh dưới đây chạy từ gốc repo trong PowerShell. Thay đường dẫn theo máy. Chạy từng khối độc lập và lưu cả mã thoát.

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --release -- -D warnings
cargo test --workspace --release
cargo build --release
git status --short
git rev-parse HEAD
Get-FileHash -Algorithm SHA256 target/release/llmk.exe
```

Ví dụ so mức 0 với mức 1 của G4. [decode_cache_check.py](../ref/decode_cache_check.py) xóa biến `LLMK_*` trong môi trường tiến trình con, đảo thứ tự từng cặp và kiểm tra ID. Dùng `--mode 2` để đo thêm dự đoán. Để so hai binary cùng mặc định, thay `--stage G4 --mode 1` bằng `--exe $a --candidate $b`. Thêm `--out-dir $newDir` để lưu từng log, thêm `--logits --cap 2048` khi kiểm từng byte.

```powershell
$model = 'C:/Users/ADMIN/models/Qwen4-35B-A3B-Q4_K_M.gguf'
$ids = 'C:/Users/ADMIN/llmk-opt/ids_4000.txt'
python -X utf8 ref/decode_cache_check.py --stage G4 --mode 1 --model $model --ids $ids --ram 24GiB --ctx 4352 --tokens 256 --pairs 3
```

Đo tính đúng của prefill bằng [prefill_check.ps1](../ref/prefill_check.ps1). Script chạy từng token, Step B, stage 7 và lặp lại stage 7. Thêm `-KeepDir $newDir` để giữ dump và log. Thêm `-ExpertCap 2048 -SweepStages` để kiểm cả các stage trung gian.

```powershell
$model = 'C:/Users/ADMIN/models/Qwen4-35B-A3B-Q4_K_M.gguf'
$ids = 'C:/Users/ADMIN/llmk-opt/ids_4000.txt'
pwsh -File ref/prefill_check.ps1 -Model $model -Ids $ids -Ram 24GiB -Ctx 4352 -MaxNew 8 -DenseStage 7 -MaxKL 0.0005
```

### 3. Đọc kết quả và quyết định

Dấu kiểm ghi nhận phép thử đã thực hiện. Kết quả KL phụ thuộc stage và điều kiện cache. Mốc 48,11 tok/s vẫn là tham chiếu lịch sử. Xem [bảng A/B và giới hạn phép đo](D0_D1.md).

- [x] Chạy ít nhất ba cặp xen kẽ cho mỗi cấu hình cần quyết định. Báo từng cặp, trung vị tỉ số tok/s mới/cũ và khoảng dao động theo prompt. Khi chênh lệch nằm trong nhiễu, đo thêm và giữ mặc định cũ.
- [x] Đo tốc độ không bật profile hoặc dump. Đo chẩn đoán riêng với cùng trần expert, kiểm tra số slot thực. `LLMK_PROFILE` hoặc `LLMK_LOGITS_DUMP` khiến G4 quay về đường cũ. `LLMK_GPU_KERNEL_PROFILE=1` tắt Graph của G3.
- [x] Với refactor giữ nguyên phép tính, đối chiếu ID và logits từng byte trong điều kiện xác định. Với prefill theo lô, kiểm tra lặp lại từng byte, chuỗi greedy, top-1, max |Δlogit| và KL tối đa ≤ 0,0005 so với cả hai đối chứng. Lưu vị trí đầu tiên khác nhau.
- [x] Nếu KL vượt ngưỡng, cố định sức chứa cache, đối chiếu từng stage và cùng tiền tố token. Tách thay đổi do prefill khỏi thay đổi expert CPU/GPU trong decode. Không nới ngưỡng để hợp thức hóa kết quả. D0 có thể ghi nhận lỗi tái hiện được, nhưng đường verify D5 phải qua kiểm tra riêng trước khi dùng mặc định.
- [x] Sau mỗi giai đoạn, cập nhật bảng tiến độ, cấu hình đã thử, kết quả, giới hạn và quyết định giữ hay tắt. Nêu rõ phần nào mới đo riêng kernel.
