# Kiểm một thay đổi

Một lệnh, chạy ở gốc repo:

```powershell
python -X utf8 ref/check.py
```

Lệnh dựng `llmk`, chạy sáu nhóm dưới đây rồi in `ĐẠT` hoặc danh sách chỗ hỏng. Mã thoát là số nhóm hỏng.

| Nhóm | Kiểm gì | Cần card | Thời gian |
| --- | --- | :---: | ---: |
| `code` | định dạng, `ref/limits.py`, PTX khớp script sinh, clippy, biên dịch cho ARM | | 20 giây |
| `unit` | `cargo test`, có test kernel trên card | có | 45 giây |
| `chat` | giữ, lùi, lưu xuống đĩa và xen kẽ hội thoại trên model thật | có | 3 phút |
| `prompts` | 12 đoạn văn, 32 bước ép token: logits trùng từng byte với bản chuẩn | có | 2 phút |
| `loading` | như `prompts` nhưng chạy khi model còn đang nạp vào RAM | có | 2 phút |
| `configs` | 14 cấu hình RAM, VRAM và ghim: logits trùng từng byte | có | 5 phút |
| `kl` | độ lệch so với FP32, chỉ chạy khi gọi tên | có | 17 phút, 3 phút nếu đã giữ bản FP32 |

Thời gian đo trên RTX 4060 và i5-13400F, khi `target` đã có bản dựng trước. Cả sáu nhóm đầu mất khoảng 13 phút. Chọn nhóm bằng tên: `python -X utf8 ref/check.py code unit`; chọn từng đoạn văn hay cấu hình bằng `--only docs,rust`.

**Cần gì.** Python 3.9 trở lên, không cần thêm thư viện. Các nhóm dùng model tìm file ở `--model`, rồi `LLMK_GGUF`, rồi `~/models/Qwen4-35B-A3B-Q4_K_M.gguf`, và cần khoảng 24 GB RAM trống. Tắt `llmk` đang chạy trước: nó giữ VRAM nên kết quả sẽ khác. Script tự bỏ mọi biến `LLMK_*` đang đặt.

## Đọc kết quả

- **`trùng`**: logits của mọi bước giống hệt bản chuẩn tới từng bit. Thay đổi không đụng tới phép tính.
- **`KHÁC`**: có ít nhất một bit khác. Dump và log được giữ lại, đường dẫn in ở dòng cuối. Chạy lại với `--old BẢN_CŨ` để biết khác nhiều hay ít.
- **`HỎNG`**: chương trình lỗi, test trượt, hoặc bộ lọc không chạy đủ số test.

Phần lớn thay đổi (tách file, đổi lịch chạy, đổi chỗ đặt expert) phải `trùng`. Khác một bit thường là có lỗi thật: sai thứ tự cộng, đọc vùng nhớ chưa ghi xong, hay dùng nhầm kernel. Phép so rất nhạy: đổi hệ số `2.0` của HC thành `2.0000002` thì cả ba đoạn văn và bốn cấu hình đem thử đều `KHÁC`.

## Cố ý làm đổi số lẻ

Kernel nhanh hơn nhưng cộng theo thứ tự khác thì không thể trùng byte. Khi đó:

1. `python -X utf8 ref/check.py kl` phải đạt. Nhóm này sinh lại bản FP32 đi từng token, kiểm bản đó đúng mã đã khoá, rồi đo KL từng bước của bản mới trên cả 12 đoạn.
2. Ghi lý do và số đo KL vào patch.
3. Lưu mã chuẩn mới: `python -X utf8 ref/check.py --save --exe BẢN_ĐÃ_ĐẠT`, và commit `ref/fixtures/gate/hashes.json` cùng thay đổi đó.

**Luật của nhóm `kl`** (cổng KL v2, 15/12/2026). Bốn bản đối chứng cùng tính bằng FP32 nhưng cộng theo thứ tự khác nhau, nên độ lệch của chúng là nhiễu không tránh được. Bản mới được chấm bằng ba con số, và không được lệch nhiều hơn mức mà chính một bản đối chứng lệch khi bị đem ra chấm cùng cách:

| Chỉ số trên 384 bước | Cho phép | `4622677` |
| --- | ---: | ---: |
| Bước có KL vượt trần | 60 | 54,5 |
| Đoạn có KL trung bình vượt | 4 | 3,0 |
| Lỗi token đứng đầu mới | 8 | 7,0 |

Mức cho phép tính lại từ `kl_controls.json` mỗi lần chạy, và `--data` kiểm nó vẫn là 60, 4, 8. **Không nới.** Bản hiện tại đã dùng gần hết phần được phép, nên thay đổi làm đổi số lẻ tiếp theo rất dễ trượt.

`--keep THƯ_MỤC` giữ bản FP32 (380 MB) để lần sau khỏi sinh lại.

## Trên máy khác

Mã băm trong `hashes.json` ghi theo tên card và CPU, vì expert không nằm trên card được tính bằng CPU và mỗi đời CPU có thể làm tròn khác. Máy chưa có mã thì có hai cách:

```powershell
# So thẳng với bản dựng từ main, không cần mã băm. Khác thì in KL và số token đứng đầu trùng nhau.
python -X utf8 ref/check.py prompts configs --old C:\ban-main\llmk.exe

# Hoặc lưu mã cho máy này một lần, từ một bản đã biết là đúng.
python -X utf8 ref/check.py --save --exe C:\ban-main\llmk.exe
```

## CI

GitHub không có card nên chỉ chạy phần `code`, test không cần model, và `ref/check.py --data` (dữ liệu chuẩn còn đủ). Ai ghép một thay đổi đụng tới đường tính thì phải tự chạy các nhóm cần card và ghi kết quả vào pull request.

## Dữ liệu

Nằm ở `ref/fixtures/gate/`:

- `prompts.txt`: 12 đoạn văn ở dạng id (văn Việt, Anh, Pháp, Nhật, Trung, mã Rust và Python, CSV, tài liệu của repo) kèm 32 id mà bản FP32 sinh ra. Các bước ép theo id này nên mọi bản được so trên cùng một chuỗi.
- `hashes.json`: SHA-256 của dump logits, theo máy, và dấu của file model.
- `kl_controls.json`: KL và token đứng đầu của bốn bản đối chứng, và mã của bản FP32.

Code: `ref/check.py`, `ref/gate/`.
