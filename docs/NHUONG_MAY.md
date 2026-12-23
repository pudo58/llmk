# Nhường máy

**24/12/2026.** Khi ứng dụng khác cần card, `llmk api` trả bớt VRAM mà vẫn trả lời tiếp, rồi lấy lại khi họ xong. Hội thoại không mất, không phải mở lại model. Chạy trên Windows với card NVIDIA; tắt bằng `LLMK_SHARE=0`.

## Vì sao cần

Windows cho mọi tiến trình xin quá VRAM thật, rồi đẩy bớt sang RAM mà không báo cho ai. Card 8 GB đang chứa llmk mà mở thêm một ứng dụng cần 3 GB thì hai bên liên tục đẩy nhau ra, và cả hai cùng khựng. llmk chịu được cảnh ít VRAM vì phần lớn VRAM là cache expert, gỡ expert nào thì expert đó tính trên CPU.

## Đo

RTX 4060 8 GB, Qwen4-35B-A3B Q4_K_M. Kẻ giành card là một chương trình CUDA giữ VRAM và quét qua hết phần đó liên tục trong 10 giây.

| Giành 3 GB lúc llmk đang viết | Không nhường | Nhường |
| --- | --- | --- |
| Ứng dụng kia, GB/s từng giây | 7, 15, còn lại khựng hẳn | 8, 55, 55, 55, 54, 54 |
| llmk, token mỗi giây | 0–64, 6 trên 11 giây là 0 | 1 giây khựng, rồi 40–52 |
| llmk sau khi họ xong | 75 | 77 |

| Giành lúc llmk đang nghỉ, rồi hỏi | 3 GB | 5 GB |
| --- | ---: | ---: |
| Ứng dụng kia, GB/s sau hai giây đầu | 52–69 | 25–49 |
| llmk viết | 42 token/s | 14 token/s |
| llmk đọc 3.030 token | 872 token/s | 1.155 token/s |
| llmk viết sau khi họ xong | 71 token/s | 68 token/s |

Mỗi ô là một lượt đo, dùng để thấy cỡ chênh chứ không để so vài phần trăm.

## Cách làm

**Biết ai đang thiếu.** Một luồng đọc bộ đếm hiệu năng của Windows nửa giây một lần (`llmk-core/src/probe/rivals.rs`, dưới 1 ms mỗi lần). Phần một tiến trình bị đẩy ra bằng phần nó đã xin trừ phần đang nằm trên card và phần vốn ở RAM. Card được nhận ra bằng LUID nên máy nhiều card không nhầm. Ứng dụng để yên cũng bị đẩy bớt mà không cần lấy lại, nên llmk học mức bình thường của từng tiến trình: card còn chỗ mà hai giây không lấy thì phần thiếu đó không tính.

**Quyết định** (`decoder/share.rs`). Thiếu bao nhiêu thì nhường bấy nhiêu cộng 256 MB, trừ phần card còn trống. Chính llmk bị đẩy ra cũng tính là thiếu: so sổ cấp phát của llmk với số Windows báo. Yên 5 giây và còn trống từ 512 MB thì lấy lại.

**Nhường và lấy lại** (`gpu/rt/share.rs`). Chạy giữa hai token, hai lô prefill, hoặc lúc rảnh. Expert cũ nhất bị gỡ trước, giữ lại ít nhất 64. Sau đó `mem_info` báo hết chỗ ở mức đã nhường, nên cache expert không lớn lại; vùng tạm bắt buộc phải có vẫn cấp được, nên nhường nhiều tới đâu cũng không làm hỏng câu trả lời. Lấy lại thì chép về đúng những expert đã gỡ, 64 expert mỗi token.

**Prompt dài** (từ 256 token mỗi lô) mượn lại đủ chỗ cho vùng tạm và 512 expert, đọc xong thì nhường tiếp. Không mượn thì cả lô tính trên CPU và mất hàng phút.

## Giới hạn

- Từ lúc họ giành tới lúc llmk nhường mất nửa tới một giây, trong đó cả hai vẫn khựng.
- Nhường tối đa tới khoảng 2,2 GB: trọng số luôn nằm trên card, hội thoại và 64 expert.
- Chỉ `llmk api` nhường. `run`, `bench`, `serve` và chế độ tất định giữ nguyên VRAM.
- Card được giao thêm hay bớt expert thì logits lệch số lẻ cuối, như mọi lần cache đổi ([TAT_DINH](TAT_DINH.md)).
- Mới thử với chương trình giành card giả lập, chưa đo với game.
- Linux không có gì để đọc: ở đó xin quá VRAM thì bị từ chối ngay, nên ứng dụng mở sau phải tự xoay.
