# Thiết kế: tokenizer văn bản cho llmk

**Trạng thái:** patch 1 đến 9 đã xong, dừng ở EOS và in dần cũng đã có. NFC chưa làm, nên cờ `--normalization` chưa tồn tại. Phần dưới là bản thiết kế viết trước khi có code.

Thêm crate `llmk-tok` chạy trên CPU. Crate này chuyển văn bản thành token ID trước khi gọi decoder, rồi giải ID sinh ra thành văn bản. Đường ID hiện có (`--ids-file`, `serve gen`) giữ nguyên, decoder không phụ thuộc tokenizer, nên dump logits của Qwen4 không đổi một byte.

Tài liệu gộp bản nháp của Claude và thiết kế của astra (GPT 6.3, `v3_1213/gpt/design-tok1.md`). Mọi kết luận về hành vi dưới đây có bằng chứng từ `llama-tokenize.exe` bản b13171, dùng như hộp đen: không đọc mã nguồn của nó. Dữ liệu thí nghiệm ở `C:/Users/ADMIN/llmk-opt/v3_1213/tok/` (`real.tsv` 498 hàng, `split.tsv` 115 mẫu ranh giới), ngoài repo. Số thời gian và RAM trong bản thiết kế là ước lượng. Bản đã viết giữ 8.041.329 byte (7,67 MiB) cho mỗi model.

## Dữ liệu trong GGUF

- Cả hai model dùng `tokenizer.ggml.model = gpt2`, tức BPE mức byte, với 248.320 token và 247.587 merge.
- `tokens` và `merges` trùng hệt giữa Qwen4 và Qwen3.6.
- Có bốn chỗ khác nhau:
  - **`pre`:** Qwen4 là `qwen4`, Qwen3.6 là `qwen35`.
  - **`token_type`:** khác đúng sáu ID: `<tool_call>`, `<tool_response>`, `<think>` và ba thẻ đóng tương ứng. Qwen4 gán loại 3 (control), Qwen3.6 gán loại 4 (user-defined).
  - **NFC:** Qwen3.6 có `normalizer.nfc = true`, Qwen4 không có khoá này.
  - **Chat template:** mỗi model một bản.
- EOS là 248046 (`<|im_end|>`). Không model nào thêm BOS hay EOS tự động. ID 248044 (`<|endoftext|>`) là padding, không dùng để dừng.
- Bộ đọc GGUF hiện bỏ qua mọi mảng chuỗi: nhánh `elem == 8` gọi `skip_string` (`crates/llmk-core/src/gguf/read.rs`). Hai mảng `tokens` và `merges` mỗi mảng gần 5 MB, vượt ngưỡng 4 MiB của mảng số. Vì vậy patch đầu tiên phải thêm cách đọc chọn lọc.

## Quy tắc tách đã suy ra

**Tiền tách giống nhau ở hai model.** Trên 115 mẫu (chữ Việt dựng sẵn và tổ hợp, CJK, Devanagari, emoji ghép, số Ả Rập và La Mã, `\r\n`, tab, NBSP, U+2028, code, viết tắt `'s 'LL`), hai cấu hình cho cùng ranh giới 115/115. Máy tách viết tay quét từng ký tự và lấy nhánh đầu tiên khớp:

1. Hậu tố viết tắt ASCII `'s 't 're 've 'm 'll 'd`, không phân biệt hoa thường.
2. Một dãy chữ hoặc dấu kết hợp (L ∪ M), có thể đứng sau đúng một ký tự không phải chữ, số hay CR/LF.
3. Một chữ số (N), từng chữ số một.
4. Một space tuỳ chọn, rồi một dãy dấu câu hoặc ký hiệu, rồi toàn bộ CR/LF liền sau.
5. Khoảng trắng có CR/LF: lấy tới hết CR/LF cuối cùng.
6. Khoảng trắng còn lại: nếu chưa hết văn bản thì chừa ký tự trắng cuối cho mảnh sau.

Bảng Unicode cần cho L ∪ M, N và khoảng trắng gồm khoảng 870 dải, tổng cỡ 7 KB. Bảng sinh từ `unicodedata` của Python (Unicode 15.0) bằng `ref/gen_tok_unicode.py` và đặt trong `llmk-consts/src/tok/`. CI sinh lại và báo lỗi nếu khác, như với PTX. Không dùng `str.isspace()` của Python vì nó coi U+001C là khoảng trắng, còn bản đối chiếu thì không.

**BPE khác nhau theo `pre`.** Đây là phát hiện quan trọng nhất của astra:

- **`qwen4` tra nguyên đoạn trước.** Nếu cả đoạn sau tiền tách là một token có sẵn thì dùng luôn ID đó; chỉ khi không có mới ghép theo merge.
- **`qwen35` luôn ghép theo thứ tự merge.**

Có 201 token thường mà không merge nào tạo ra được; với cả 201, Qwen4 cho một ID còn Qwen3.6 thì không. Ví dụ `俱乐部`: Qwen4 cho `104328`, Qwen3.6 cho `98112 96404 95938`. Thử trên hai GGUF tí hon chỉ khác `pre` cũng xác nhận: `abc` → `[259]` với qwen4, `[257, 99]` với qwen35.

Quy tắc ghép đã kiểm:
- Cặp kề có **rank** nhỏ nhất được ghép trước. Rank là vị trí trong danh sách merge, không suy từ ID.
- Hai cặp cùng rank thì chọn bên trái.
- Không ghép qua ranh giới đoạn.

Cài bằng mảng nút liên kết và `BinaryHeap` của thư viện chuẩn.

## Bảng merge và RAM

Chuyển ký hiệu GPT-2 (`Ġ` là space, `Ċ` là LF) về byte thật một lần lúc nạp. Bảng merge lưu dạng `(trái, phải) → (rank, ID đích)`, sắp theo cặp để tìm nhị phân. Dữ liệu thường trú khoảng 6,7 MiB (Qwen3.6) và 7,7 MiB (Qwen4), cộng thêm bảng tra nguyên đoạn cho Qwen4. Đỉnh lúc dựng ước 30–45 MiB. Mục tiêu nạp dưới 500 ms; đo bằng 20 lượt, báo trung vị và p95. Nếu tìm nhị phân chậm thì đổi sang `HashMap`.

## NFC: cần quyết định

Metadata của Qwen3.6 bật NFC, nhưng bản đối chiếu bỏ qua cờ này. Ví dụ `e` + U+0301 vẫn ra `68 52033`, không thành `é` = `933`. Có hai lựa chọn:

- **Theo bản đối chiếu (Verbatim):** khớp llama.cpp, nên mọi phép so độ chính xác hiện có vẫn dùng được.
- **Theo metadata (NFC):** đúng với tokenizer gốc mà người làm model khai báo.

Thực tế hai cách chỉ khác nhau khi đầu vào ở dạng tổ hợp. Văn bản gõ từ bàn phím thường đã ở dạng dựng sẵn.

Đề xuất:
- Bản đầu dùng Verbatim cho cả hai model.
- NFC để patch cuối, bật bằng `--normalization model`.
- Khi đã có NFC, mặc định cho Qwen3.6 do người dùng chọn.

Bảng NFC (phân rã, lớp kết hợp, cặp ghép, Hangul tính bằng công thức) thêm khoảng 40–55 KB.

## Token đặc biệt

**Mặc định là `--special literal`.** Văn bản người dùng gõ không bao giờ thành token điều khiển: `<|im_start|>` gõ vào sẽ được mã hoá như chữ thường. Hai cờ để khớp bản đối chiếu:

- `--special all` nhận cả loại 3 và loại 4, tương ứng mặc định của llama.cpp.
- `--special user` chỉ nhận loại 4, tương ứng `--no-parse-special` của llama.cpp.

Loại token tra theo tên khi nạp. Không suy từ dải ID hay dạng `<|...|>`, vì cách đó bỏ sót `<think>`.

## Chat

Không viết bộ thông dịch Jinja. Hai template thật dài 11.670 và 7.816 ký tự, có macro, vòng lặp, nhánh tool và media. Hỗ trợ một nửa cú pháp dễ cho prompt sai mà không báo lỗi. Thay vào đó, viết cứng ChatML cho mỗi model: một system tuỳ chọn, một lượt user, và mở đầu lượt assistant. Cấu trúc ghép bằng ID, nội dung người dùng đi đường literal.

| | Qwen4 | Qwen3.6 |
|---|---|---|
| System bắt buộc | `Reasoning effort is set to high.`, hoặc `off` khi tắt thinking | không có |
| Nội dung user | giữ nguyên | trim hai đầu |
| Mở đầu assistant khi bật thinking | `<\|im_start\|>assistant\n<think>` | `<\|im_start\|>assistant\n<think>\n` |
| Khi tắt thinking | `<\|im_start\|>assistant\n<think></think>` | `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` |

Template được nhận diện bằng độ dài và FNV-1a 64 bit. Template lạ thì `--chat` báo chưa hỗ trợ, còn raw và ID vẫn chạy. Bốn prompt `Xin chào` (hai model, bật và tắt thinking) đã dựng tay và so với bản đối chiếu. Lịch sử nhiều lượt, tool và ảnh để sau.

## Giải mã

Ghép byte của mọi ID rồi mới giải UTF-8. Một ký tự có thể trải nhiều token: `👩` là `9008 239 102`. Bộ giải theo luồng giữ đuôi UTF-8 chưa đủ, tối đa ba byte, và xử lý phần còn lại một lần ở `finish`.

Mặc định:
- ẩn token loại 3, 4 và 5; cờ `--show-special` để hiện;
- khi chat có thinking, ẩn phần trước `</think>`; cờ `--show-thinking` để hiện;
- dừng hiển thị ở EOS đầu tiên của phần mới sinh.

API decode hiện chỉ trả kết quả khi xong, nên bản đầu vẫn có thể tính tới `max-new` dù gặp EOS sớm. Muốn sinh dừng thật ở EOS và in dần từng token thì cần đổi API decoder. Đó là việc riêng, không nằm trong các patch này.

## CLI

```text
llmk tokenize --model M.gguf --prompt "Xin chào"
llmk run --model M.gguf --prompt "Hà Nội ở đâu?" --chat --thinking off --ctx 4096 --max-new 128 --ram 24GiB
llmk bench --model M.gguf --prompt-file p.txt --ctx 4096 --max-new 32 --ram 24GiB
```

- **Đầu vào:** `run`, `bench` và `tune` nhận đúng một trong ba: `--ids-file`, `--prompt` hoặc `--prompt-file`.
- **`tokenize`:** in ID theo cùng định dạng `--ids-file` đọc vào, và không cần ctx hay RAM.
- **`run` với văn bản:** in phần văn bản mới sinh; `--output ids` cho dạng cũ.
- **`bench`:** giữ nguyên đầu ra JSON.
- **`tune`:** mã hoá một lần, rồi truyền file ID cho các tiến trình con như hiện nay.
- **`serve`:** thêm hai lệnh `text MAX_NEW PAYLOAD` và `chat MAX_NEW on|off PAYLOAD`, trả lời bằng `ok-text …` hoặc `stopped-text …`.
  - Payload dùng escape `\n \r \t \\`.
  - Payload không được đi qua `line.trim()` hay `split_whitespace`, vì sẽ mất khoảng trắng.
  - Giao thức `gen`, `ok`, `stopped`, `err`, `stop`, `quit` giữ nguyên.

## Kiểm

| Tầng | Điều kiện đạt |
|---|---|
| GGUF tí hon tự dựng trong test (CI) | Đúng ID từng vị trí. Dữ liệu hỏng trả lỗi, không panic. |
| Ranh giới tách (`split.tsv`, CI) | 115/115 mỗi profile, đúng offset byte |
| Vòng kín và giải theo luồng (CI) | `decode(encode(x)) == x` trên 10.000 chuỗi seed cố định. Kết quả theo luồng ở mọi điểm cắt trùng với giải một lần. |
| GGUF thật (`#[ignore]`, cần model) | 498/498 dãy trùng hoàn toàn với `real.tsv`, cộng bốn prompt chat |
| Hồi quy Qwen4 | Đường ID trùng byte: `accept.sh` 0/14 lệch, m5 12/12 |

`sub8x256k8.gguf` mang vocab đầy đủ của Qwen3.6, nên dùng được cho smoke test tại máy. CI không có model, vì vậy mẫu thật chỉ chạy trên máy có GGUF trước khi ghép.

## Thứ tự patch

| Patch | Phạm vi | Ngày |
|---:|---|---:|
| 1 | `llmk-core` đọc chọn lọc mảng chuỗi GGUF; fixture GGUF tí hon | 1 |
| 2 | Crate `llmk-tok`: bảng byte, loại token, rank, `decode_bytes` | 1,5 |
| 3 | Sinh bảng Unicode, máy tách dùng chung | 1 |
| 4 | Merge, tra nguyên đoạn cho `qwen4`, token đặc biệt, encode raw | 1,5 |
| 5 | Giải UTF-8 theo luồng, chính sách hiển thị | 0,75 |
| 6 | `tokenize`, `run`, `bench` nhận văn bản | 1 |
| 7 | `tune` nhận văn bản | 0,5 |
| 8 | Chat hai model, bật/tắt thinking, chống chèn thẻ | 1 |
| 9 | `serve` thêm `text` và `chat` | 1 |
| 10 | NFC theo metadata | 1,5 |
| 11 | Tài liệu, đo RAM và thời gian, ma trận hồi quy | 1 |

Tổng khoảng 12 ngày công. Sau patch 6 (khoảng 7 ngày) đã gõ prompt và đọc được kết quả ở dạng raw. Hai việc còn để ngoài, mỗi việc ước thêm 1–2 ngày:
- sinh dừng thật ở EOS và in dần từng token;
- đóng gói vocab con để CI chạy mẫu thật.

Bước tiếp theo là patch 1, kiểm ngay bằng hai GGUF tí hon chỉ khác `pre`. Chúng buộc bản đầu xử lý đúng cả thứ tự merge lẫn khác biệt giữa hai model.
