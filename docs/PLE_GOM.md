# Gom hàng PLE và embedding theo lô (14/12/2026)

Làm mục 1–2 của [MO_HINH_HIEU_NANG.md](MO_HINH_HIEU_NANG.md). Prefill 4K văn bản thường tăng từ 209–223 lên 292 tok/s ở RAM 24 GiB. Ở LRU 8 GiB, prefill tăng từ 98,7 lên 119,5 tok/s. Logits trùng từng byte với bản trước, KL không đổi. Bản giữ là `P4.exe`.

## Vấn đề

Bảng `per_layer_token_embd.weight` có 128 × 160.003.584 phần tử Q5_0, 88 byte mỗi hàng, tổng 14,08 GB. Mỗi token cần 16 hàng, chọn bằng băm n-gram. Prompt 3.999 ID văn bản thường cần 40.521 hàng phân biệt, prompt lặp cần 2.512.

Trước đây mỗi token gọi `gather_rows` riêng, và mỗi hàng thiếu đọc tuần tự qua một handle. Một lần đọc ngẫu nhiên mất khoảng 110 µs, nên prefill văn bản thường tốn 4,6 s chỉ để gom PLE. Decode mỗi token thiếu khoảng 14 hàng, tốn khoảng 1,8 ms, và phần này chưa nằm trong bộ đếm profile nào.

## Thay đổi

- `cache/row_cache.rs`, `gather_rows_cached_by`:
  - khử trùng hàng trong một lời gọi, tra row cache, gom mọi hàng thiếu, sắp theo offset;
  - gọi hàm đọc một lần cho cả lô;
  - chèn vào cache theo thứ tự xuất hiện đầu (như đọc từng hàng), rồi chép các hàng lặp.

  LRU của row cache dùng thêm `BTreeMap` theo lần dùng, nên đuổi hàng cũ nhất không còn phải quét cả bảng.
- `session/row_pool.rs`: nhóm luồng đọc bền, tạo ở lần gom đầu tiên có từ 2 hàng thiếu. Mỗi luồng giữ một handle có đệm riêng, vì handle đồng bộ của Windows xếp hàng các lần đọc. Số luồng lấy từ `LLMK_ROW_READ`, mặc định 16, giới hạn 1–64; đặt `1` thì đọc tuần tự.
  - Luồng panic thì lời đọc trả lỗi.
  - Không tạo đủ 2 luồng, hoặc nhóm hỏng, thì đọc tuần tự bằng reader chính.
- `exp/ple.rs`: `batch_rows` băm hàng cho cả lô, chỉ giữ `ngram - 1` token cuối của lịch sử làm tiền tố. `gather_many` gom một lần cho cả lô. `gather` một token gọi lại `gather_many`.
- `exp/forward.rs`: prefill theo lô gom PLE cả lô một lần.
- `embedding.rs`, `gather_bound_many`: prefill, lượt kiểm D5 và lượt nạp lại D5 gom embedding cả lô một lần.
- `io.rs`: `FileReader` giữ đường dẫn tuyệt đối lúc mở. `reopen` và `reopen_buffered` báo lỗi nếu file mở lại có kích thước khác.
- Dòng `LLMK_PROFILE` có thêm hai trường:
  - `ple_gather_ms`: thời gian gom, gồm băm, tra cache, đọc file và giải nén.
  - `ple_rows`: số hàng trượt row cache. Hàng trượt vẫn có thể trúng page cache của hệ điều hành, nên đây không phải số lần đọc SSD.

GPT 6.3 astra review mã ở vòng 3 (`gpt/plan-16.md`). Các điểm đã sửa theo review:
- tạo luồng lỗi gây panic;
- reader phụ mở lại file theo đường dẫn tương đối;
- thứ tự chèn cache;
- tên trường profile;
- test so với cách băm cũ;
- câu chữ trong README.

## Ba điều đo được trên đường đi

**Tạo luồng mỗi lần không có lợi ở decode.** Bản đầu (`P1.exe`) tạo luồng bằng `thread::scope` ở mỗi lần gom. Prefill có lợi vì mỗi luồng đọc khoảng 2.500 hàng. Decode thì không: với token có trượt, 16 luồng mất 1,77 ms, đọc tuần tự mất 1,79 ms. Bài đo riêng ngoài llmk cho thấy tạo 14 luồng rỗng đã tốn 0,6 ms. Trong tiến trình đã nạp driver CUDA còn đắt hơn, có lẽ vì mọi DLL đều nhận thông báo khi có luồng mới (chưa đo riêng). Nhóm luồng bền (`P2.exe`) giải quyết chuyện này.

**Đọc không đệm song song không nhanh hơn một luồng.** Ở LRU 8 GiB, reader của phiên đọc không đệm (`FILE_FLAG_NO_BUFFERING`). Với P2 ở chế độ này, gom PLE khi prefill vẫn mất 4,4 s, dù cả 16 luồng chạy song song thật: mỗi luồng 2.458 hàng trong 4,54 s. Trong cùng tiến trình đã mở phiên:
- 16 handle không đệm thô (không qua mã llmk) mất 105–120 µs mỗi hàng;
- 16 handle có đệm mất khoảng 11 µs mỗi hàng.

Bài đo riêng ngoài llmk lúc thì nhanh (11–14 µs), lúc thì chậm (150–210 µs). Chưa rõ nguyên nhân. Đã loại trừ hai giả thuyết:
- Có handle có đệm đang mở: thay handle đó bằng handle mới (bản `P3.exe`) không giúp gì.
- Có tiến trình khác đang đọc đĩa: lúc đo, đĩa rỗi và không còn tiến trình llmk nào.

`P4.exe` cho luồng đọc hàng luôn dùng handle có đệm, kể cả ở chế độ LRU. Kết quả ở LRU: gom PLE khi prefill 4,40 → 0,47 s, khi decode 2,42 → 0,44 ms mỗi token. Đánh đổi là hàng PLE đi qua page cache, khoảng 4 KiB mỗi hàng, tức khoảng 160 MB cho 40.000 hàng. Hệ điều hành thu hồi được vùng này, và nó nhỏ so với expert. **Chưa kiểm** xem đọc expert không đệm ở chế độ LRU có bị chậm theo cùng cách hay không.

**Page cache làm lệch số đo decode.** Chạy nhiều lần cùng một prompt thì các hàng decode đã nằm trong page cache. Ví dụ cùng là đọc tuần tự, lần đo của P1 mất 1,79 ms mỗi token có trượt, lần đo của P2 sau đó chỉ còn 0,50 ms. Vì vậy chỉ kết luận từ A/B chạy xen kẽ, không từ các lượt đo đơn.

## Nghiệm thu

Gốc so sánh là `I4c.exe`. Log ở `$HOME/llmk-opt/v3_1213/acc-p1/`, `acc-p2/`, `acc-p4/`.

Logits trùng từng byte, cùng số ID sinh ra:

| Lượt | P1 | P2 | P4 | SHA256 (12 ký tự đầu) |
|---|---|---|---|---|
| CPU, `D2/short.txt`, 4 token | trùng | trùng | trùng | `07361dddc143` |
| Dense, `vi.txt`, 8 token | trùng | trùng | chưa chạy | `4442ec8a6973` |
| Sparse lặp, 8 token | trùng | trùng | trùng | `b358d116f121` |
| Văn bản thường, 8 token | trùng | trùng | trùng | `cc25de55e576` |
| Văn bản thường, LRU 8 GiB | trùng | trùng | trùng | `80d35a7179d2` |

Kiểm tra khác:
- KL prefill của cả ba bản: 0,0004121512 và 0,000456228, như bản gốc.
- Trên P2: `verify` chính sách cố định đạt 3/3 (682 s), `g4_verify` đạt.
- Trên P4: 201 test đạt, 14 bỏ qua; fmt và Clippy `-D warnings` sạch.
- Thử đột biến: đảo vùng ghi của luồng đọc, hoặc ghi sai vị trí trong nhóm luồng, thì test `session_gather_reads_many_rows_in_parallel` báo lỗi.

A/B ba cặp, thứ tự chạy đảo theo cặp, đơn vị tok/s, ghi trung vị (khoảng). Lệnh: `bench --gpu --ctx 4352`. Văn bản thường sinh 256 token, LRU sinh 64 token.

| Cấu hình | Bản | Prefill | Decode |
|---|---|---:|---:|
| Văn bản thường, RAM 24 GiB (`acc-p4`) | I4c | 208,92 (200,90–224,09) | 36,04 (34,25–36,70) |
| | P2 | 291,36 (273,83–292,50) | 37,64 (37,63–37,69) |
| | P4 | 291,98 (290,32–292,81) | 37,62 (37,58–37,66) |
| Văn bản thường, LRU 8 GiB (`acc-p4`) | I4c | 98,65 (92,62–99,43) | 9,30 (9,20–9,44) |
| | P2 | 94,99 (92,83–103,10) | 8,84 (3,82–8,88) |
| | P4 | 119,48 (118,04–119,91) | 9,25 (9,18–10,04) |
| Prompt lặp, RAM 24 GiB (`acc-p2`) | I4c | 313,30 | 43,48 |
| | P2 | 329,51 | 44,06 |

Ghi chú về các lượt đo:
- Ở `acc-p2` trên văn bản thường, cả ba bản cùng có mặt: I4c 223,27 / 35,82, P1 291,92 / 36,59, P2 293,56 / 37,84 (prefill / decode).
- Lượt `2-N2` ở LRU chỉ đạt decode 3,82 tok/s, bất thường, chưa rõ lý do.
- Trên văn bản thường, ID sinh ra giữa các lượt lệch nhau từ token 57–249. Hai lượt của chính bản gốc cũng lệch nhau từ token 57, nên đây không phải do thay đổi này.
- Máy lúc đo: RAM trống 23–24,6 GB, ứng dụng khác dùng 560–650 MiB VRAM, không có FFmpeg.

## Còn lại

- Ngoài phần gom, `ple_ms` của prefill còn khoảng 0,9 s. Phần này chủ yếu là ghi residual đầu của từng token lên card, nên đưa vào kế hoạch prefill.
- Đọc không đệm song song chậm (mục trên): cần kiểm ảnh hưởng tới đọc expert ở LRU và tìm nguyên nhân.
- Lượt dense chưa chạy lại trên P4. Thay đổi từ P2 sang P4 chỉ đổi chế độ đệm của luồng đọc hàng.

## Chạy lại

```powershell
cargo test --release -p llmk-core row_cache
cargo test --release -p llmk-core session_gather
cargo test --release -p llmk-decoder --lib batch_rows_match_per_token_hash
$env:LLMK_PROFILE = '1'
./target/release/llmk.exe bench --model "$HOME/models/Qwen4-35B-A3B-Q4_K_M.gguf" --ids-file "$HOME/llmk-opt/v3_1213/prompts/docs_4000.txt" --ram 24GiB --ctx 4352 --max-new 64 --gpu
Remove-Item Env:LLMK_PROFILE
```

Binary ở `$HOME/llmk-opt/v3_1213`: `P1.exe` (luồng tạo mỗi lần), `P2.exe` (nhóm luồng bền), `P3.exe` (thử thay handle có đệm, không giữ), `P4.exe` (bản giữ, SHA256 `63bbaff3…`). Script: `accept_p1.sh`, `accept_p2.sh`, `accept_p4.sh`. Log đo luồng: `p1-rowread/`, `p2-rowread/`, `p2-lru-rowread/`, `p3-lru/`, `p4-lru/`.
