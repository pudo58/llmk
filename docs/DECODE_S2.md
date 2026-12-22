# S2 và S3: lượt kiểm D5 không còn nạp lại, và giới hạn của lượt hai hàng

S2 đã merge: khi đoán sai, lượt kiểm D5 khôi phục trạng thái từ mốc lưu theo hàng thay vì nạp lại phần đã nhận. S3 thử hạ chi phí của lượt hai hàng nhưng không có lợi, nên không merge. Từ hai kết quả này, MTP d=1 trên RTX 4060 8 GB chưa nhanh hơn decode thường.

## S2 (commit 4ecd584)

Trong lượt kiểm, sau mỗi hàng trừ hàng cuối, trạng thái S và conv của mọi lớp DeltaNet được chép vào một vùng nhớ trên card. Vùng này được cấp phát một lần rồi dùng lại; Qwen4 cần 62,8 MiB cho mỗi hàng. Khi chỉ nhận `a` token đầu:

- trạng thái của hàng `a-1` được trả về bằng hai lệnh DtoD;
- KV, indexer, `tokens`, `ple_hist`, residual HC, cửa sổ G1 và ghost của admission được cắt hoặc trả về đúng độ dài sau `a` token.

Khi không lưu được mốc (hết VRAM, hoặc có lớp DeltaNet không chạy theo lô trên card), decoder dùng lại đường nạp lại cũ. Cờ `LLMK_VERIFY_REPLAY=1` ép đường này để so A/B đã bỏ ở Đợt dọn cờ 3 (`docs/DON_CO_LLMK.md`). Commit này cũng bỏ hai việc thừa: sync quanh DtoH beta của DeltaNet theo lô, và GEMV/DtoH indexer khi D5 đã chọn sparse.

**Tính đúng.** Test trên card so trạng thái sau khi khôi phục với một lượt chạy thẳng các hàng đã nhận: S, conv, KV và trạng thái host trùng bit. Khi tắt verify, logits trùng byte trên Qwen3.6 (cap 1500) và Qwen4 (cap 2048).

**Đo ngày 21/12/2026.** Qwen4 Q4_K_M, RTX 4060, `docs_4000`, cap 2048, draft lấy từ oracle. Draft sai gần như mọi lượt (55/59), nên phép đo này đo chi phí khôi phục. Ba vòng xen kẽ, lấy trung vị.

| | Trước S2 | Sau S2 |
|---|---:|---:|
| `LLMK_VERIFY=1` | 16,8 tok/s | 23,6 tok/s |
| `LLMK_VERIFY=2` | 14,1 tok/s | 18,6 tok/s |
| Khôi phục mỗi lượt | 21 ms | 0,07 ms |
| Lượt 2 hàng (lô + LM head) | 41,4 ms | 44–45 ms |
| Decode thường, ép 64 ID | 41,38 tok/s | 41,30 tok/s |

## S3 (không merge)

S3 có ba patch, astra viết, Claude đo. Diff nằm ở `v3_1213/gpt/s3a.diff`, `s3b.diff` và `s3c.diff`.

| Patch | Nội dung | Logits |
|---|---|---|
| S3a | Kernel DeltaNet ghi mốc trực tiếp, bớt các lần chép riêng. | Trùng byte với S2 khi tắt verify, khi verify đúng và khi verify sai. |
| S3b | Thử nâng tỉ lệ trúng card trong lượt kiểm: dự đoán theo hợp các hàng, chèn sớm, sửa LRU. Các biến thể đổi nơi tính đều qua cổng KL nhưng không bớt được expert trượt (179–184 so với 184 mỗi lượt), nên đều bỏ. Bản build còn lại chỉ dời DMA sớm hơn. | Trùng byte. |
| S3c | CPU tính expert trượt của hàng 0 trong lúc card còn làm MoE. | Trùng byte. |

Cùng cách đo như S2, ba vòng, lấy trung vị:

| | S2 | S3A | S3B | S3C |
|---|---:|---:|---:|---:|
| `LLMK_VERIFY=1`, tok/s | 23,67 | 23,88 | 23,24 | 24,21 |
| `LLMK_VERIFY=2`, tok/s | 18,42 | 18,54 | 18,84 | 18,59 |
| Lượt 2 hàng, ms | 44,2 | 45,0 | 47,5 | 43,3 |
| Decode thường, tok/s | 41,75 | | | 41,36 |

Mọi chênh lệch đều nằm trong vùng nhiễu. Vòng 3 có lượt rơi xuống 9,8 và 15,8 tok/s vì máy đang tải.

## Vì sao lượt hai hàng không xuống dưới 40 ms

Card đã đầy 2.048 ô expert, nên chèn thêm expert chỉ đẩy expert khác ra. Vết route của 64 bước cho thấy:

- hai bước liền nhau chung khoảng 38% expert;
- mỗi bước có khoảng 93 expert trượt;
- chỉ khoảng 4 expert trượt ở hàng 0 được hàng 1 dùng lại.

Vì vậy mỗi hàng thêm vào lượt kiểm mang theo khoảng 90 expert phải tính trên CPU (khoảng 8 ms), cộng phần card và LM head. Một lượt hai hàng tốn khoảng 44 ms, trong khi một bước decode thường tốn 24 ms.

Probe CPU cho MTP d=1 đoán đúng 81,7%, tức trung bình 1,82 token mỗi lượt. Từ đó 1,82 / 44 ms ≈ 41 tok/s, ngang decode thường, chưa tính chi phí chạy chính MTP. Như vậy chưa đạt điều kiện làm MTP d=1 trên card 8 GB (lượt hai hàng dưới khoảng 30 ms). Speculation chỉ có lợi khi một lượt nhận được nhiều token, ví dụ văn bản lặp với draft n-gram, hoặc trên card đủ lớn để giữ mọi expert.

## Draft n-gram trên văn bản lặp

Draft n-gram lấy từ prompt có sẵn trong `LLMK_VERIFY` có lợi rõ khi văn bản lặp. Đo trên prompt `rep400x10` (3.999 ID), sinh tự do 128 token, Qwen4, RTX 4060, 2 vòng:

| `LLMK_VERIFY` | Số lượt | Draft được nhận | Trước S2, tok/s | Sau S2, tok/s |
|---|---:|---:|---|---|
| 0 | | | 40,0 / 40,7 | 44,6 / 41,3 |
| 1 | 63 | 63/63 | 51,7 / 50,5 | 50,8 / 51,2 |
| 2 | 42 | 84/84 | 59,2 / 56,2 | 58,6 / 56,9 |
| 4 | 25 | 100/100 | 68,8 / 67,0 | 68,4 / 61,9 |

Ở prompt này mọi draft đều đúng, nên S2 không đổi gì; S2 chỉ có lợi khi có lượt đoán sai. Với `LLMK_VERIFY=4`, decode nhanh hơn khoảng 55–65% so với khi tắt.
