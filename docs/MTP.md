# MTP: lớp đoán token có sẵn của Qwen4

**21/12/2026.** Lớp MTP `blk.40` của Qwen4 đoán đúng greedy của model chính **81,7%** số bước khi model tự sinh (300 bước sau prompt 400 ID). Đó là mức đủ để thử dùng nó làm nguồn token đoán cho [D5](D5.md) trên văn bản thường, chỗ đoán n-gram không giúp được. Đường chạy thật trên card đã thử ngày 23/12/2026 và không nhanh hơn trên RTX 4060, nên không merge ([kết quả](#thử-trên-card-23122026-không-merge)). Bản đo trên CPU (`LLMK_MTP_PROBE=1`) đã bỏ khỏi repo ngày 24/12/2026; code nằm ở commit `ccc989a`, file `exp/mtp_probe.rs` và `ref/mtp_chain.py`.

## Lớp 40 gồm gì

GGUF `qwen4exp` ghi `nextn_predict_layers = 1`. Lớp 40 có đủ tensor của một lớp attention đầy đủ (Q/K/V/out, indexer, HC attention và FFN, router, 256 expert, shared expert) cộng năm tensor riêng:

| Tensor | Shape | Vai trò |
|---|---|---|
| `nextn.enorm` | 2.048 | RMSNorm cho embedding token |
| `nextn.hnorm` | 8.192 | RMSNorm cho trạng thái HC (4 luồng × 2.048) |
| `nextn.eh_proj` | 4.096 → 2.048, Q4_K | chiếu [E; N] về hidden |
| `nextn.hc_head_{norm,down,up}` | như `output_hc_*` | gộp 4 luồng thành 2.048 trước LM head |

LM head `output.weight` dùng chung với model chính. Không có tài liệu chính thức cho `qwen4exp`, nên cách nối được chọn bằng thực nghiệm.

## Cách nối đã chọn

Ở bước t, gọi H là trạng thái HC cuối lớp 39 của bước t − 1 (trước `output_hc`), e là embedding của token t. Với từng luồng s:

```
E    = RMSNorm(e, enorm)
N_s  = RMSNorm(H_s, hnorm[s·2048 .. (s+1)·2048])
R_s  = eh_proj([E; N_s])
```

R là residual HC đầu vào lớp 40. Lớp 40 chạy như mọi lớp attention (HC → attention với KV riêng → combine → HC → MoE → combine), rồi `nextn.hc_head` gộp 4 luồng, LM head cho logits của token t + 1. Lớp 40 có `compress = 4`, không phải DeltaNet.

## Đo

`LLMK_MTP_PROBE=1`, đường CPU, Qwen4 Q4_K_M, `docs_4000`. Probe tính greedy của model chính bằng cùng LM head; khi tự sinh, nó trùng token thật 300/300.

| Phương án | Ép 400 token (16 ID prompt) | Ép, từ vị trí 200 | Tự sinh 300 token sau 400 ID |
|---|---:|---:|---:|
| A: RMS từng luồng, [E; N_s] | **72,3%** | **84,3%** | **81,7%** |
| C: một RMS trên cả 8.192, [E; N_s] | 69,5% | 80,1% | 81,0% |
| A hoặc C, cộng thêm H vào R | 5,0% | 3,7% | 3,0% |
| [N_s; E] (cả hai kiểu RMS) | 0% | — | — |
| Qua `output_hc` trước rồi mới hnorm | 7–10% | — | — |

Tỉ lệ tăng theo độ dài lịch sử vì KV của lớp 40 dựng dần từ lúc bắt đầu probe; đường thật sẽ dựng KV này ngay trong prefill. Probe bắt đầu KV ở vị trí 1 thay vì 0; với RoPE chỉ khoảng cách tương đối có ý nghĩa, nhưng ranh giới khối `compress = 4` lệch một vị trí.

## Ý nghĩa cho tốc độ

Theo bảng hoà vốn trong thiết kế (`v3_1213/gpt/mtp.out.md`), một token đoán (d = 1) với p ≈ 0,8 cho tối đa khoảng 55–58 tok/s nếu lượt kiểm hai token tốn khoảng 30 ms và không phải nạp lại khi sai, hoặc khoảng 48 tok/s nếu phải nạp lại. Decode thường hiện là 40–41 tok/s. Chưa đo p của chuỗi đoán nhiều bước (đưa token MTP vừa đoán vào lại lớp 40).

## Thử trên card (23/12/2026, không merge)

Bản thử chạy trọn vẹn trên card: lớp 40 nạp cùng model (thêm 0,5 GB RAM), K/V dựng từ 512 token cuối của prompt, expert do CPU tính qua hộp thư tiếp sức. Lượt kiểm hai token cho hai hàng đi xen kẽ theo lớp: card chạy hàng này trong lúc CPU tính expert trượt của hàng kia. Mỗi hàng dùng đúng kernel của bước một token, nên với cache card cố định, 96/96 token trùng đường thường cả khi đoán đúng lẫn khi đoán sai.

**Tỉ lệ đoán đúng** (chat, 160 token), khớp với bản đo trên CPU:

| Prompt | CPU | Card |
|---|---:|---:|
| Hỏi đáp | 82% | 84% |
| Code | 84% | 78% |
| Kể chuyện | 49% | 45% |

**Tốc độ** (tok/s, một lượt mỗi ô, cả hai bên đều có tiếp sức và băng ghi):

| Prompt | Tắt MTP | Bật MTP |
|---|---:|---:|
| Hỏi đáp | 58,7 | 55,7 |
| Code | 52,9 | 53,4 |
| Kể chuyện | 58,6 | 46,2 |

**Vì sao không có lợi.** Lượt hai token (26–28 ms), LM head cho hai hàng (2,4 ms) và bước đoán (khoảng 3,5 ms, suy ra từ tổng) cộng lại khoảng 33 ms, bằng 1,9 lần một bước thường (17 ms). Một lượt trung bình chỉ cho 1,8 token. Hai token liền nhau dùng chung ít expert nên phần CPU gần như gấp đôi, và CPU đã chạm băng thông RAM.

| Lượt hai token | ms |
|---|---:|
| Đường theo lô cũ | 46 |
| Xen kẽ, tiếp sức | 30,5 |
| Thêm băng ghi | 26,4 |

Với văn bản lặp (lượt 5 token đoán từ n-gram), đi xen kẽ chậm hơn đường theo lô: 76 so với 96 tok/s.

Muốn MTP có lợi, lượt hai token kể cả bước đoán phải dưới khoảng 1,6 lần một bước thường. Đường theo lô có tiếp sức ([D5](D5.md#lô-tiếp-sức-23122026)) đã làm sau đó cũng không đủ: lượt hai token tốn 29,5 ms trong khi một bước thường khoảng 17 ms, chưa tính bước đoán.

## Việc tiếp theo (viết trước khi thử)

1. Dựng KV lớp 40 trong prefill, chạy lớp 40 trên card sau mỗi bước decode.
2. Ghép với `generate_verified`: đoán 1 token, kiểm hai token một lượt, rewind cả KV lớp 40.
3. Đo p khi chuỗi đoán dài 2–3 bước, rồi chọn d.
