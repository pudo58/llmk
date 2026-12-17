# Prefill theo lô trên card cho Qwen3.5/3.6 MoE (`qwen35moe`)

Mục tiêu: prompt dài của Qwen3.6-35B-A3B (`qwen35moe`) đi đường lô của `qwen4exp` (`chunk_*`) thay vì
từng token trên CPU. Trước thay đổi, `docs_4000` prefill 14,4 tok/s (`v3_1213/q35bench/KET_QUA.md`).

## Khác biệt giữa hai model

`qwen35moe` cùng hình dạng với `qwen4exp` (hidden 2048, 40 lớp, 3 DeltaNet + 1 attention, 256 expert
top-8, shared 512), nhưng:

- một luồng residual, không HC, không PLE, không indexer;
- cổng gated RMSNorm của DeltaNet là `silu(z)` thay vì `sigmoid(z)`;
- `attn_qkv` + `attn_gate` và `ssm_beta` + `ssm_alpha` là tensor rời;
- trọng số dense là Q8_0 (expert vẫn Q4_K).

## Cách làm

1. **Một luồng residual là HC với `hc = 1`, không trộn** (patch 1). `HcWeights::mix` là `None`:
   `HC_MIX` chỉ còn RMSNorm với norm của lớp, inject bằng 0, nên gain của combine là
   `2·sigmoid(0) = 1` đúng từng bit và combine là cộng residual. Mọi đường dùng HC (`chunk_*`,
   `step_dev`, CPU) chạy được model này mà không cần nhánh riêng. Dump logits CPU của Qwen3.6
   (3 prompt) và Qwen4 trùng byte với bản trước.
2. **Cổng silu trên card.** `plain.ptx` (sinh bởi `gen_plain.py`) có `rms_gate_silu` (prefill theo
   lô) và `gdn2_silu` (decode). Hai kernel trùng từng lệnh với bản sigmoid, chỉ thêm một phép nhân
   với `z`. `delta.ptx` và `gemv.ptx` không đổi byte. `Device::silu_gate` chọn kernel, runtime đặt
   theo `DeltaJob::silu` trước mỗi lần xếp DeltaNet.
3. **Q8_0 trên card dạng FP16.** Runtime đã ghim tensor Q8_0 dạng F16 (`pack_f16`). Đường lô
   (`expand_dense`) chỉ chép F16 sang workspace thay vì giải lượng tử; GEMV nhiều hàng FP16
   (`launch_rows`) cho beta/alpha và shared expert khi lô nhỏ.
4. **Gộp tensor khi ghim.** `JOIN_SUFFIXES` (`llmk-consts`): `resident_mats` nối hàng của
   `attn_gate` sau `attn_qkv` và `ssm_alpha` sau `ssm_beta` thành một ma trận trên card, khoá bằng
   tensor đầu. Đường card đọc như tensor gộp của `qwen4exp`; CPU vẫn đọc hai tensor rời.
5. **HC một luồng trên card** (`drv/plain.rs`, `PlainOps`): `plain_res` (decode) và `plain_batch`
   (lô) chỉ chạy RMSNorm (`rms`, `hcb_rms`) và xoá inject.
6. **Attention không indexer.** `AttentionPlan::full`: mọi hàng nhìn cả prefix, lô cho phép tới
   giới hạn split-K của `attention_dense` (8 × 2048 vị trí). `dense_batch` bỏ khoá indexer;
   decode bỏ GEMV khoá indexer khi không có.
7. **Slot expert.** `expert_slot` đọc thêm khoá `qwen35moe.*`.

## Đã thử hoặc cân nhắc rồi bỏ

- **Forward riêng cho model một luồng** (`exp/plain.rs`, commit `918b09a`): đúng trên CPU nhưng
  không dùng được đường card nào. Thay bằng HC `hc = 1` không trộn (mục 1), xoá file.
- **Kernel GEMV/GEMM Q8_0 mới.** Chưa làm: tensor Q8_0 đã nằm trên card dạng F16 nên GEMM FP16 MMA
  sẵn có đọc thẳng. Cái giá là VRAM: F16 tốn 2 byte mỗi trọng số so với 1,0625 byte của Q8_0
  (dense ghim 3,65 GiB), nên card còn ít slot expert hơn. Kernel Q8_0 chỉ đáng làm nếu số slot
  expert là nút thắt.
- **Lượng tử lại dense Q8_0 về Q4_K/Q6_K.** Bỏ: đổi số so với llama.cpp và kém chính xác hơn F16.
- **Gộp tensor trong tệp GGUF.** Bỏ: cần tệp model mới; gộp lúc ghim không tốn gì thêm.
- **Tham số silu trong kernel cũ.** Bỏ: đổi PTX của `qwen4exp`. Kernel riêng giữ Qwen4 trùng bit.
- **HC từng token khi `[inject | x]` xen kẽ.** Với `hc = 1`, `x` lệch 16 byte so với đầu dòng nên
  GEMV v2 không đọc được; `hc_batch` trả `false` cho bố cục này và lớp đi `hc_dev` từng token.

## Kết quả

Đo trên RTX 4060, 3 vòng xen kẽ với Qwen4 (`v3_1213/q35pf/KET_QUA.md`), `docs_4000`, trung vị:

| | Prefill (tok/s) | Gen (tok/s) |
|---|---:|---:|
| Qwen3.6, CPU từng token (trước) | 14,4 | 11,6 |
| Qwen3.6, card theo lô | 1277,8 | 20,8 |
| Qwen4 cùng phiên | 1049,0 | 42,1 |

Qwen4 trùng bit: `lệch=0/14`, `m5 trùng 12/12`.

Mức khớp với llama.cpp b13171 (CPU, KV f32; top-1 cưỡng bức và trung bình |Δlogprob| top-20, 32 bước
mỗi prompt). Ngưỡng đặt trước: mỗi bộ prompt, top-1 của card ≥ của CPU và |Δlogprob| không lớn hơn.

| Bộ prompt | CPU | Card |
|---|---|---|
| 3 prompt ngắn | 96/96, 0,118 | 95/96, 0,105 |
| docs_400/2000/4000 | 92/96, 0,197 | 93/96, 0,193 |

Bộ ngắn thiếu một top-1: bước gần hoà, llama.cpp cách biệt 0,156 nat, card lệch 0,132.

Gen còn thấp hơn Qwen4 (20,8 so với 42,1 tok/s): dense F16 chiếm 3,65 GiB VRAM nên còn 1916 slot
expert, và GEMV decode đọc F16 (2 byte mỗi trọng số). Hướng tiếp: GEMV Q8_0 trên card để giữ byte
lượng tử, giảm VRAM dense và tăng băng thông hiệu dụng.

## Decode sau prompt dài: attention trên card quá 2.048 vị trí

Trước đây decode của Qwen3.6 tụt từ 27,5 tok/s (prompt 2.000 token) xuống 19,6 tok/s (4.000 token). Profile cho thấy lõi attention mất 14,5 ms mỗi token khi vượt 2.048 vị trí, so với 0,03 ms dưới ngưỡng: `AttentionPlan::select` chỉ chọn `Dense` tới `ATTN_MAX_POS`, quá đó về `HostDense` (softmax trên CPU). Driver decode vốn đã chia split-K tới `ATTN_SPLIT_MAX` = 8 phần, mỗi phần tối đa 2.048 vị trí, như prefill.

Sửa: attention đầy đủ (không indexer, `full`) chọn `Dense` tới 8 × 2.048 = 16.384 vị trí, driver bỏ chặn tương ứng. Attention có indexer (Qwen4) giữ ngưỡng cũ vì quá `topk` đã đi đường sparse. KV host vẫn được ghi mỗi bước, nên quá 16.384 quay về CPU như trước.

Kiểm (`v3_1213/kl36`): mốc là CPU f32, 5 prompt 2.873–4.113 token, 32 bước với ID ép sẵn. KL trung vị so với mốc 1,47e-4 (cũ) và 1,53e-4 (mới), lỗi top-1 6 và 6. Dump Qwen3.6 dưới 2.048 vị trí, dump CPU và mọi dump Qwen4 trùng byte; nghiệm thu Qwen4 0/14, m5 12/12. A/B 5 cặp, `docs_4000`, 64 token: decode Qwen3.6 20,4 → 27,8 tok/s (trung vị ×1,358, dải 1,354–1,368), prefill ×0,992; Qwen4 không đổi (×0,989 decode, ×0,996 prefill).
