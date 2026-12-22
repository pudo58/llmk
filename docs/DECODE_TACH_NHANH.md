# Decode tách nhánh không tất định

**Đã xác nhận nguyên nhân (22/12/2026).** Giả thuyết VRAM bên dưới đúng khi VRAM bị chiếm từ trước lúc mở model: chỉ 20 MiB là đủ đổi số ô expert và logits. Còn một nguồn thứ hai, thứ tự `HashMap` khi đóng dấu LRU trong prefill, đã sửa. `LLMK_DETERMINISTIC=1` chặn cả hai, xem [TAT_DINH.md](TAT_DINH.md). Phần dưới giữ nguyên như lúc điều tra.

Cùng binary, cùng prompt và cùng biến môi trường mà chuỗi ID sinh đôi khi khác nhau. Lần đầu thấy ở A/B REF34 (cặp 2, token sinh thứ 36). Sai khác số học xuất hiện sớm và nhỏ. Nó chỉ lộ ra ở các bước có top-2 sát nhau (khoảng cách logit 0,05–0,2 ở bước 2, 36, 46 của prompt docs_4000).

Tỷ lệ lệch đổi theo thời điểm chứ không theo build:

- trước 00:42: 7/42 lượt;
- sau 00:44: 1/135 lượt, gồm 0/20 lượt của chính REF34 chạy lại lúc 02:00.

Nguyên nhân đang nghi là VRAM: sau warm, card chỉ còn khoảng 66 MiB trống. Ứng dụng khác chiếm thêm VRAM thì cấp phát trong decode gặp OOM và đường `evict_vram` đẩy expert khỏi card. Tập expert trên card đổi, nên vài expert chuyển sang tính trên CPU. Giả thuyết này **chưa được xác nhận**; xem mục "Việc còn lại".

## Cách đo

- Prompt `prompts/docs_4000.txt`, `--max-new 64`, `LLMK_GPU_PIN_RAM=20`, xoá mọi `LLMK_*` khác.
- Mỗi cấu hình chạy tuần tự nhiều lượt qua `gpu.lock`. So chuỗi 48 ID sinh đầu của từng lượt với nhánh chính.
- Script: `v3_1213/refactor/nd/repro_ids.sh`, `cmp_ids.py`. Log ở `v3_1213/refactor/nd/<tên đợt>/`.

## Kết quả

| Giờ | Đợt | Binary, cờ | Lượt lệch |
|---|---|---|---|
| 23:48 | ids64 | REF34 | 2/6 |
| 23:52 | ins0 | REF34, `LLMK_GPU_INSERT=0` | 0/6 |
| 23:56 | g2off | REF34, `LLMK_GPU_G2=0` | 1/6 |
| 00:02 | route0 | REF34, `LLMK_GPU_ROUTE=0` | nhánh riêng, 6/6 trùng nhau |
| 00:14 | pin0 | REF34, `LLMK_GPU_PIN_RAM=0` | 0/6 |
| 00:17 | ins1 | REF34, `LLMK_GPU_INSERT=1` | 0/6 |
| 00:24 | dflt10 | REF34 | 1/10 |
| 00:30 | diag1 | ND35: đợi DMA xong sau mỗi lần chèn expert | 2/10 |
| 00:37 | diag2 | ND35: đợi card trước mỗi lần chèn expert | 1/10 |
| 00:44 | hash10, hash20 | ND36: in hash logits mỗi bước | 0/30 |
| 01:04 | hash30 | ND37: hash thưa trong bộ nhớ | 1/30 |
| 01:23 | trace40 | ND38: vết route/chèn từng lớp | 0/40 |
| 01:51 | mem15 | REF34, `LLMK_GPU_MEM=1` | 0/15 |
| 02:00 | late20 | REF34 | 0/20 |

ND35–ND38 là bản chẩn đoán dựng trong bản sao `llmk-opt/diag-nd`, không vào repo.

Từ bảng này rút ra:

1. **Không phải lỗi đồng bộ DMA chèn expert.** Ép đợi DMA xong sau mỗi lần chèn (diag1) vẫn lệch 2/10.
2. **Không phải do bản chẩn đoán dập lỗi.** REF34 nguyên bản chạy lại lúc 02:00 cũng 0/20, trong khi chính nó lúc 23:48–00:30 lệch 4/22. Các đợt 0/6 lúc đầu (ins0, pin0, ins1) chưa đủ lượt để kết luận cờ nào sửa được lỗi.
3. **Sai khác bắt đầu sớm và nhỏ.** Lượt lệch duy nhất của hash30 có hash logits trùng ở bước 1–3, lệch từ bước 4, nhưng ID chỉ lệch ở bước 46. Prefill và ba bước đầu trùng bit.
4. **Dung lượng cache expert giống nhau giữa các lượt** khi máy rảnh: mem15 đều 2443/2719 slot, 132 lần cấp. Nhưng VRAM trống sau warm chỉ 66 MiB, và có lượt đo được 0 MiB ở mốc warm hoặc decode_done.
5. Thread pool CPU (`llmk-cpu/pool.rs`) và các lệnh đọc về `rb_host` đã được rà, không thấy chỗ đua.

## Cơ chế nghi ngờ

- Cache expert trên card cấp thêm khối arena theo VRAM trống (`arena_slot` → `mem_free_near`).
- Mọi cấp phát gặp OOM (`grow_scratch`, readback, combine, MoE batch…) đều gọi `evict_vram` rồi thử lại. Ở `rt/cache.rs`, `rt/gemv.rs`, `rt/hc.rs`, `rt/mem.rs`, `rt/moe.rs`, `rt/moe_batch.rs`, `rt/state.rs`.
- Expert bị đẩy ra thì lượt sau tính trên CPU. CPU và GPU không trùng bit: `gpu_matches_cpu` lệch tối đa 0,00016 logit. Sai khác đó lan qua các lớp và token, đủ lật bước có top-2 sát nhau.
- VRAM trống phụ thuộc ứng dụng khác của người dùng, nên tỷ lệ lệch đổi theo giờ chứ không theo build.

## Việc còn lại

- **Xác nhận giả thuyết** bằng `refactor/nd/vram_test.sh`: một tiến trình riêng giữ 60–200 MiB VRAM từ lúc `prefill_done`. Nếu lượt có giữ VRAM lệch nhánh và `LLMK_GPU_MEM` báo `frees`/`slots` khác thì giả thuyết đúng.
- **Nếu đúng, hai hướng sửa** (cần chủ dự án duyệt, chưa làm):
  - để dành headroom cố định sau warm, để decode không phải đẩy expert khi VRAM dao động;
  - khi bench và kiểm chứng thì cố định dung lượng cache bằng `LLMK_GPU_VRAM_LIMIT` hoặc `LLMK_GPU_EXPERT_CAP`.
- **Cho A/B:** chỉ so tốc độ gen khi chuỗi ID trùng nhau; kết luận chính dựa vào prefill. Ghi VRAM trống ở mốc warm của từng lượt.
