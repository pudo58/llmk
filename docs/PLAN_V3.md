# Kế hoạch review và cải tiến sau D7

**14/12/2026.** Kế hoạch này lập cùng GPT 6.3 astra (mức suy luận high, chạy qua `codex exec` với sandbox chỉ đọc, hai vòng) và được Claude đối chiếu lại với mã. Mục 1–4 đã xong, các mục còn lại chưa triển khai. Ngày 14/12 chủ dự án chọn củng cố nền tảng (tính đúng, tính tất định, test) trước tốc độ, nên làm hết mục 1–8 rồi mới sang 9–12. Thứ tự bám [ROADMAP_V2](ROADMAP_V2.md): tính đúng trước, tốc độ sau, giữ đường cũ khi chưa thắng ổn định.

Mục tiêu chính vẫn là 60 output tok/s một chuỗi greedy trên văn bản thường, giữ nguyên chất lượng đầu ra. Hiện văn bản thường ở 35–40 tok/s, tức còn thiếu 8,3–11,9 ms mỗi token. Kế hoạch này không cam kết đạt mốc đó: bỏ hết 6,17 ms tính expert trên CPU vẫn chưa đủ.

## Đã đối chiếu với mã

| Phát hiện | Kết quả đối chiếu | Mức |
|---|---|---|
| `LLMK_GPU_G4=2` cùng `LLMK_VERIFY`: nhánh kiểm ở `decode.rs` tiến nhiều token mà không xoá `prepared`; `generate_g4` dùng `prepared.take()` không kiểm token | Đúng. Bước G4 kế tiếp có thể nạp embedding và PLE của token cũ. Chỉ xảy ra khi bật cả hai cờ, cả hai đều mặc định tắt | P0, đã sửa |
| `htod_bytes` yêu cầu giữ nguồn tới lần đồng bộ kế; `moe_gpu`, `moe_gpu_many` và `batch_tables` thả `Vec<u8>` ngay | Đúng về hợp đồng. Nguồn là bộ nhớ thường, chưa thấy nguồn ghim nào bị dùng lại sớm, chưa có bằng chứng lỗi thật | P1 |
| Điểm phục hồi `SeqMark` không lưu `Admission` và `DecodeCache` | Đúng. Không làm nhận sai token trong lượt kiểm, nhưng sau một lượt sai, lịch chép expert khác với lúc không bật | P1 |
| `tests/verify.rs` coi là chính sách cố định chỉ khi `LLMK_GPU_INSERT=0` | Đúng. Tài liệu yêu cầu thêm `LLMK_PREFILL_GPU=0` và `LLMK_PREFILL_WARM=0` | P1 |
| Ở 32k, ba lượt `LLMK_VERIFY=14` lệch ID thứ 40 dù `passes=0` | Không do lượt kiểm: với trần cố định, tắt và bật trùng logits từng byte. Bước 40 có ba token cách nhau dưới 0,15 logit; tập expert thường trú phụ thuộc VRAM trống qua `make_room` | đã phân xử |

Các phát hiện khác trong bản của GPT (PLE chạy trước khi HC lớp 0 từ chối, `k_lanes` khoảng 640 MiB ở 32k, `pcie_upload_ms` gồm cả thời gian chờ, khoá của `tune` không phân biệt context) chưa được đối chiếu.

## Thứ tự thực thi

### Tính đúng và tính tất định

| # | Giai đoạn | Việc | Điều kiện dừng |
|---:|---|---|---|
| 1 | D5 | **Xong, `D5m.exe`.** Xoá `prepared` khi nhánh kiểm tiếp quản, kể cả khi lượt kiểm rơi về đường từng token. Test `g4_verify` chuyển G4 → kiểm → G4, có cả lượt nhận hết và nhận một phần; số liệu ở [D5](D5.md) mục Giới hạn | Chuỗi ID trùng đường từng token ở chính sách cố định |
| 2 | D0 | **Xong.** Chính sách cố định và trần 1.536 đều cho tắt/bật lượt kiểm trùng logits từng byte; chi tiết ở [D5](D5.md) mục Context 32k. Việc để ngỏ: chốt sức chứa expert một lần theo ngân sách context (KV, đỉnh cấp lại KV, scratch, checkpoint) thay vì hỏi VRAM trống mỗi lần chèn. Chưa làm vì mặc định hiện tại nhanh hơn; khi nghiệm thu thì dùng trần cố định | Hai lượt đầu trùng từng byte logits thì xếp vào hiện tượng đặt expert; nếu không thì điều tra bộ dự đoán |
| 3 | D5 | **Xong.** Đủ ba điều kiện cố định; hai test chuỗi qua mốc 4.096 và 32.768, mọi độ dài đoán 1–14 có lượt khớp hết và lượt sai, 64 bước sau lượt cuối; unit test cuộn trạng thái host. 4.096 và 32k đều 79/79 bước trùng logits từng bit; số liệu ở [D5](D5.md) mục Tính đúng | Mọi ca trùng ID và logits từng bit |
| 4 | D3 | **Xong, `I4c.exe`.** Mọi lệnh chép nhỏ đi qua vùng đệm host do `Device` giữ tới lần đồng bộ kế; vùng ghim làm decode chậm 13–18% nên dùng bộ nhớ thường. Bảng expert trên card khớp bảng host sau từng bước ở năm cấu hình, gồm thiếu VRAM, `reset` và G1 mức 2; số liệu ở [D3](D3.md) mục 4 PLAN_V3 | Không sai khác qua thiếu VRAM, reset và G1 mức 2 |
| 5 | D5 | Chọn một trong hai: phục hồi `Admission`/`DecodeCache` khi lượt kiểm sai, hoặc ghi rõ tiêu chí nghiệm thu là "token là argmax trong chính lượt chạy" chứ không phải "trùng greedy từng bước" ở chính sách tự động | Tài liệu và test nói cùng một tiêu chí |
| 6 | D0 | Tách KL prefill khỏi việc đặt expert: cùng tiền tố, cùng nơi tính expert, quét từng stage | KL ≤ 0,0005 ở cả hai đối chứng, hoặc chỉ ra lớp lệch đầu tiên |
| 7 | D1–D2 | Kiểm reset sau lỗi GPU giữa forward và các đường dự phòng trả về sau khi đã ghi state | 100 vòng A → B → A có xen huỷ và lỗi giả lập không nhiễm trạng thái |
| 8 | D3 | Ngân sách bộ nhớ 32k và nguyên nhân prefill dao động 200–300 tok/s: log từng lô, RAM trống, số slot thực. Đã tìm ra phần phụ thuộc prompt: PLE đọc bảng 14 GB từng hàng, khoảng 100 µs mỗi hàng mới ([MO_HINH_HIEU_NANG](MO_HINH_HIEU_NANG.md) mục 1.3). Đã sửa ngày 14/12: gom PLE cả lô, đọc song song, prefill văn bản thường lên 292 tok/s ([PLE_GOM](PLE_GOM.md)); còn dao động trên cùng prompt | Giải thích được hai mức tốc độ hoặc lưu đủ trường hợp tái hiện |

### Tốc độ trên văn bản thường

| # | Giai đoạn | Việc | Điều kiện dừng |
|---:|---|---|---|
| 9 | D4 | Đo cái gì thật sự chặn bước combine của mỗi lớp, theo event từng lớp | Giải thích được ít nhất 95% thời gian một token |
| 10 | D4 | Thử lần lượt ba giả thuyết bên dưới, mỗi thay đổi một A/B riêng | Giữ thay đổi thắng ổn định, bỏ phần còn lại |
| 11 | D6 | `tune` phân biệt context và loại prompt, kiểm ID trên prompt thật | Ba lần tune cùng điều kiện cho cùng lựa chọn |
| 12 | D7 | Để riêng: hàng đợi và huỷ của `serve`, hai chuỗi xen kẽ, CUDA Linux | Theo tiêu chí của [D7](D7.md) |

Ba giả thuyết cho mục 10, đều suy từ số đo của llmk và chưa kiểm:

| Giả thuyết | Phép đo rẻ nhất để bác bỏ |
|---|---|
| H1. Khoảng 66 expert mỗi token tính trên CPU là 119 MB trọng số trong 6,17 ms, tức 19,3 GB/s. Thời gian có thể nằm ở chia việc chứ không ở băng thông RAM | Đo thời gian theo số expert trượt mỗi lớp. Bác bỏ nếu gần tuyến tính theo byte và sát băng thông RAM đo được |
| H2. Việc chép expert lên card xếp trước việc tính trên CPU và dùng chung pool luồng, nên nhánh CPU xong muộn | Đảo thứ tự trên cùng lựa chọn expert, đo thời điểm combine |
| H3. 40 lần chờ router mỗi token tạo khoảng card rỗi giữa các lớp | Đo khoảng rỗi theo lớp. Bác bỏ nếu tổng dưới 1 ms mỗi token |

## Rà thiết kế ngày 14/12

Claude và GPT 6.3 astra (high, chỉ đọc mã) mỗi bên phân tích độc lập rồi phản biện chéo một vòng. Log: `$HOME/llmk-opt/v3_1213/gpt/plan-12.md`, `plan-13.md`.

**Phát hiện nền tảng mới**, gộp vào mục sẵn có, không thêm mục:

| Phát hiện (đã đối chiếu mã) | Gộp vào |
|---|---|
| `gpu/rt.rs::hold_expert` tăng `MISSES` trước `insert_expert`, mà hàm sau có thể trả `None`: `gpu_miss` chưa bằng số lần chép thành công | 4: đếm riêng yêu cầu, chép thành công, byte thật, đường dự phòng |
| `gpu/rt.rs::reserve_dense` thiếu VRAM thì thu cửa sổ rồi hạ stage về 0: hai lượt cùng cấu hình có thể tính theo đường khác nhau | 6: ghi stage thực tế từng lớp, kiểm KL khi rơi về đường cũ |
| `exp/forward.rs::chunk_run` trả vùng residual mượn bằng `res_swap` rồi giải phóng vùng đó; nếu lần trả lỗi, card có thể còn giữ con trỏ cũ (suy từ mã, chưa tái hiện) | 7 |
| `exp/config.rs::state_bytes` chưa tính `k_lanes`, `idx_blk`, `idx_lanes` (`k_lanes` khoảng 640 MiB ở 32k) | 8 |

**Prefill 4K (12,67 s), phân rã một profile:** PLE 1,1 s (chỉ một lớp PLE, khoảng 4.000 lần đọc đồng bộ; chưa tách gather, GEMM và phần CPU), HC 2,0 s (`hc_batch_in` dùng `q4gemm8`/`q6gemm8`, chưa MMA, khoảng 1,3 TFLOP/s hiệu dụng), DeltaNet 1,4 s, attention 2,5 s (chọn block trên CPU 0,3 s), MoE 4,3 s (gồm thời gian chép expert). Mục tiêu trung hạn 400–500 tok/s. 1.000 tok/s trở lên chưa bị loại về vật lý (một runtime khác đạt khoảng 1.600 tok/s trên đường PCIe cỡ tương đương), nhưng bỏ hết MoE và HC vẫn còn khoảng 5 s, nên cần thiết kế lại cả attention và DeltaNet. KL prefill hiện 0,000456, sát ngưỡng 0,0005: mọi đường FP16/MMA mới phải chờ mục 6.

**Decode văn bản thường (24,28 ms/token):** mục tiêu trước mắt 45–50 tok/s; 60 tok/s chưa có lộ trình chắc. File GGUF có khối MTP (`blk.40`, `nextn_predict_layers`), loader đánh dấu nhưng forward bỏ qua. Với chi phí lượt kiểm hiện tại (ba token khoảng 44,5 ms trên prompt lặp, thêm khoảng 51 expert CPU mỗi token trên văn bản thường), MTP một token nháp chỉ có lời khi tỉ lệ nhận trên khoảng 88% (ước thô). Muốn MTP có ích, trước hết lượt kiểm k token phải rẻ hơn hẳn k bước thường. Không bắt cả token vào CUDA Graph: giữa các lớp còn router, CPU tính expert trượt và cập nhật bảng expert.

**Bổ sung cho mục 9–10, làm sau mục 8.** A mở rộng mục 9 sang prefill; B là cách thử H1–H2. Mọi ước lượng chưa đo:

| # | Việc | Ước lợi ích | Đo trước |
|---:|---|---|---|
| A | Đo đường găng decode từng lớp; tách profile prefill PLE/HC/MoE, timeline DMA bằng event | — | — |
| B | Chuẩn bị activation Q8_K một lần cho các GEMV CPU dùng chung đầu vào; lịch pool khi tính expert trượt | 0,5–2 ms/token | tranh chấp pool, thời gian lượng tử lại |
| C | HC theo lô qua MMA | 0,6–1,4 s/4K | kernel, KL |
| D | Chồng chép expert với GEMM MMA khi prefill, giữ thứ tự cộng | 0,5–1,3 s/4K | byte DMA thật, khoảng rỗi |
| E | PLE đọc/ghi cả lô qua arena, giữ phép tính CPU | 50–300 ms/4K | số lần đồng bộ |
| F | CUDA Graph cho từng đoạn chỉ chạy GPU | 0,5–2 ms/token | khoảng rỗi của card |
| G | Nghiên cứu riêng: MTP, attention theo khối, DeltaNet dạng chunkwise | chưa ước | lượt kiểm rẻ hơn (MTP), KL |

Attention theo khối (kiểu FlashAttention), dạng chunkwise của gated delta rule, MTP, chồng DMA với tính toán đều là kỹ thuật đã công bố: khi làm phải ghi nguồn và tự thiết kế theo cấu trúc của llmk.

## Mô hình hiệu năng ngày 14/12

Chủ dự án yêu cầu viết ra công thức hiện tại, tối ưu từ công thức, và cho llmk chạy được trên hầu hết card. Kết quả ở [MO_HINH_HIEU_NANG](MO_HINH_HIEU_NANG.md), lập cùng GPT 6.3 astra qua hai vòng. Ba điểm đổi thứ tự của kế hoạch này:

- PLE là hạng tử bị bỏ sót: gom hàng từ ổ đĩa tốn 3,8 s mỗi 4K văn bản thường và khoảng 1 ms mỗi token decode, phần lớp 1 thêm 2,9 ms mỗi token. Gom hàng song song không đổi số học, nên làm trước các mục 9–12.
- Đo h(C) bằng quét trần expert: mỗi expert trượt tốn khoảng 108 µs. Ngay cả khi M = 0 vẫn chỉ 44–47 tok/s, nên 60 tok/s cần đoán nhiều token.
- Thêm nhánh đa card P0–P5: đọc thuộc tính card, PTX cơ sở `sm_75` để RTX 20xx chạy được, Linux qua `libcuda.so.1`, ngân sách VRAM theo context, tự chỉnh tham số.

## Tính nguyên bản

Ràng buộc của chủ dự án: không sao chép hay phỏng theo thiết kế, tên cờ, cấu trúc mã của engine khác. GPT gắn nhãn cho 15 hạng mục cải tiến trong bản của nó; nhãn dựa trên hiểu biết chung, không tra nguồn.

| Nhãn | Hạng mục |
|---|---|
| Suy từ số đo hoặc mã của llmk | đối chứng 32k, chuẩn số học prefill, kế hoạch thực thi cho lượt kiểm, bảng expert, bộ nhớ 32k, vùng tạm lượt kiểm, expert trên CPU, MoE của prefill, attention dài, phục hồi đầy đủ, giảm launch |
| Kỹ thuật phổ biến của ngành | xử lý trạng thái sau lỗi, tune theo phạm vi, nhiều yêu cầu và API, CUDA Linux |
| Đã có trong tài liệu công khai | giữ expert trên card theo mức dùng lại; đoán token từ hậu tố prompt rồi xác minh nhiều token một lượt |

Hai mục cuối đã có sẵn trong llmk (G1 và D5) và là phần dễ bị xem là phỏng theo dự án khác nhất. Khi công bố nên ghi nguồn kỹ thuật nền và chỉ nhận phần riêng: cách đo, điều kiện quyết định và cách ghép vào runtime. Không trình bày chúng như phát minh mới.

## Nguồn

Bản gốc hai vòng của GPT, prompt và log: `$HOME/llmk-opt/v3_1213/gpt/` (`prompt-1.md`, `plan-1.md`, `prompt-2.md`, `plan-2.md`). Bản đầu có 17 mục review và 15 mục cải tiến; tài liệu này chỉ giữ phần đã chốt sau phản biện.
