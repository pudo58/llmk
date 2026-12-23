# Decode chạy liền (`LLMK_GPU_FLOW`)

Trong một token decode, host xếp lệnh của mọi lớp rồi chỉ đợi card ở vài chỗ, thay vì đợi ở từng lớp. Kết quả trùng từng bit với đường thường, trên cả Windows lẫn Linux.

| Mức | DeltaNet và attention | MoE |
|---|---|---|
| không đặt | chạy liền trên mọi card | chạy liền, có [tiếp sức](#tiếp-sức-moe-chạy-liền-trên-card-nhỏ); không tiếp sức được thì chỉ khi card đủ expert |
| `0` | đợi host như trước | đợi host như trước |
| `1` | chạy liền | đợi host như trước |
| `2` | chạy liền | chạy liền dù card thiếu expert; expert trượt thì token báo lỗi. Chỉ để kiểm |

## Vì sao

Đường thường đợi card khoảng 95 lần mỗi token:

| Chỗ đợi | Số lần | Host cần gì |
|---|---:|---|
| MoE | 40 | ID expert router chọn, `inject` của HC, `x` cho expert trượt |
| DeltaNet | 30 | `beta` để tính sigmoid và softplus, `inject` |
| Attention | 10, hoặc 20 khi quá 2.048 vị trí | K/V mới cho bản sao trên host, `inject`; khoá indexer để chọn block |
| PLE, đầu ra, LM head | khoảng 5 | |

Trên L40 48 GB, mọi expert nằm trên card nên CPU không tính gì, vậy mà mỗi token vẫn mất khoảng 9 ms. Phần lớn là thời gian đợi này.

## Cách hoạt động

- **Cổng trên card.** Kernel `flow_gate` tính cổng DeltaNet (`g`, `beta`) và gain của HC. `exp` và `ln` tính ở f64 rồi làm tròn về f32. Trên Windows, host dùng `expf` và `logf` của UCRT, vốn bằng đúng bản f64 làm tròn trên toàn miền dùng (đã so mọi giá trị f32). `expf` của glibc lệch 1 ulp ở khoảng 0,7% giá trị, nên trên nền khác host tính `exp`, `ln` ở f64 rồi làm tròn (`exp::math::exp32`, `ln32`), cho mọi phép của đường Qwen4 trên host. Vì vậy decode trên Linux ra số khác bản trước `LLMK_GPU_FLOW`.
- **K/V về cuối token.** K, V và khoá indexer mới của từng lớp chép vào một buffer ghim. Host nối chúng vào bản sao KV sau lần đợi cuối. Quá 2.048 vị trí, host vẫn đợi khoá indexer ở mỗi lớp attention để chọn block.
- **KV lớn thêm ở đầu token.** Vùng KV cấp theo nấc 256 vị trí. Khi token kế không còn vừa, runtime cấp vùng mới trước khi chọn chế độ. Thiếu VRAM thì expert bị đẩy ở đó, và token chạy MoE theo đường thường thay vì trượt expert giữa chừng.
- **Router không về host.** Kernel `moe_route` vốn đã tự tra bảng expert trên card. Kết quả của mọi lớp ghi vào một bảng, đọc một lần ở cuối token để kiểm mọi expert đã trúng và cập nhật LRU.
- **Nạp đủ expert.** Khi sức chứa decode đủ cho mọi expert, llmk nạp hết lên card lúc mở model ở mọi mức, kể cả `0`, và nạp bù sau prefill nếu vùng tạm của lô đã đẩy vài expert ra. Qwen4-35B-A3B Q4_K_M cần khoảng 21 GiB cho expert và trọng số cố định, cộng vùng làm việc.

Khi card thiếu expert, host phải biết router chọn gì để tính phần trượt trên CPU. Card nhỏ vì vậy dùng cách tiếp sức ở mục sau. Khi tiếp sức không chạy được, MoE đợi host ở từng lớp như trước.

## Tiếp sức: MoE chạy liền trên card nhỏ

Host xếp lệnh của cả token, còn phần trượt đi qua một hộp thư trong RAM ghim mà cả card lẫn CPU đọc ghi trực tiếp:

1. Sau router, kernel `relay_out` ghi kết quả router và `x` của lớp vào hộp thư rồi dựng cờ. Card tính tiếp các expert trúng và shared expert.
2. Một luồng CPU riêng đọc cờ, tính các expert trượt bằng pool GEMV, ghi tổng của chúng vào hộp thư và dựng cờ trả lời.
3. Cuối MoE, kernel `relay_in` đọc cờ trả lời cho tới khi thấy rồi cộng phần CPU vào `y`. Lớp không có expert trượt thì bỏ qua bước này.

Trước đây mỗi lớp phải qua hai lượt driver: card báo xong cho host, host xếp lệnh tiếp. Trên Windows việc này để card rảnh khoảng 0,27 ms ở mỗi lớp có expert trượt.

**Thứ tự cộng giữ nguyên** (`y` cộng phần CPU, rồi nhân gain), nên với cùng cách chia việc, logits trùng bit với đường đợi.

**Cache card cập nhật ở cuối token.** Bảng expert trên card đứng yên trong một token. Hết token, host mới cập nhật LRU và chọn expert nhận vào card. Ô của expert bị đẩy xoá ngay đầu token kế; ô của expert mới ghi từ lớp 10, khi DMA đã xong. So với đường đợi, một expert mới lên card muộn hơn tối đa một token, nên hai đường có thể chia việc khác nhau và lệch nhau ở mức làm tròn.

**Khi CPU bị nghẽn.** Windows dừng driver nếu card không nhường được trong 2 giây, nên `relay_in` bỏ cuộc sau khoảng 1–1,5 giây (ví dụ lúc máy tráo RAM ra đĩa). Token đó hỏng; decoder nạp lại cả chuỗi, tắt tiếp sức tới hết phiên và sinh tiếp. `LLMK_RELAY_STALL=N` mô phỏng việc này.

**Điều kiện.** Mọi expert nằm trong RAM (preload), router 256 chọn 8 chạy trên card, `hidden` 2.048. Lượt kiểm nhiều token (`LLMK_VERIFY`) có đường tiếp sức riêng, xem [D5](D5.md#lô-tiếp-sức-23122026).

## Kiểm tra

- `flow_gate_matches_host_bits`: 800.000 cặp cổng trên bốn khoảng giá trị, lệch 0 bit so với công thức host, trên Windows và Linux.
- `flow_matches_the_waiting_path` (model thật, RTX 4060): so logits của chuỗi ID cố định, sau khi mọi expert của chuỗi đã trên card. Chuỗi ngắn (attention dense) và chuỗi 2.060 vị trí (sparse) trùng bit ở mức 1 và 2. Chuỗi vắt qua mốc 2.048 trùng bit ở mức 1.

```powershell
$env:LLMK_GGUF = 'model.gguf'; $env:LLMK_GPU_INSERT = '8'; $env:LLMK_GPU_ADMIT = '0'; $env:LLMK_GPU_G1 = '0'
cargo test --release -p llmk-decoder --test flow flow_ -- --ignored --nocapture
```

- `lot_matches_single_steps` (model thật): xem [D5](D5.md#lô-tiếp-sức-23122026), cùng biến môi trường với test dưới, lọc tên `lot`.
- `relay_matches_the_waiting_path` (model thật): cache card cố định 1.024 ô và không nhận expert mới, nên mỗi token có hơn trăm expert trượt. Chuỗi 300 và 2.100 vị trí, 24 token, ba lượt tiếp sức đều trùng bit với mức 0.

```powershell
$env:LLMK_GGUF = 'model.gguf'; $env:LLMK_GPU_INSERT = '0'; $env:LLMK_GPU_EXPERT_CAP = '1024'
cargo test --release -p llmk-decoder --test flow relay -- --ignored --nocapture
```

## Đo mức `1` trên RTX 4060 8 GB

Phép đo này có trước tiếp sức. Card giữ 2.376 trong 10.240 expert, nên MoE đi đường cũ; chỉ DeltaNet và attention chạy liền. So `LLMK_GPU_FLOW=1` với `0` trên cùng binary, chế độ tất định, 256 token sinh, các cặp xen kẽ thứ tự. Mọi cặp trùng 256/256 ID.

| Prompt | Cặp | Trung vị | Khoảng | Máy |
|---|---:|---:|---:|---|
| `docs_4000` | 6 | 1,072x | 1,039–1,098 | rảnh |
| `docs_400` | 3 | 1,100x | 0,916–1,119 | có tải |
| `docs_2000` | 3 | 1,175x | 1,096–1,180 | có tải |
| `rep400x10` | 3 | 0,951x | 0,861–1,024 | có tải |

Khi máy rảnh, decode `docs_4000` từ 39,6–40,9 lên 42,5–43,7 tok/s. Ba dòng sau đo khi ứng dụng khác đang dùng CPU và card. Lúc đó prefill (không đi qua đường mới) cũng chênh tới 20% giữa các lượt, nên ba dòng này chỉ để tham khảo. `rep400x10` cần đo lại khi máy rảnh.

Cổng nghiệm thu với mặc định mới: accept `LLMK_GPU_HC_MMA=0` lệch 0/14, m5 lệch 0/12.

## Đo trên RTX 4090 24 GB (Linux)

Card có 11.243 slot, đủ cho cả 10.240 expert, nên ở mặc định MoE cũng chạy liền và CPU không tính expert nào. So với bản `2b2ad3d` (trước `LLMK_GPU_FLOW`), 256 token sinh, 6 vòng, thứ tự cấu hình xoay vòng. Decode, tok/s, trung vị và khoảng:

| Prompt | Bản cũ | `0` | `1` | không đặt |
|---|---:|---:|---:|---:|
| `docs_4000` | 131,8 (131,3–132,5) | 133,8 (133,4–134,4) | 139,3 (135,9–139,7) | 146,0 (141,4–146,8) |
| `docs_400` | 137,1 (135,2–139,1) | 149,1 (148,9–149,6) | 155,1 (154,3–155,6) | 164,7 (164,2–165,4) |
| `rep400x10` | 134,4 (131,7–135,2) | 134,9 (132,5–135,1) | 140,7 (139,8–141,0) | 147,4 (147,0–147,7) |

Tỉ lệ theo cặp cùng vòng:

| Prompt | `1` / `0` | không đặt / `0` | không đặt / bản cũ |
|---|---:|---:|---:|
| `docs_4000` | 1,041x (1,014–1,045) | 1,089x (1,053–1,099) | 1,105x (1,076–1,115) |
| `docs_400` | 1,040x (1,036–1,044) | 1,105x (1,100–1,108) | 1,202x (1,180–1,218) |
| `rep400x10` | 1,044x (1,041–1,062) | 1,093x (1,088–1,112) | 1,099x (1,088–1,116) |

Trên cùng prompt, mọi mức cho cùng 256 ID. Với `docs_4000` và 64 token, logits của `0`, `1`, `2` và không đặt trùng byte qua hai lượt. Bản cũ ra ID khác ở `docs_4000` và `docs_400` vì cổng trên Linux đổi cách tính (mục "Cổng trên card"); `rep400x10` trùng.

`0` nhanh hơn bản cũ ở `docs_400` (1,088x) vì bản mới nạp hết expert lên card lúc mở model, mất 0,8 s. Đây cũng là lý do prefill `docs_4000` tăng từ khoảng 1.930 lên 2.570 tok/s. Tính cả 0,8 s nạp, lượt prefill đầu tiên còn chậm hơn bản cũ một chút (`docs_4000`: khoảng 2,35 s so với 2,07 s).

## Băng ghi: cả token trong vài CUDA Graph

Trên Windows, mỗi lần khởi động một kernel tốn 6–7 µs của card dù kernel gần như không làm gì. Đo bằng 400 kernel xếp sẵn, µs mỗi kernel:

| Kernel | Từng lệnh | Trong graph |
|---|---:|---:|
| gần như rỗng | 6,1 | 0,9 |
| tính khoảng 6 µs | 8,7 | 6,4 |
| đọc 16 MB | 18,8 | 17,4 |

Một token chạy 985 kernel. Tiếp sức xếp cả token từ đầu, nên có thể gói các lệnh thành graph. Chia kernel ra hai stream thì không nhanh hơn.

Khi tiếp sức đang chạy, `enqueue` và `dtod` chỉ ghi lệnh vào băng (`gpu/drv/tape.rs`): kernel, lưới và mọi byte tham số. Lệnh nào khác động tới stream (chép host, event, đợi) thì giao đoạn đang có trước:

- đoạn trùng từng byte với đoạn đã dựng graph: phát lại graph đó;
- đoạn gặp lần thứ hai: dựng graph rồi chạy;
- đoạn lạ: chạy từng lệnh.

Vì so cả đoạn, một buffer được cấp lại ở địa chỉ khác chỉ làm đoạn đó thành đoạn lạ, không bao giờ chạy graph với địa chỉ cũ. Để lệnh của mọi token giống nhau, `relay_out` và `relay_in` đọc số hiệu token từ một ô trên card thay vì qua tham số. Lớp đã bỏ cuộc vì CPU nghẽn cũng ghi vào ô đó, để các lớp sau trong cùng graph không đợi thêm.

`LLMK_GPU_G3=0` tắt băng ghi.

**Đo trên RTX 4060 (23/12/2026),** `docs_4000`, so với tiếp sức chưa có băng ghi (`28c36a2`). Ở phép đo này attention còn chạy ngoài băng. Hai bản sinh cùng chuỗi token với logits trùng byte, nên so được từng token: lấy trung vị thời gian chạy qua các lớp của mỗi token trong 10 lượt.

| | Trước | Có băng ghi |
|---|---:|---:|
| Chạy qua các lớp, ms mỗi token | 17,70 | 16,71 (−5,6%, nhanh hơn ở 192/199 token) |
| tok/s, 5 cặp lúc máy yên (có profile) | 48,3 / 46,2 / 48,2 / 45,9 / 48,1 | 51,0 / 47,9 / 47,9 / 49,5 / 50,2 (trung vị +4,5%) |

Hai loạt cặp khác đo lúc Docker, WSL chiếm RAM dao động từ 32 đến 54 tok/s trên cùng một bản nên không dùng để kết luận.

Lợi thật nhỏ hơn nhiều so với tổng chi phí khởi động, vì phần lớn thời gian token giờ nằm ở chuỗi card – CPU nối tiếp nhau: mỗi lớp card cần 170–200 µs để tới router (355 µs ở lớp attention), rồi CPU tính expert trượt. Attention tốn gấp đôi vì host phải đợi khoá indexer để chọn khối ngay giữa token; mục sau bỏ lần đợi này.

Kiểm tra: accept lệch 0/14, m5 lệch 0/12 với `LLMK_GPU_FLOW=1`. Ở mặc định, dump logits của 12 prompt trùng byte với bản `28c36a2`.

## Attention không đợi host

Trước đây mỗi lớp attention phải chạy ngoài băng: vị trí và số hàng K/V nằm trong tham số kernel, và khi quá 2.048 vị trí host còn phải đợi khoá indexer rồi mới chọn khối. Giờ (`gpu/drv/attn_relay.rs`):

- Vị trí, header của lõi attention và bảng RoPE nằm trong một ô trên card, ghi một lần mỗi token. Lệnh của mọi token giống nhau nên attention nằm trong graph.
- K, V mới ra một vùng tạm cố định, rồi kernel `kv_put` đưa vào đúng hàng và gửi về RAM ghim.
- Quá 2.048 vị trí, `pick_out` gửi khoá và query indexer qua hộp thư. Luồng CPU của tiếp sức chọn khối (`exp/attn/relay.rs`), `pick_in` nhận danh sách vị trí. Khi CPU nghẽn thì bỏ cuộc và phục hồi như MoE.

Mỗi token còn 11 kernel chạy riêng (trước là 110) và 9 lần host đợi card (trước là 19). Dưới 64 vị trí vẫn đi đường cũ, vì ở đó đường thường dùng kernel khác.

Đo trên RTX 4060 (23/12/2026), so với bản chỉ có băng ghi (`cbd7884`): thời gian chạy qua các lớp của từng token, gộp mọi lượt theo phân vị. Máy đang thiếu RAM trống nên từng lượt dao động nhiều; hai bản chạy xen kẽ, đảo thứ tự ở nửa sau.

| Prompt | Lượt mỗi bản | Nhanh nhất, ms | Phân vị 25, ms | Trung vị, ms |
|---|---:|---:|---:|---:|
| `docs_4000` (sparse) | 10 | 15,52 → 14,84 (−4,4%) | 17,06 → 15,99 (−6,3%) | 18,66 → 17,18 (−7,9%) |
| 500 token đầu của nó (dense) | 8 | 14,53 → 14,01 (−3,6%) | 15,28 → 14,75 (−3,5%) | 15,85 → 15,56 (−1,8%) |

Kiểm tra: với cache card cố định, logits trùng byte với bản trước ở prompt 30, 500, 2.010 (vượt mốc 2.048 giữa lúc sinh) và 4.000 token. Ở mặc định, dump của 12 prompt trùng byte. Accept lệch 0/14, m5 lệch 0/12 với `LLMK_GPU_FLOW=1`.

## Tiếp sức và băng ghi trên RTX 4090 (Linux, 23/12/2026)

Pod RTX 4090 24 GB, driver 595, Threadripper PRO 3955WX nhưng container chỉ được 5,1 nhân CPU, `--ram 24GiB`. Các cấu hình chạy xoay vòng thứ tự.

**Card chứa đủ expert** (mặc định trên card này). CPU không tính expert nào, nhưng token vẫn đi đường tiếp sức: nhờ đó lệnh nằm trong graph và host không phải đợi khoá indexer. Trước đây card đủ expert đi đường riêng, không có hai thứ này. tok/s, trung vị và khoảng, 256 token:

| Prompt | Vòng | Đi đường riêng (`04975c2`) | Đi đường tiếp sức | Tỷ lệ theo cặp |
|---|---:|---:|---:|---:|
| `docs_4000` | 4 | 151,8 (150,5–153,5) | 155,7 (152,3–157,5) | 1,023 (1,011–1,032) |
| `docs_400` | 4 | 170,7 (170,4–170,8) | 178,7 (177,3–178,8) | 1,046 (1,041–1,048) |
| `rep400x10` | 3 | 155,4 (152,5–155,6) | 160,9 (160,4–161,3) | 1,034 (1,032–1,058) |

**Card thiếu expert**, giả lập bằng `LLMK_GPU_EXPERT_CAP=6000`, `docs_4000`, 200 token, 4 vòng: 99,8 tok/s ở bản trước tiếp sức (`e9aca53`), 111,8 tok/s ở `04975c2` (1,121 lần, 1,117–1,126). Đây chỉ là số của máy này: phần CPU bị giới hạn 5,1 nhân.

Kiểm tra trên Linux: logits trùng byte giữa đường đợi, tiếp sức và tắt băng ghi (cache cố định 2.048 ô), và giữa mức `2` với mặc định khi card đủ expert. `LLMK_RELAY_STALL` phục hồi đúng. Test đạt 367, hỏng 1: `block_group_matches_golden_fixture`. Test này cũng hỏng ở bản `e9aca53`: checksum mẫu ghi trên Windows còn đường CPU trên Linux làm tròn khác.

## Lấp các khoảng card chờ CPU (23/12/2026)

Sau khi có tiếp sức, card vẫn rảnh ở đầu và cuối mỗi token. Đo bằng đồng hồ host trên RTX 4060, prompt 500 token, 100 token sinh, một lượt mỗi bản:

| Đoạn | Trước, ms/token | Sau, ms/token |
|---|---:|---:|
| Đọc hàng PLE, xếp lớp 0, tính PLE ở lớp 1 | 2,12 | 1,73 |
| Ghi sổ cache rồi chọn token | 1,24 | 0,65 |

- **Hàng PLE đọc trong lúc card tính lớp 0.** `GatherPlan::gather_begin` giao việc cho nhóm luồng đọc rồi trở về; `PleToken::get` lấy byte khi tới lớp PLE. Key và value của PLE cũng gộp còn một lần đợi card.
- **Card chọn token trong lúc host ghi sổ.** Cuối token, `mix_and_pick` xếp luôn ba kernel của [bản phác LM head](CHON_TOKEN_BAN_PHAC.md) trên đầu ra lớp cuối còn nằm ở card. Host đợi event báo đầu ra đã về, ghi sổ, rồi mới đợi token. Khoá token về bằng `host_copy`: dùng `cuMemcpyDtoH` thì 8 byte này phải xếp hàng sau các lệnh chép expert và mất hết phần lợi.

**Đo cả hai thay đổi cùng bản phác** trên RTX 4060, so với `648e823`, `--ram 22GiB --gpu`, các cặp xen kẽ, tok/s:

| Prompt | Trước | Sau | Tỷ lệ từng cặp |
|---|---|---|---|
| 500 token, sinh 200 | 58,3 / 59,4 / 59,9 / 59,4 | 65,2 / 63,3 / 62,4 / 64,0 | 1,118 / 1,066 / 1,042 / 1,079 |
| `docs_4000`, sinh 160 | 56,4 / 56,7 / 54,9 | 60,9 / 58,9 / 59,2 | 1,079 / 1,040 / 1,078 |
| Văn bản lặp, sinh 256 | 116,5 / 118,1 | 121,9 / 123,4 | 1,047 / 1,045 |

Ở hai prompt đầu, bản mới sinh chuỗi token khác bản cũ, vì bản phác chiếm chỗ của 64 expert nên một phần việc chuyển sang CPU và làm tròn khác. Với số expert cố định, 12 prompt × 250 token cho đúng chuỗi cũ. Không bản phác (`LLMK_GPU_G4=1`), dump logits của 12 prompt trùng byte với bản trước ở mặc định; accept lệch 0/14 và m5 lệch 0/12 với `LLMK_GPU_FLOW=1`.

**Đổi chính sách giữ expert thì sao.** Mô phỏng trên vết router thật (prompt 500 token, 400 token sinh, 2.368 ô): chính sách hiện tại trượt 63,0 expert mỗi token với khoảng 7 lần chép. LRU hay tần suất giảm dần với cùng số lần chép cho 61–62, tức bớt không quá 0,1 ms. Muốn xuống 52 phải chép 45 expert (92 MB) mỗi token. Biết trước tương lai thì còn 26. Không làm.

## Đo tiếp sức trên RTX 4060 (23/12/2026)

So bản này (tiếp sức, chọn token trên card) với bản trước (`e9aca53`), `--ram 22GiB`, các cặp xen kẽ, tok/s:

| Prompt | Bản trước | Bản này | Tỷ lệ từng cặp |
|---|---|---|---|
| `docs_4000`, 256 token, 5 cặp | 42,6 / 45,7 / 45,4 / 44,1 / 43,4 | 49,7 / 48,8 / 48,8 / 48,9 / 47,3 | 1,167 / 1,068 / 1,075 / 1,110 / 1,089 |
| Chat ngắn, 300 token, 3 cặp | 47,3 / 47,1 / 47,0 | 52,6 / 51,8 / 52,7 | 1,112 / 1,101 / 1,121 |
| Văn bản lặp, 256 token, 3 cặp | 96,7 / 94,4 / 94,8 | 93,7 / 94,4 / 98,4 | 0,969 / 0,999 / 1,038 |

Văn bản lặp chạy bằng lượt kiểm nhiều token nên không đổi. Riêng việc chọn token trên card (`LLMK_GPU_G4`, nay bật mặc định) góp khoảng 1,5–2%.

Kiểm tra: với `LLMK_GPU_FLOW=1` (cách chia việc cũ), accept lệch 0/14 và m5 lệch 0/12. Ở mặc định, cổng KL v2 đạt: 361/384 token đúng top-1, bằng bản cũ; số bước vượt trần 54,5 (trần 60), prompt vượt trung bình 3,0 (trần 4), lỗi top-1 mới 7 (trần 8).

Mỗi token còn khoảng 12 ms card tính, 2–2,8 ms cho lớp đầu ra, và phần đợi CPU. CPU tốn khoảng 50 µs cố định cho mỗi lớp có expert trượt, cộng 62 µs mỗi expert: 2 MB ở khoảng 30 GB/s, gần hết băng thông DDR4-2666 hai kênh. Thêm luồng không nhanh hơn (8 luồng ngang 12, 14 luồng chậm hẳn).

**Đã thử, không giữ:**

- **Đoán expert sắp cần để nạp sẵn vào cache L3.** Chạy router trên đầu vào của khối đứng trước, 16 ID đứng đầu phủ được 66% expert trượt. Tốc độ lại giảm: 39 tok/s với 12 luồng, 44–47 với 1–4 luồng, so với 47–49 khi không đoán. Các luồng nạp giành lõi với luồng xếp lệnh cho card.
- **Tính lớp 0 trong lúc đọc hàng PLE, và ghi sổ cache trong lúc card tính LM head.** Lần thử đầu không khác ngoài nhiễu. Làm lại cùng ngày thì có lợi, xem mục "Lấp các khoảng card chờ CPU".
- **Cache card lớn hơn.** Từ 1.664 lên 2.432 ô chỉ thêm khoảng 2%, nên không làm hai cỡ ô riêng cho Q4_K và Q6_K.

Code: `gpu/gen_flow.py`, `gpu/gen_host.py`, `gpu/drv/{flow,relay,tape,attn_relay}.rs`, `exp/attn/relay.rs`, `gpu/rt/flow.rs`, `exp/forward/{flow,relay}.rs`, `exp/ffn/relay.rs`, `decoder/late.rs`.
