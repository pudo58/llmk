# Thiết kế kernel suy luận LLM cho Linux

> **Lưu trữ / Archived.** Đây là thiết kế ban đầu (chương trình C17 cho Linux, nhắm Qwen3), không còn khớp với mã. Mã hiện tại là runtime Rust cho Qwen4-35B-A3B (CPU + CUDA trên Windows); xem [README](../README.md), [CONG_THUC_TOKEN_GPU.md](CONG_THUC_TOKEN_GPU.md) và [KE_HOACH_KERNEL_RUST.md](KE_HOACH_KERNEL_RUST.md). Giữ lại làm lịch sử thiết kế.

Đọc [kế hoạch kernel MoE 80B](KE_HOACH_KERNEL_MOE_80B.md) để xem cách chia expert giữa RAM và NVMe trên máy 32 GB với RTX 4060.

**Quyết định kiến trúc.** Xây một chương trình Linux x86-64 bằng C17, với lõi suy luận, phép toán tensor và bộ quản lý expert do dự án tự viết. CPU có thể sinh token từ model lớn hơn RAM bằng cách đọc đúng các expert cần dùng từ SSD. Máy có GPU rời có thể giao một phần model cho GPU. Đơn vị phân phối là một executable ELF cài vào thư mục người dùng. Linux tiếp tục quản lý thiết bị, bộ nhớ ảo và luồng. Đây cũng là cách chạy của phần suy luận Linux trong dự án gợi cảm hứng. [Bản ý tưởng ban đầu](llm_kernel_ides.md) · [Phần Linux của llm.asm](https://github.com/alesha-pro/llm.asm/tree/main/01-qwen3-inference)

**Trạng thái.** Đây là đặc tả để triển khai. Các lệnh bên dưới mô tả giao diện của bản phát hành dự kiến. Các số về dung lượng được tính từ tensor và định dạng đã chọn. Ngày 27/11/2026 đã đo băng thông RAM và SSD của máy mốc trên Windows bằng hai chương trình trong `bench/`. Các trần tốc độ trong tài liệu suy ra từ hai số đo đó. Tốc độ của runtime vẫn phải đo trên Linux.

## 1. Mục tiêu trên máy đích

| Thuộc tính | Quyết định cho bản đầu |
|---|---|
| Máy mốc | Intel Core i5-12400, 6 nhân/12 luồng. RAM là một thanh 16 GB DDR4-2666 chạy single-channel, hệ thống nhìn thấy 15,77 GiB. Intel UHD Graphics 730. Một SSD NVMe dung lượng danh nghĩa 256 GB. Đây là kiểm kê từ Windows. Khi chạy Linux, chương trình đo lại tài nguyên sẵn dùng. |
| Model | Qwen3-0.6B để kiểm tra lõi. Qwen3-30B-A3B để nghiệm thu việc chạy model vượt RAM. |
| Phiên chạy | Một yêu cầu, batch 1 khi sinh token, tối đa 4.096 token cho cả prompt và phần sinh trong cấu hình mốc. Dùng greedy khi so kết quả. |
| Trải nghiệm cần đo | Thời gian từ khi gửi prompt tới token đầu (TTFT), số token/s sau đó và độ trễ p95 giữa hai token. Mốc thử nghiệm tương tác là 5 token/s ở decode. Điều kiện để máy mốc đạt mốc này nằm ở mục 3. |
| Tính độc lập | Runtime CPU dùng libc, libm và pthread của Linux. Dự án tự thực hiện forward pass, lượng tử, cache và I/O. Không liên kết llama.cpp, ggml, BLAS hay PyTorch. Python có thể dùng lúc chuyển model, kiểm thử và ở giao diện chat tùy chọn. |

Trên UHD 730, CPU và GPU cùng dùng DRAM. Phương án mặc định cho máy mốc là **CPU + RAM + NVMe**. Khi có backend GPU, chỉ chọn UHD nếu cả phiên thực tế chạy nhanh hơn trong cùng ngân sách RAM. Với GPU rời, VRAM là một ngân sách riêng và có thể chứa một phần model.

### Số đo trên máy mốc

| Phép đo | Kết quả | Ý nghĩa |
|---|---|---|
| Đọc RAM, 12 luồng (`read`) | 16,1 GB/s | Trần cho mọi phép nhân ma trận với vector |
| GEMV Q4, tích lũy FP32 (`avx2_f32`) | 13,2 GB/s | 82% băng thông đọc |
| GEMV Q4, vector đầu vào lượng tử Q8 (`avx2_q8`) | 15,0 GB/s | 93% băng thông đọc. Sai số lớn nhất bằng 2,6% RMS đầu ra |
| Đọc trực tiếp SSD theo khối expert | 1.693 MiB/s với 1 worker, 1.742 MiB/s với 4 worker | Ổ đã bão hòa ở 1 worker |

Kernel tính toán đã sát băng thông RAM, nên trên máy này tốc độ decode phụ thuộc chủ yếu vào số byte phải đọc cho mỗi token. Lúc đo máy đang bận, RAM trống 0,62 GiB, và `q4_gemv` chạy với ma trận 144 MiB thay cho 302 MiB mặc định. CPUID không báo AVX-VNNI nên hai kernel VNNI bị bỏ qua. `bench_expert_io.py` đang đọc theo hình dạng Qwen3-Next: khối 1,69 MiB, 10 khối mỗi lớp. Thông lượng MiB/s dùng lại được cho 30B. Thời gian mỗi lớp phải đo lại với khối 2,53 MiB, 8 khối mỗi lớp.

## 2. Thành phần và quyền sở hữu dữ liệu

![Kiến trúc kernel suy luận trên Linux](so_do_kernel_linux.svg)

Sơ đồ vẽ kiểu đặt GPU theo nhóm lớp. Kiểu theo loại tensor nằm ở mục 5.

| Thành phần dự kiến | Dữ liệu sở hữu và giao diện |
|---|---|
| `pack` | Công cụ chạy trước. Đọc checkpoint và xuất một tệp trọng số có chỉ mục. Lưu revision nguồn, chính sách lượng tử và tài nguyên tokenizer đi cùng bản phát hành model. |
| `model` | Mở tệp chỉ đọc, xác thực rồi trả về mô tả tensor và vùng byte của từng cặp `(layer, expert)`. Một phiên giữ nguyên phiên bản tệp. |
| `plan` | Nhận mô tả model, context yêu cầu, giới hạn người dùng và khả năng thiết bị. Xuất danh sách lớp của mỗi thiết bị, số byte từng vùng, số slot cache, số luồng và kiểu I/O. Lệnh `plan` giải thích được từng con số trước khi nạp trọng số. |
| `cpu` và `session` | CPU thực thi các phép toán. Phiên giữ vị trí token, KV theo lớp, lịch sử token và vùng làm việc tái sử dụng. Vòng decode dùng bộ nhớ đã cấp khi mở phiên. |
| `expert_cache` và `io_linux` | Cache sở hữu các slot có giới hạn. I/O đọc theo offset vào slot đã giữ chỗ. CPU nhận một tham chiếu có thời hạn và trả lại sau khi dùng. |
| `vulkan` | Backend tùy chọn, sở hữu trọng số, vùng tạm và KV của phần model thường trú trên GPU. Bản CPU có thể cài và chạy độc lập. |

### Đường đi của một token

1. Phiên nhận một token ID và vị trí `p`. CPU lấy hàng embedding của token. Với 30B, hàng này đọc thẳng từ gói trên SSD và dài đúng 4.096 byte ở BF16. Với cấu hình CPU, mọi lớp, final norm và đầu ra từ vựng chạy trên CPU. Với GPU rời có hai kiểu đặt trọng số, mô tả ở mục 5. Mỗi lần đổi thiết bị, một vector 2.048 phần tử đi qua ranh giới, khoảng 8 KiB ở FP32 với model 30B. Trên 30B, đầu ra và embedding có trọng số riêng.
2. Mỗi lớp chuẩn hóa đầu vào bằng RMSNorm, chiếu Q/K/V, chuẩn hóa từng head Q/K, áp RoPE rồi ghi K đã xoay và V vào KV-cache tại `p`. Attention dùng causal mask và grouped-query attention. Với model 30B có 32 Q-head, 4 KV-head và head dimension 128. Chiều đầu ra của phép chiếu Q là 4.096 dù hidden size chỉ là 2.048. Sau phép chiếu đầu ra attention, cộng residual.
3. Với lớp MoE trên CPU, áp RMSNorm rồi tính router. Tính softmax ở FP32, chọn đúng 8 trong 128 expert và chuẩn hóa lại trọng số của 8 expert đó. Cache cung cấp từng expert. Mỗi expert tính `down(SiLU(gate(x)) * up(x))`. Cộng các kết quả theo trọng số router và cộng residual. Lớp GPU tính cùng phép toán với expert đã thường trú. Qwen3-0.6B dùng một FFN dense ở bước này.
4. Sau lớp cuối, tính RMSNorm, logits và chọn token tiếp theo. Chỉ xác nhận vị trí KV của cả token khi các lớp hoàn tất. Dừng theo EOS của bản model hoặc khi đủ độ dài cho phép. Với prefill, bản đúng đầu tiên lặp cùng hàm theo thứ tự prompt. Bản tối ưu chia prompt thành cụm ngắn, giữ causal mask theo vị trí, gom các token gọi cùng expert trong từng lớp để dùng lại trọng số. [Mã tham chiếu Qwen3-MoE](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py) · [Cấu hình sinh token](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/generation_config.json)

## 3. Định dạng model trên SSD

Chọn **một kiểu Q4 cho expert**. Mỗi hàng ma trận được chia thành nhóm 32 trọng số. Một nhóm gồm 16 byte chứa 32 giá trị 4 bit và 2 byte scale FP16, tổng 18 byte. Quy ước đề xuất là scale bằng `max(abs(w))/7`, lượng tử về số nguyên gần nhất trong `[-7,7]`, nhóm toàn số 0 có scale và mã bằng 0. Khi đóng gói, làm tròn scale sang FP16 trước khi chọn mã, xử lý scale làm tròn về 0 như nhóm 0. Ghi nibble bù hai, phần tử chẵn ở bốn bit thấp. Khi giải mã, nhân mã có dấu với scale. CPU giải lượng tử từng block trong vòng nhân và cộng dồn FP32. Dùng đường scalar làm chuẩn cho SIMD và GPU.

**Attention và LM head cũng lượng tử theo block.** Nếu giữ BF16, hai phần này chiếm 2,43 trong 3,45 GB phải đọc cho mỗi token, và trần decode trên máy mốc là 4,7 token/s dù mọi expert đã nằm trong RAM. Công cụ đóng gói có hai chính sách. `a8` lưu các phép chiếu Q/K/V/O và LM head ở Q8: một nhóm 32 trọng số gồm 32 byte mã có dấu và 2 byte scale FP16, scale bằng `max(abs(w))/127`. `a4` dùng lại kiểu Q4 của expert. `a8` là mặc định cho tới khi Mốc 2 đo xong chất lượng của `a4`. Router, trọng số norm và embedding giữ BF16. Bảng embedding của 30B nằm lại trên SSD vì mỗi token chỉ cần một hàng.

| Phần trong tệp | Quy tắc đọc/ghi |
|---|---|
| Header | Magic, phiên bản, byte order little-endian, kiến trúc, kích thước model, loại lượng tử, offset và số mục của từng bảng. Các offset và chiều dài dùng 64 bit. |
| Chỉ mục và trọng số thường trú | Mỗi tensor có vai trò, lớp, shape, dtype và khoảng byte. Tôn trọng embedding/output dùng chung của 0.6B. Bảng embedding của 30B bắt đầu ở offset chia hết cho 4.096 để đọc được từng hàng. CPU nạp phần được phân cho CPU một lần. GPU nạp qua vùng staging có giới hạn. |
| Expert | Một mục cho mỗi cặp lớp/expert. Đặt ba tensor gate, up, down liên tiếp, cùng một lần đọc. Lưu độ dài payload và độ dài đã căn chỉnh riêng. Với model mốc, một expert dài 2.654.208 byte, chia hết cho 4.096. |
| Nhận dạng và kiểm tra | Tool đóng gói ghi revision checkpoint, hash tệp và cấu hình. Loader kiểm kích thước tệp, shape, số expert, các khoảng byte hợp lệ, tràn số và vùng chồng lấn ngoài alias hợp lệ. Lệnh kiểm toàn bộ hash chạy khi nhận model, để lúc mở phiên chỉ cần kiểm metadata. |

Converter đọc chỉ mục safetensors, tra tensor theo tên qua nhiều shard và chuyển từng dải hàng trong giới hạn RAM. Tính trước offset đích, ghi vào một tệp tạm cùng filesystem, kiểm tra rồi đổi tên nguyên tử. Khi thay gói đã có, tính cả chỗ cho tệp cũ và tệp tạm. Sao chép tài nguyên tokenizer và EOS đúng revision. Giao diện token ID cho phép kiểm thử lõi trước khi có giao diện văn bản. [Định dạng safetensors](https://github.com/safetensors/safetensors#format) · [Chỉ mục checkpoint Qwen](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/model.safetensors.index.json)

### Dung lượng và giới hạn băng thông

| Đại lượng của Qwen3-30B-A3B | Cách tính | Kết quả |
|---|---|---|
| Một expert Q4 | `3 × 2048 × 768 × 18/32` byte | 2,53125 MiB |
| Toàn bộ expert | `48 × 128 × 2,53125 MiB` | 15,1875 GiB |
| Phần ngoài expert nếu giữ BF16 | Từ số byte checkpoint BF16, trừ expert gốc | 2,87 GiB. Chỉ dùng làm mốc so sánh |
| Phần ngoài expert, gói `a8` | Attention và LM head ở 34/32 byte mỗi trọng số, router BF16 | 1,23 GiB thường trú, thêm 0,58 GiB embedding trên SSD |
| Phần ngoài expert, gói `a4` | Như trên với 18/32 byte mỗi trọng số | 0,66 GiB thường trú, thêm 0,58 GiB embedding trên SSD |
| Tổng gói | Expert cộng phần ngoài expert | Khoảng **17,0 GiB** với `a8`, **16,4 GiB** với `a4`, trước chỉ mục/căn chỉnh |
| Một token, 48 lớp CPU, mọi expert đều trượt cache | `48 × 8 × 2,53125 MiB` | **972 MiB** payload expert |
| Byte trọng số đọc cho một token | Expert, attention và LM head | 3,45 GB nếu giữ BF16, **2,31 GB** với `a8`, **1,70 GB** với `a4` |
| KV một phiên ở FP16 | `2 × 48 lớp × 4 KV-head × 128 × 2 byte` | 96 KiB/token, **384 MiB ở 4.096 token** |

Ở tốc độ mục tiêu 5 token/s, nếu 90% byte expert đã có trong RAM và phần thiếu đều phải xuống thiết bị, SSD cần cung cấp **486 MiB/s**. Nếu tỷ lệ trúng chỉ đạt 50%, nhu cầu tăng lên **2.430 MiB/s**. Đây là băng thông đọc hữu ích trung bình. Router của mỗi lớp tạo một lượt chờ riêng, và CPU vẫn phải tính attention cùng FFN. Với `L` lớp CPU, thay 48 bằng `L` trong phép tính traffic expert. Máy có thể chứa được model nhưng vẫn sinh token chậm. [Cấu hình Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json)

**Trần decode trên máy mốc.** Chia băng thông đo được cho số byte của một token, khi mọi expert đã nằm trong RAM. Phép tính chưa gồm attention trên KV, router và chọn token, nên tốc độ thật thấp hơn. Dòng BF16 giả định kernel BF16 đạt cùng tỷ lệ băng thông như kernel Q4.

| Chính sách | GB/token | Trần đọc RAM | `avx2_f32` | `avx2_q8` |
|---|---|---|---|---|
| Giữ BF16 | 3,45 | 4,7 tok/s | 3,8 | 4,4 |
| `a8` | 2,31 | 7,0 tok/s | 5,7 | 6,5 |
| `a4` | 1,70 | 9,5 tok/s | 7,8 | 8,8 |

Ở 1.742 MiB/s, mỗi 10% byte expert trượt cache thêm khoảng 56 ms cho một token. Bảng dưới cộng nối tiếp thời gian RAM của kernel `avx2_q8` với thời gian SSD. Chồng I/O với tính toán sẽ cho số cao hơn bảng.

| Tỷ lệ trúng theo byte | `a8` | `a4` |
|---|---|---|
| 100% | 6,5 tok/s | 8,8 tok/s |
| 90% | 4,8 | 5,9 |
| 80% | 3,8 | 4,4 |
| 50% | 2,3 | 2,5 |

Để đạt 5 token/s trên máy mốc, gói `a4` cần trúng khoảng 85% và gói `a8` cần khoảng 92%. Tỷ lệ trúng thật chưa có số đo. Mốc 0 đo nó trước khi viết runtime 30B.

**Dung lượng đĩa cần chuẩn bị.** Gói đã chuyển cần khoảng 17 GiB cộng metadata và tài nguyên tokenizer. Nên có ít nhất 20 GiB trống để đặt một bản. Nếu giữ cả checkpoint gốc 56,87 GiB và tạo gói mới trên cùng ổ, riêng hai phần dữ liệu chiếm khoảng 73,9 GiB. Mức chuẩn bị cho lần chuyển đầu là 80 GiB trống. Tại lần kiểm kê ngày 27/11/2026, phân vùng C: còn khoảng **2 GiB**. Để thử 30B trên máy này, cần một phân vùng Linux đủ chỗ hoặc một ổ khác chứa gói. Đo tốc độ trên đúng ổ sẽ dùng khi chạy.

## 4. Ngân sách RAM, VRAM và cache

Khi mở phiên, lấy mức cấp phát thêm nhỏ nhất từ `MemAvailable` và phần còn lại của mọi cgroup v2 cha có giới hạn hữu hạn (`memory.max − memory.current`). Chừa dự phòng cho thay đổi tải và page cache. Áp tiếp trần do người dùng đặt cho toàn tiến trình, sau khi trừ phần tiến trình đã chiếm. Đọc lại trước các lần cấp phát lớn. Tài nguyên iGPU lấy từ RAM chung chỉ tính một lần. Với dGPU, lấy ngân sách từng heap từ driver, chừa chỗ cho hệ hiển thị và vùng tạm. [cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) · [Vulkan memory budget](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html)

**Ví dụ trên máy 16 GB.** Giả sử Linux cho phép runtime dùng tổng cộng 12 GiB sau khi chừa dự phòng, chạy 30B trên CPU với context 4.096. Với gói `a8`, chi khoảng 1,23 GiB cho tensor thường trú, 0,375 GiB cho KV và dự trù 0,75 GiB cho tiến trình, scratch, staging cùng sổ cache. Còn khoảng **9,6 GiB cho khoảng 3.900 slot expert**, hơn 63% trong 6.144 expert. Gói `a4` còn khoảng 10,2 GiB, tức 67%. Với trần 8 GiB và cùng giả định, cache của gói `a8` còn khoảng 5,6 GiB, tức 37%. Trần 12 GiB chỉ thực tế khi Linux không chạy ứng dụng nặng khác: lúc kiểm kê, Windows trên máy mốc chỉ còn 0,62 GiB RAM trống. Planner thay dự trù scratch bằng số byte thật từ shape, số luồng và kích thước cụm prefill trước khi cam kết. Tỷ lệ trúng phụ thuộc chuỗi token và router, không thể suy ra chỉ từ số slot.

- Cấp KV theo lớp trên thiết bị thực thi lớp đó. Với 0.6B, 28 lớp và 8 KV-head cho KV FP16 là 448 MiB ở 4.096 token. Kiểm tra `prompt_tokens + max_new_tokens` ngay đầu phiên. Khi thiếu RAM, giảm cache rồi giảm kích thước cụm prefill. Nếu vẫn thiếu ở context người dùng yêu cầu, trả số byte thiếu và context khả dụng. [Cấu hình Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json)
- Cache CPU dùng LRU theo `(layer, expert_id)` trong một model đã mở. Slot đi qua `free → loading → ready`, có bộ đếm người đang dùng. Hai yêu cầu trùng khóa chờ cùng một lượt đọc. Chỉ thu hồi slot sẵn sàng có bộ đếm bằng 0. Nếu chỉ đủ một vài slot, tính expert theo đợt rồi nhả ngay. Dành ít nhất một slot cho lượt đọc bắt buộc. Tích lũy kết quả theo thứ tự top-k cố định để thứ tự SSD trả dữ liệu không làm đổi kết quả.
- I/O đầu tiên dùng worker đọc bằng `pread` và hàng đợi hữu hạn. Số lần đọc đồng thời bị chặn bởi số worker I/O và slot rảnh. Gửi các miss cùng lớp sớm, tính các hit trong khi chờ. Với decode, giữ tối đa 8 vector kết quả nhỏ rồi nhả slot ngay sau khi tính từng expert. Nhờ vậy cấu hình một slot cũng tiến được và phép cộng vẫn theo thứ tự cố định. Xử lý đọc thiếu, `EINTR`, EOF và lỗi thiết bị. Khi lỗi, đánh thức toàn bộ bên đang chờ, hủy lượt token và báo layer/expert/offset. Chỉ công bố slot sau khi đọc đủ. Prefetch dự đoán dành cho giai đoạn sau. Expert được dùng vẫn do router thật quyết định.
- `pread` qua page cache có thể giữ hai bản dữ liệu. Khi benchmark, ghi delta `/proc/self/io:read_bytes`, số byte runtime yêu cầu và `memory.current` trong cgroup thử nghiệm. Thử `O_DIRECT` khi số đo cho thấy áp lực RAM hoặc đọc lặp. Kiểm tra yêu cầu căn chỉnh của filesystem qua `statx` nếu có, căn buffer/offset/chiều dài và quay về buffered I/O khi thiết bị không hỗ trợ. [Linux open(2)](https://man7.org/linux/man-pages/man2/open.2.html) · [Linux proc_pid_io(5)](https://man7.org/linux/man-pages/man5/proc_pid_io.5.html)

## 5. Chọn cấu hình nhanh trên từng máy

| Tài nguyên | Cách sử dụng và quyết định của bộ đo |
|---|---|
| CPU | Một thread pool, chia theo hàng ma trận, mỗi worker có vùng tích lũy riêng. Có kernel C scalar và bản AVX2/FMA biên dịch riêng. Kiểm tính năng CPU/OS ở runtime. Với i5-12400, thử 1, 2, 4, 6 và 12 worker trong tập CPU/quota cho phép. Đo riêng prefill và decode vì số luồng tối ưu có thể khác nhau. Bản AVX2 có hai biến thể đã đo: tích lũy FP32, và lượng tử vector đầu vào sang Q8 rồi nhân số nguyên. Biến thể Q8 nhanh hơn 13% nhưng đổi kết quả số, nên chỉ bật sau khi qua kiểm tra logits ở Mốc 4. |
| SSD | Đo đọc các khối 2,53 MiB rải theo trace expert thật, thử độ sâu hàng đợi 1, 2, 4, 8 mà ngân sách slot cho phép. Ghi thời gian từ router chọn expert tới khi CPU có dữ liệu. Nếu chậm ở các lượt đọc nối tiếp, ưu tiên tăng cache hoặc chồng thời gian đọc với tính trước khi tăng số worker. Ổ của máy mốc cho cùng thông lượng ở 1 và 4 worker, nên trên ổ này chỉ cache mới giảm được thời gian chờ. |
| GPU rời | Một backend Vulkan Compute tùy chọn với shader do dự án viết. Planner xét hai kiểu đặt trọng số. **Theo loại tensor:** GPU giữ attention, KV và LM head của mọi lớp, CPU giữ router và expert. Với gói `a8`, kiểu này cần khoảng 1,6 GiB VRAM cộng scratch và lấy khỏi CPU 1,29 trong 2,31 GB phải đọc cho mỗi token. Đổi lại, mỗi token qua ranh giới CPU/GPU khoảng 96 lần. **Theo nhóm lớp:** GPU giữ trọn các lớp đầu `[0, g)`. Một lớp GPU chứa đủ attention, **128 expert**, KV tới context đã chọn và có scratch để chạy. Thử `g = 0` trước, sau đó một số giá trị `g` vừa ngân sách. Với VRAM từ 4 GiB trở xuống, đo kiểu theo loại tensor trước. Khi VRAM còn dư, đặt thêm expert của một số lớp lên GPU. Chọn theo tốc độ cả phiên, đã gồm thời gian đồng bộ ở ranh giới. Nạp khi mở phiên, giữ nguyên suốt phiên. Giới hạn descriptor/kiểu số của thiết bị quyết định cách chia buffer. Nếu cấp phát ban đầu thất bại, giảm phần đặt trên GPU rồi lập kế hoạch lại. |
| GPU tích hợp | Decode bị chặn bởi băng thông DRAM mà CPU và iGPU dùng chung, nên UHD 730 nằm ngoài lộ trình tăng tốc của máy mốc. Khi đã có backend GPU, có thể thử phép tính trên cùng ngân sách RAM toàn máy. Tính cả phần bộ nhớ driver dành riêng, thời gian đồng bộ và băng thông DRAM CPU/GPU tranh nhau. Đối với máy mốc, CPU-only luôn là ứng viên đem ra so. |
| Máy dư RAM hoặc nhiều socket | Khi mọi expert CPU vừa RAM, cung cấp chế độ nạp trước toàn bộ để bỏ I/O expert trong decode. Trên máy nhiều node NUMA, đo first-touch theo worker và truy cập RAM cục bộ trước khi thêm chia tensor liên socket. |

Trong decoder GPU, shader giải nén Q4 hoặc Q8 theo block ngay khi thực hiện phép nhân. Có thể đọc các nibble qua từ 32 bit và tích lũy FP32 trên thiết bị hỗ trợ tập phép toán của backend. Mỗi buffer/descriptor chỉ bao phủ tensor hoặc đoạn tensor vừa giới hạn thiết bị. Với 30B, riêng expert của một lớp đã chiếm **324 MiB**. Dùng tổng trọng số lớp, KV và scratch để tính số lớp vừa VRAM. Với 0.6B có trọng số đầu vào/đầu ra dùng chung, mốc kiểm thử đầu chạy hoàn toàn trên CPU.

Lệnh `tune` chạy trên một tập prompt ngắn, khóa model/context và ngân sách, rồi chọn median decode tok/s cao nhất trong các cấu hình đạt giới hạn độ trễ người dùng. Đo TTFT riêng cho ứng dụng có prompt dài. Chạy lại hai ứng viên tốt nhất ít nhất 5 lần sau warm-up. Nếu chênh dưới 5% hoặc biến thiên giữa các lượt lớn hơn chênh lệch, chọn phương án gọn hơn. Lưu kết quả kèm model hash, CPU/GPU, driver, build, context và ngân sách. Khi các thông tin này thay đổi, kết quả cũ chỉ còn giá trị tham khảo.

Khi tải nền làm `memory.current` chạm ngưỡng dự phòng hoặc `memory.high` liên tục kích hoạt, dừng nạp trước và thu hồi slot rảnh giữa hai token. Nếu GPU mất trong phiên, hủy bước đang tính. Có thể dựng lại KV trên CPU bằng cách phát lại các token ID đã xác nhận khi ngân sách cho phép. Không tiếp tục từ một KV-cache mới ghi dở.

## 6. Cài trên Linux và giao diện dự kiến

Bản CPU phát hành cho Linux x86-64. Build trên distro có phiên bản glibc thấp nhất công bố hỗ trợ, kiểm thử trên Ubuntu 22.04 và Debian 12. Công cụ cần để build là GCC hoặc Clang và Make. Bản phát hành có thể đóng thành tarball chứa ELF và hướng dẫn. Backend Vulkan là gói riêng dùng loader/driver của hệ thống, có shader SPIR-V đóng sẵn. Việc chạy CPU không cần quyền root, module nhân hoặc driver NVMe riêng.

Các lệnh sau là **hợp đồng CLI sau khi triển khai**. Ví dụ dùng thư mục model đã chuẩn bị và danh sách token ID trong một tệp văn bản, phân cách bằng khoảng trắng.

```bash
make
make install PREFIX="$HOME/.local"
export PATH="$HOME/.local/bin:$PATH"
llmk probe
llmk plan --model /models/qwen3-30b.llmk --ctx 4096 --ram 12GiB --gpu off
llmk run --model /models/qwen3-30b.llmk --ids-file prompt.ids --ctx 4096 --max-new 128
llmk tune --model /models/qwen3-30b.llmk --ctx 4096 --ram 12GiB
llmk bench --model /models/qwen3-30b.llmk --ids-file prompt.ids --ctx 4096 --max-new 128 --json
```

`probe` in tài nguyên tiến trình thực sự được dùng. `plan` chỉ đọc metadata và xuất bảng phân bổ. `run` nhận cùng cờ ngân sách và thiết bị, tự lập kế hoạch khi chưa có kết quả tune phù hợp. Lõi nhận/trả token ID. Giao diện `llmk-chat` tùy chọn dùng tokenizer và chat template đúng revision ở máy cục bộ, gửi token ID qua pipe cho tiến trình lõi và giải mã theo dòng UTF-8. Người chỉ cần chạy model có thể nhận gói đã chuyển sẵn. Người tạo gói dùng công cụ riêng `llmk-pack --source /models/qwen3-source --output /models/qwen3-30b.llmk`. Kiểm tra byte đích và dung lượng đĩa trước khi chuyển.

## 7. Lộ trình và tiêu chí nghiệm thu

| Mốc | Phần phải có | Cách biết đã đạt |
|---|---|---|
| 0. Số đo quyết định | Baseline llama.cpp trên máy mốc, trace router của 30B, mô phỏng LRU trên trace, chỗ chứa gói model | Có decode tok/s của llama.cpp dùng mmap ở trần 8 và 12 GiB, cho một bản Q4 và một bản khoảng 3 bit nằm trọn trong RAM. Có tỷ lệ trúng theo byte của LRU ở cache 4, 8 và 10 GiB, trên trace vài nghìn token gồm tiếng Việt, tiếng Anh và code. Nếu tỷ lệ trúng ở cache 10 GiB dưới 85%, bỏ mốc 5 tok/s cho máy 16 GB và chọn lại mục tiêu trước Mốc 3. |
| 1. ELF chạy model nhỏ | Loader, CPU scalar, Qwen3-0.6B, KV, greedy, CLI token ID, cài theo prefix | Trên Linux sạch, cài bằng tài khoản thường, sinh 128 token. Với fixture nhỏ FP32 và cùng input teacher-forced, so logits từng vị trí với tham chiếu trong sai số tuyệt đối/tương đối đã đặt. Kiểm tra prefill một lần và nạp từng token. |
| 2. MoE và Q4 | Pack streaming, phép nhân Q4, router top-8, cache thử nghiệm | Fixture nhỏ có router biết trước, ép chỉ còn 1–2 slot và ép I/O hoàn thành đảo thứ tự. So logits với đường CPU cùng trọng số Q4 đã giải lượng tử, toàn bộ expert ở RAM. So riêng chất lượng gói `a8` và `a4` với checkpoint BF16 trên văn bản giữ lại qua độ tăng NLL/token và tỷ lệ trùng top-1. Kết quả này quyết định chính sách mặc định. |
| 3. Demo 30B trên máy mốc | 48 lớp, tệp trên NVMe, giới hạn RAM, đo tốc độ, giao diện văn bản | Cùng prompt, sinh 128 token qua CLI, xác nhận có đọc từ thiết bị khi cache lạnh, RAM nằm trong ngân sách và swap không tăng trong cgroup thử. Công bố TTFT, tok/s, p95 và số MiB SSD/token. Đây là **mốc đầu tiên chứng minh mục tiêu chính**. |
| 4. Khai thác phần cứng | SIMD, thread pool, prefill theo cụm, tune | Chạy cùng model và token đầu vào. Đo riêng ảnh hưởng của từng thay đổi. Xác nhận so logits trong ngưỡng với đường scalar cùng pack. Công bố cấu hình đạt mốc 5 tok/s nếu kết quả đo đạt. |
| 5. GPU tùy chọn | Hai kiểu đặt trọng số trên GPU rời, planner nhận biết bộ nhớ dùng chung | So CPU với CPU+dGPU ở cả hai kiểu đặt, hoặc CPU+iGPU trên thiết bị có sẵn, cùng pack/context. Kiểm logits, lượng byte qua ranh giới, VRAM đỉnh và RAM đỉnh. Bản CPU vẫn chạy khi thiếu Vulkan. |

**Cách làm Mốc 0.** llama.cpp chỉ là mốc so sánh bên ngoài, runtime không liên kết với nó. Trace router là danh sách 8 expert được chọn ở từng lớp cho từng token. Lấy trace bằng cách vá llama.cpp để ghi các chỉ số top-k, hoặc chạy mã tham chiếu transformers trên một máy đủ RAM. Mô phỏng LRU chạy ngoại tuyến trên trace, nên thử được nhiều cỡ cache khi chưa có runtime. Máy mốc cần thêm một ổ hoặc khoảng 20 GiB trống và một bản Linux trước khi chạy được 30B, kể cả với llama.cpp. Mốc 1 không phụ thuộc Mốc 0 và có thể làm song song.

**Giao thức benchmark.** Lưu revision và hash model, CPU, RAM, thiết bị lưu trữ, bản Linux, driver, số worker, ngân sách, prompt ID và độ dài sinh. Chạy prompt 128, 512 và 2.048 token, sinh 128 token, lặp ít nhất 5 lần. So các chính sách cache trên cùng chuỗi token teacher-forced để đường đi của router có thể so được. Tách bài chạy sinh tự do để đo trải nghiệm chat. Chạy cùng bộ prompt và cùng trần RAM qua llama.cpp để có mốc so sánh. Ghi thời gian mở model riêng với TTFT, prefill tok/s, decode tok/s, độ trễ token p50/p95, tỷ lệ trúng theo byte, I/O logic/vật lý và thời gian chờ expert. Phân biệt cache ứng dụng lạnh, page cache Linux có thể còn nóng, và lần đọc vật lý đã xác nhận. Lặp với trần 8 và 12 GiB khi Linux cho phép để quan sát tác dụng thực của từng GiB RAM bổ sung.

**Kiểm tra kết quả số.** Với fixture FP32 nhỏ, đề xuất bắt đầu bằng điều kiện `abs(a-b) <= 1e-4 + 1e-4 * abs(b)` cho logits từng vị trí, với `b` là tham chiếu FP32 có cùng cách lưu KV. Trên CPU scalar cùng pack, đổi dung lượng cache hoặc đảo thứ tự I/O phải cho cùng logits từng bit nếu thứ tự phép tính giữ nguyên. Khi so SIMD/GPU, đo sai số logits, kiểm tra routing từng lớp ở các vị trí có khoảng cách top-8/top-9 đủ lớn và lưu vị trí sai đầu tiên. Kiểm thêm prompt tiếng Việt có dấu, EOS, prompt sát giới hạn và hai lượt chat để phát hiện sai tokenizer hoặc sai vị trí KV.

**Nếu thiếu tốc độ.** Nếu máy 16 GB sinh đúng nhưng p95 cao, xem trace token chậm. Nếu chờ SSD chiếm phần lớn thời gian, thử thay dung lượng/chính sách cache và độ sâu I/O trên cùng trace. Nếu SSD ít hoạt động, đo GEMV/attention và băng thông RAM theo số luồng. Nếu GPU làm TTFT hoặc decode xấu đi, dùng cấu hình CPU thắng phép đo. Các hướng như prefetch dự đoán, speculative decoding, phục vụ nhiều phiên và kernel tự boot có thể xét sau khi xác định được điểm nghẽn từ demo này.
