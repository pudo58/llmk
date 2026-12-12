# Kế hoạch và kiến trúc kernel MoE 80B trên Linux

> **Lưu trữ / Archived.** Đây là kế hoạch ban đầu (runtime C17 cho Linux, nhắm Qwen3-Next-80B), không còn khớp với mã. Mã hiện tại là runtime Rust cho Qwen4-35B-A3B (CPU + CUDA trên Windows); xem [README](../README.md), [CONG_THUC_TOKEN_GPU.md](CONG_THUC_TOKEN_GPU.md) và [KE_HOACH_KERNEL_RUST.md](KE_HOACH_KERNEL_RUST.md). Giữ lại làm lịch sử thiết kế.

**Mục tiêu.** Chạy Qwen3-Next-80B-A3B-Instruct Q4 trên i5-13400F, RAM 32 GB, RTX 4060 8 GB và SSD NVMe. Kiến trúc đề xuất dùng một lõi suy luận có hai chế độ. Chế độ cơ sở sinh từng token. Chế độ tối ưu xác minh nhiều token nháp và quyết định dừng phần đuôi tại router của từng lớp theo dữ liệu cần đọc từ SSD. Bản demo đầu dùng một phiên chat, context 4.096 token tính cả prompt và đầu ra. Đây là kế hoạch triển khai. Hiện có phép thử một expert, mô phỏng cache và phép thử truy hồi DeltaNet trên dữ liệu tổng hợp. [Kiến trúc bản tối ưu](#6-kiến-trúc-đề-xuất-cho-bản-tối-ưu) · [Thiết kế lõi Linux](THIET_KE_KERNEL_LINUX.md)

## 1. Quyết định kiến trúc

- **Runtime** là executable C17 cho Linux x86-64. Dùng CPU scalar làm tham chiếu, sau đó thêm AVX2 và thread pool. Phần C tự thực hiện phép toán, router, lưu trạng thái và I/O. Công cụ đóng gói hoặc thu trace có thể dùng Python. llama.cpp dùng làm chương trình đối chiếu bên ngoài. Backend Vulkan phụ thuộc loader và driver hệ thống, được thêm sau khi đường CPU đã đúng.
- **Đơn vị cấp phát RAM** là một khối 432 KiB của routed expert. Bộ lập kế hoạch cấp một ngân sách RAM chung cho trọng số ngoài expert, trạng thái, vùng tạm, cache và bộ đệm đọc. SSD giữ gói đầy đủ. Với GPU rời, thử đưa nguyên một nhóm lớp liên tiếp lên VRAM để chỉ có một điểm chuyển hidden state giữa hai thiết bị.
- **Kiến trúc model** là Qwen3-Next. Có 48 lớp, gồm 36 Gated DeltaNet và 12 gated attention. Mỗi lớp chọn 10 trong 512 routed expert và còn có một shared expert chạy thường xuyên. Trạng thái DeltaNet gồm bộ nhớ convolution và trạng thái truy hồi. Các lớp full attention giữ KV. Cần triển khai cả hai đường theo mã tham chiếu, bao gồm partial RoPE, cổng attention và cổng shared expert. Đầu MTP được bỏ khỏi gói suy luận một token. [Cấu hình Qwen](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json) · [Mã tham chiếu Transformers](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_next/modeling_qwen3_next.py)

```mermaid
flowchart LR
    HF["Checkpoint Qwen"] --> PACK["Công cụ đóng gói"]
    PACK --> SSD["NVMe: chỉ mục và trọng số"]
    SSD --> PLAN["Planner: trần RAM, VRAM, context"]
    PLAN -.-> CPU
    PLAN -.-> GPU
    CLI["CLI gửi token ID"] -->|"Chạy hoàn toàn trên CPU"| CPU
    CLI -->|"Khi dùng GPU"| GPU["GPU: embedding, các lớp đầu và trạng thái"]
    GPU -->|"Hidden state"| CPU
    subgraph HOST["Runtime trên CPU"]
        CPU["Lớp DeltaNet hoặc gated attention"] --> ROUTE["Router chọn đúng 10 expert"]
        ROUTE --> CACHE["Cache RAM: tra các phần expert"]
        CACHE -->|"Phần đã sẵn sàng"| FFN["Tính SwiGLU và cộng các phần"]
        CACHE -->|"Phần còn thiếu"| IO["Hàng đợi đọc SSD có giới hạn"]
        IO -->|"Đọc xong vào slot RAM"| CACHE
        FFN --> REDUCE["Trộn kết quả router và shared expert"]
        REDUCE -->|"Lớp kế tiếp"| CPU
    end
    SSD -->|"Đọc theo offset"| IO
    REDUCE -->|"Sau lớp cuối"| HEAD["LM head và token mới"]
```

Sơ đồ trên là đường cơ sở sinh từng token. Ở đường CPU, phiên tra embedding trước lớp đầu. Trên mỗi lớp, router nhận kết quả sau attention hoặc DeltaNet và xác định đủ 10 expert. Runtime gửi yêu cầu đọc các phần còn thiếu, rồi tính các phần đã sẵn sàng và shared expert. Bộ cộng nhận đủ đóng góp của lớp trước khi chuyển sang lớp tiếp theo. Vị trí token chỉ được xác nhận khi cả lượt forward hoàn tất.

## 2. Định dạng gói và bộ nhớ

Một expert có hidden size 2.048 và FFN width 512. Chia chiều FFN thành bốn dải 128 neuron. Mỗi dải bao gồm 128 hàng của cả `gate` và `up`, cùng 128 cột tương ứng của `down`. Mỗi dải cho một vector đóng góp 2.048 phần tử. Tổng bốn vector bằng đầu ra SwiGLU của expert trong số học thực. Hai cách lưu cache phải dùng cùng thứ tự cộng FP32 để thao tác I/O hoàn thành sớm hoặc muộn không làm thay đổi kết quả.

| Hạng mục | Gói thử nghiệm |
|---|---|
| Q4 | Mỗi nhóm 32 trọng số cùng hàng lưu 16 byte mã và một scale FP16 2 byte. Dải 128 đi qua đúng biên nhóm Q4. Converter giữ nguyên nhóm và scale khi đổi bố cục. |
| Khối và expert | Một khối **432 KiB**. Một expert **1,6875 MiB**. Bốn khối ở liền nhau, căn đầu theo 4 KiB. Có thể đọc nguyên expert một lần hoặc đọc ba khối cuối bằng một lượt **1.296 KiB**. |
| Tra cứu | Offset 64-bit theo `(layer, expert_id)`. Mỗi mục cho offset expert và độ dài khối. Tệp đi kèm hash và revision model. Loader kiểm kích thước, version, phạm vi và độ căn chỉnh khi mở. |
| Trọng số ngoài routed expert | Dùng độ chính xác gốc của checkpoint trong phép so đầu tiên. Nạp các tensor dùng thường xuyên vào cùng thiết bị thực thi. Giữ shared expert cùng lớp. Q8 cho trọng số dùng chung là thử nghiệm sau khi có kết quả chất lượng. |
| Kích cỡ ước tính | **40,50 GiB** cho 24.576 routed expert và **4,41 GiB** cho các tensor ngoài routed expert sau khi bỏ MTP. Tổng **44,91 GiB** trước chỉ mục. GGUF Q4_K_M chính thức dùng cho baseline khoảng **45,1 GiB**. Đó là hai gói và hai cách lượng tử khác nhau. |

Số 4,41 GiB lấy từ tổng 162.649.725.440 byte tensor trong checkpoint, trừ 3.300.942.848 byte tensor MTP ở shard cuối và 144 GiB routed expert gốc. Chuyển tệp theo dải tensor để không phải đưa checkpoint nguyên bản vào RAM. Khi giữ gói riêng cùng GGUF baseline, hai tệp cần khoảng 90 GiB. Nếu giữ thêm cả checkpoint gốc, tổng khoảng 241,5 GiB, chưa tính vùng tạm hoặc bản tải trùng. Tại lần kiểm tra này, ổ C: còn khoảng 1 GiB, nên việc lấy baseline toàn model cần phân vùng hoặc máy khác đủ chỗ. [Chỉ mục checkpoint](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/model.safetensors.index.json) · [Shard MTP](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/model-00041-of-00041.safetensors) · [GGUF chính thức](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF/blob/main/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf)

### Ví dụ trên máy 32 GB và RTX 4060

Giả sử tiến trình có **24 GiB RAM** khả dụng theo ngân sách do người dùng đặt. Ở cấu hình GPU thử nghiệm, 6 lớp đầu và embedding ở GPU. Phần này dùng khoảng **6,07 GiB VRAM** cho trọng số và trạng thái ở context 4K, trước vùng tạm và driver. Thử các cấu hình 0, 4 và 6 lớp. Planner chỉ chọn số lớp khi ngân sách bộ nhớ GPU thực tế đủ.

| Khoản trên CPU sau khi giao 6 lớp cho GPU | Ngân sách |
|---|---:|
| Trọng số thường trú và trạng thái 42 lớp | Khoảng 3,56 GiB |
| Dự phòng cho runtime, scratch, staging và bảng cache | 2,00 GiB |
| Phần còn lại cho cache expert | Khoảng 18,44 GiB |
| Nếu giữ khối đầu của mọi expert CPU | 8,86 GiB cố định, khoảng 9,58 GiB còn lại cho ba khối cuối của các expert hay dùng |
| Toàn bộ expert của 42 lớp CPU | 35,44 GiB. Phần ngoài cache nằm trên SSD. |

Nếu cả 10 expert của mỗi lớp đều thiếu dữ liệu, 42 lớp yêu cầu **708,75 MiB/token** với cache nguyên expert, hoặc **531,56 MiB/token** với khối đầu thường trú. Đây là hai mức đọc trọng số routed expert khi mọi lượt đều trượt cache. Tốc độ thực tế còn phụ thuộc tỷ lệ cache hit, cách đọc SSD và khả năng tính chồng với I/O.

## 3. Hai chính sách cache cần so

[Định lý ngân sách cache MoE](DINH_LY_CACHE_MOE.md) cho planner tính lượng RAM tối thiểu để bảo đảm một giới hạn đọc SSD trong trường hợp xấu nhất.

| Chính sách | Cách xử lý một expert vừa được chọn |
|---|---|
| **LRU nguyên expert** | Khi thiếu, đọc 4 khối vào cùng một nhóm slot và lưu theo LRU. Là chính sách mặc định. |
| **Giữ sẵn khối đầu** | Khi mở phiên, nạp khối 0 của mỗi expert CPU vào vùng thường trú. Cache LRU chỉ chứa nhóm khối 1–3. Khi thiếu nhóm này, gửi yêu cầu đọc và tính khối 0 trước. |

Cả hai chính sách dùng **cùng gói, ngân sách byte, giới hạn I/O và thứ tự tính**. Để phân biệt lợi ích do bố trí dữ liệu với lợi ích do chồng I/O, chạy thêm chính sách giữ khối đầu với chế độ chờ đọc xong rồi mới tính. Chọn chính sách khi mở phiên. Nạp trước 8,86 GiB có thể làm khởi động chậm, nên tính riêng vào thời gian mở model. Đo cả lần chạy khi model đã nạp và lúc mở mới.

I/O prototype dùng `pread` vào vùng cấp trước và hàng đợi giới hạn. Một nhóm khối đi qua `trống → đang đọc → sẵn sàng`. Các lượt cùng khóa dùng chung yêu cầu đang đọc. Worker giữ slot đến khi tính xong. Khi hết slot, xử lý các expert lần lượt theo đợt để mỗi đợt luôn có ít nhất một lượt đọc tiến được. Nếu đọc hỏng hoặc thiếu, báo layer, expert và offset, đánh thức các bên đang chờ và dừng phiên tại token trước đó. Kiểm tra `O_DIRECT` trên đúng filesystem ở vòng đo tiếp theo, đồng thời tính page cache vào trần RAM khi dùng đường buffered. [Căn chỉnh I/O trên Linux](https://man7.org/linux/man-pages/man2/open.2.html) · [Giới hạn cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html)

## 4. Lộ trình và điều kiện chuyển mốc

| Mốc | Công việc | Bàn giao hoặc điều kiện kết thúc |
|---|---|---|
| **0. Lấy baseline và trace thật** | Trên máy đích hoặc máy benchmark xác định rõ, cố định revision llama.cpp và GGUF, thử `mmap`, số lớp GPU và tùy chọn đặt expert trên CPU. Ghi `token, layer, expert_id` theo đúng thứ tự decode cho tiếng Việt, phân tích code và phiên đổi chủ đề. Giữ một nhóm prompt riêng để đánh giá. | Có baseline tốt nhất đã thử và trace đủ để chạy lại. Nếu dùng máy khác, ghi rõ CPU, RAM, GPU, SSD và giữ hai chính sách chạy trên cùng máy. |
| **1. Replay cache và đo đọc SSD** | Dùng trace cố định để mô phỏng LRU nguyên expert và giữ khối đầu. Sau đó phát lại các lượt đọc với kích thước 1.728 KiB và 1.296 KiB trên NVMe thật, có chọn trạng thái cache. Mở rộng [probe SSD hiện có](../bench/bench_expert_io.py) để đổi cỡ khối và số lượt đọc. | Có byte thật đọc/token, p95 thời gian chờ SSD và chi phí nạp đầu phiên. Thử cả 48 lớp CPU và 42 lớp CPU mô phỏng chia GPU. Chỉ ưu tiên cache chia khối nếu trace thật và phép đo I/O cho thấy lợi ích. |
| **2. Kiểm chứng kernel chia expert** | Dùng expert thật để kiểm tra converter và kết quả số. Benchmark CPU scalar và AVX2. Đo cùng trace ở ba cấu hình LRU, có chia khối nhưng chưa chồng I/O, và có chia khối kèm chồng I/O. | Với cùng phép tính và thứ tự cộng, đổi chính sách cache cho logits giống nhau từng bit trên cùng backend. So phép tính chia khối với expert nguyên qua sai số số học. Xác nhận cả trường hợp thiếu slot, đọc lỗi và đọc xong đảo thứ tự. |
| **3. Chạy 80B toàn phần trên Linux** | Tái sử dụng loader, KV, Q4 GEMV, CLI và các phép toán phù hợp từ nhánh 0.6B/30B khi đã triển khai. Bổ sung DeltaNet, gated attention và shared expert cùng bộ trạng thái theo lớp. Chạy scalar trên fixture cấu hình nhỏ trước, rồi dùng AVX2 và gói 80B trên SSD cho bản demo. | 80B sinh 128 token trong context 4K, đúng trạng thái khi nhập prompt theo cụm và từng token, nằm trong trần RAM, không phát sinh swap trong bài đo. Cài bằng tài khoản thường và chạy từ CLI Linux độc lập. |
| **4. Thêm GPU và nghiệm thu** | Nạp một nhóm lớp đầu vào Vulkan, giữ trạng thái ở thiết bị sở hữu lớp. So CPU-only, 4 và 6 lớp GPU. Chạy lại cả baseline llama.cpp và hai chính sách native trên cùng máy. | Công bố cấu hình thắng trên từng workload. Đưa cache chia khối thành lựa chọn mặc định cho workload đổi chủ đề nếu vượt điều kiện dưới đây. |

**Điều kiện hiệu năng đề xuất.** Trên tập prompt đổi chủ đề chưa dùng để tinh chỉnh, cache chia khối phải giảm **ít nhất 15% độ trễ p95 giữa các token** trong cửa sổ 32 token sau chuyển chủ đề so với LRU nguyên expert. Tốc độ decode trung bình trên tập prompt ổn định được phép giảm tối đa **5%**. Chi phí nạp ban đầu phải được báo riêng. Đây là ngưỡng quyết định có nên giữ tính năng, chưa phải dự báo tốc độ. Để đánh giá cả runtime, báo thêm mức chênh với llama.cpp đã được tinh chỉnh. [Tùy chọn llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md)

Đo tối thiểu 5 lần cho mỗi cấu hình. Cố định context, prompt, số token sinh, trần bộ nhớ, i5-13400F, RTX 4060 và ổ NVMe. Đảo thứ tự chạy. Ghi riêng phiên vừa mở và phiên đã warm-up, TTFT, tok/s, p95, MiB SSD/token, thời gian CPU thực sự bị chặn vì I/O, VRAM/RAM đỉnh và swap. Khi đổi chủ đề, nối một lượt hỏi mới vào cùng phiên. Ghi TTFT của lượt mới riêng với độ trễ giữa các token sau đó. Khi replay, dùng cùng chuỗi token để router đi cùng đường. Khi so native với GGUF của llama.cpp, ghi loại lượng tử và đo chất lượng trên cùng bộ câu hỏi vì hai gói lưu trọng số khác nhau.

## 5. Số đo hiện có và việc làm đầu tiên

| Đã quan sát | Điều cần xác nhận |
|---|---|
| Một expert thật của Qwen3-Next 80B ở Q4, chạy trên 16 vector đầu vào tổng hợp, có sai số tuyệt đối lớn nhất khoảng **1,2 × 10⁻⁷** giữa đường nguyên khối và bốn phần cộng lại. | Mốc 2 cần lặp trên nhiều lớp, nhiều expert và đầu vào ghi từ model. Dùng cùng thứ tự tính để kiểm tra hai chính sách cache. |
| Với một trace giả lập đổi nhóm expert, lượng đọc trung bình trong 10 token ngay sau đổi nhóm giảm từ **390 xuống 368 MiB/token**. Trung bình cả chuỗi sau warm-up tăng từ **78 lên 106 MiB/token**. | Mốc 0 cung cấp trace thật để biết hiện tượng đổi nhóm có lặp lại khi chuyển từ tiếng Việt sang code hay không. |
| Trên máy Windows i5-12400, lượt thử giảm từ 709 xuống 532 MiB chưa giảm thời gian đọc trung vị qua ba lần chạy. | Mốc 1 đo lại trên ổ đích dưới Linux. Kết quả replay sẽ quyết định triển khai phần cache nào trước. |

Bắt đầu ở **Mốc 0 và Mốc 1**. Hai mốc này chỉ cần chương trình tham chiếu, trace và phép đo SSD. Chúng kiểm tra giá trị của ý tưởng trước phần công việc lớn nhất là hoàn thiện forward pass Qwen3-Next và backend GPU.

## 6. Kiến trúc đề xuất cho bản tối ưu

**Một lõi C17, hai chế độ sinh.** Chế độ một token dùng LRU nguyên expert và là đường tham chiếu. Chế độ MTP chạy cùng trọng số target và cùng router, nhưng cho phép xử lý nhiều vị trí cùng lượt. GPU tùy chọn giữ một nhóm lớp đầu. CPU giữ và tính các lớp còn lại. NVMe chứa gói expert có chỉ mục, RAM giữ trọng số dùng chung, cache và vùng đọc tạm. Chính sách giữ sẵn ¼ mỗi expert là tùy chọn để benchmark. Đầu MTP lấy từ cùng revision và đóng thành gói phụ riêng. Dung lượng 44,91 GiB ở mục 2 là của gói target.

```mermaid
flowchart LR
    MSG["Prompt và trạng thái đã xác nhận"] --> DRAFT["MTP tạo chuỗi token nháp"]
    DRAFT --> ATTN["Attention hoặc DeltaNet theo thứ tự nhân quả"]
    ATTN --> GATE["Router chạy cho từng token"]
    GATE --> LIMIT["Giữ tiền tố vừa ngân sách I/O"]
    RAM["Cache expert trong RAM"] --> LIMIT
    LIMIT --> LOAD["Đọc mỗi khối thiếu một lần"]
    SSD["Gói Q4 trên NVMe"] --> LOAD
    LOAD --> EXP["Tính đủ expert cho tiền tố còn lại"]
    EXP -->|"Lớp tiếp theo"| ATTN
    EXP -->|"Lớp cuối"| ACCEPT["Target chấp nhận tiền tố"]
    ACCEPT --> COMMIT["Xác nhận KV và trạng thái DeltaNet"]
    COMMIT --> OUT["Xuất token và bắt đầu lượt mới"]
```

### Xử lý một lượt xác minh

1. Bắt đầu với một **token bắt buộc** và tối đa bốn token nháp trong phép thử đầu. Token bắt buộc đã được xuất ở lượt trước, và forward của token đó chưa được ghi vào trạng thái target.
2. Ở mỗi lớp, chạy attention hoặc DeltaNet theo quan hệ nhân quả rồi lấy danh sách expert thật từ router của từng vị trí. Trừ các khối sẵn trong cache. Hợp các khối còn thiếu để nhiều token cùng dùng một lần đọc. Các phép chiếu dùng chung cũng chạy trên nhiều hàng để có cơ hội đọc mỗi lát trọng số một lần.
3. Với từng độ dài tiền tố, tính tổng dung lượng khối thiếu phát sinh ngoài các khối token bắt buộc đã cần. Giữ tiền tố dài nhất vừa phần ngân sách I/O nháp còn lại của lượt. Giảm độ rộng trước khi gửi lệnh đọc. Tiền tố có thể ngắn dần qua các lớp. Token bắt buộc luôn đi tiếp. Ngân sách này chặn số byte yêu cầu thêm cho nháp. Độ trễ thiết bị, lượng đọc bù và chi phí bắt buộc được đo riêng.
4. Sau lớp cuối, so token nháp với lựa chọn greedy của target theo thứ tự. Xác nhận trạng thái của token bắt buộc và phần nháp được chấp nhận. Nếu có token sửa sai hoặc token thưởng do target vừa sinh, token đó trở thành đầu vào bắt buộc của lượt sau. Nếu gặp EOS, kết thúc phiên.

**Trạng thái và cache.** Full attention giữ KV tạm đến cuối lượt rồi cập nhật chiều dài đã xác nhận. DeltaNet giữ một snapshot trước lượt và nhật ký cập nhật sau phép chiếu, kèm đầu vào hoặc lịch sử convolution cần thiết. Khi bị loại phần đuôi, chỉ phát lại các cập nhật đã chấp nhận bằng cùng thứ tự FP32 từ nhật ký. So chuỗi token greedy với đường từng token và kiểm tra trạng thái ở mọi vị trí có thể cắt. Vùng I/O tạm cho các khối chỉ cần bởi token nháp và toàn bộ bộ nhớ dành cho MTP đều nằm trong cùng trần bộ nhớ của phép so. Ở lượt đo đầu, giữ cùng chính sách LRU giữa MTP cố định và MTP có bộ cắt. Chỉ thử trì hoãn cập nhật LRU đến lúc chấp nhận nếu log cho thấy phần nháp đẩy expert quan trọng khỏi cache. [Mã DeltaNet của Qwen3-Next](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L471-L504) · [ReplaySSM](https://arxiv.org/abs/2610.13778)

### Thứ tự kiểm chứng

1. Hoàn thành đường 80B một token, kiểm số học và lấy baseline Linux. Song song, đo cache nguyên expert và cache chia khối theo mục 4 để chọn chính sách RAM.
2. Thêm MTP độ dài cố định trên cùng lõi. Đo lượt đọc trọng số, lượng SSD thực đọc và độ trễ khôi phục. Xác nhận chuỗi greedy khớp đường một token trước khi thử bộ cắt ở từng lớp.
3. Thêm cắt theo ngân sách I/O tại router. So với MTP cố định bằng cùng prompt và cùng gói. Đo token/s, số MiB đọc thực trên mỗi token được xuất, tỷ lệ nháp được chấp nhận và p95 khoảng chờ giữa các đợt xuất. Báo riêng TTFT. So thêm với llama.cpp và Janas trên cùng máy. Nếu bản cắt làm giảm số byte mà tăng khoảng chờ giữa các đợt, giữ lựa chọn MTP cố định cho workload đó.

Janas đã dùng MTP để chia sẻ lượt đọc expert. HybridSpec đã dùng thông tin router ở lớp đầu để chỉnh độ rộng xác minh. Điểm cần kiểm chứng ở đây là cắt tiền tố tại **từng lớp** bằng tập khối expert còn thiếu thực tế phía NVMe, trong khi router của các token giữ lại vẫn chạy nguyên vẹn. [Cách Janas xác minh bản nháp](https://github.com/prabanta-dev/janas/blob/main/docs/how-it-works.md#drafts) · [HybridSpec](https://arxiv.org/html/2611.04055v1#S3.SS2)
