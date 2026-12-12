# Ý tưởng: Kernel chuyên dụng cho LLM

> **Lưu trữ / Archived.** Đây là ghi chú ý tưởng ban đầu (Qwen3, assembly/C), không mô tả mã hiện tại. Mã hiện tại là runtime Rust cho Qwen4-35B-A3B (CPU + CUDA trên Windows); xem [README](../README.md), [CONG_THUC_TOKEN_GPU.md](CONG_THUC_TOKEN_GPU.md) và [KE_HOACH_KERNEL_RUST.md](KE_HOACH_KERNEL_RUST.md). Giữ lại làm lịch sử thiết kế.

> Lấy cảm hứng từ dự án [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm). Dự án này chạy Qwen3-0.6B bằng 100% assembly x86-64, có cả một hệ điều hành bare-metal tự boot được.

---

## 1. Nguyên tắc nền tảng

Khi sinh token (decode) trên CPU, mỗi token phải đọc toàn bộ trọng số từ RAM. Vì vậy:

> **tốc độ ≈ băng thông RAM ÷ số byte trọng số phải đọc cho mỗi token**


**Ví dụ:** RAM DDR5 hai kênh có băng thông khoảng 80 GB/s. Model 7B lượng tử Q4 nặng khoảng 4 GB, nên tốc độ tối đa chỉ khoảng **20 tok/s**, dù code có viết bằng assembly hay không.

Một kernel chuyên cho LLM chỉ đáng làm nếu nó thực sự làm được ít nhất một trong ba việc:

1. **Giảm số byte phải đọc** cho mỗi token.
2. **Khai thác hết băng thông** phần cứng đang có.
3. **Biến bài toán bị nghẽn bộ nhớ thành bài toán bị nghẽn tính toán.** CPU thường dư sức tính nhưng thiếu băng thông.

Các ý tưởng dưới đây đều bám theo ba hướng đó.

---

## 2. Các ý tưởng

### Ý tưởng 1: Chạy model MoE lớn bằng cách lấy expert từ SSD ⭐ (đáng làm nhất)

Đây là cách thực tế duy nhất để chạy **model lớn trên máy yếu**.

- Model MoE như **Qwen3-30B-A3B** có 30 tỷ tham số, nhưng mỗi token chỉ dùng khoảng **3 tỷ**. Ở Q4, mỗi token chỉ cần đọc khoảng 1,5–2 GB.
- Kernel tự quản lý ba tầng bộ nhớ, mỗi tầng lưu một phần khác nhau:

  | Tầng | Nội dung |
  | --- | --- |
  | RAM | Attention và các expert hay dùng (dạng LRU hoặc LFU cache) |
  | NVMe | Toàn bộ các expert còn lại |
  | Driver NVMe tự viết | Đọc thẳng vào RAM bằng DMA, không qua page cache, không copy thừa |

- **Đoán trước expert:** dùng router của layer N để đoán expert cần cho layer N+1 và tải trước trong lúc đang tính.
- **Vì sao nên làm bare-metal:** kernel kiểm soát toàn bộ hàng đợi NVMe và bố trí bộ nhớ, không bị Linux chen vào.

> ⚠️ **Cần thực tế:** NVMe chỉ đạt khoảng 7–14 GB/s, còn RAM trên 50 GB/s. Cách này chỉ hiệu quả khi tỷ lệ trúng cache expert cao.

### Ý tưởng 2: Kernel nhận biết NUMA cho máy nhiều socket

- Trên EPYC hoặc Xeon có 2 socket, mỗi socket có RAM riêng, gọi là một node NUMA. Đọc RAM của node mình nhanh hơn đọc của node bên kia. llama.cpp thường chạy kém trên các máy này do đọc chéo giữa hai node.
- Kernel chia trọng số theo hàng ma trận, mỗi node giữ phần của mình trong RAM cục bộ, mỗi core chỉ đọc RAM gần nó. Về lý thuyết, băng thông có thể gần gấp đôi.
- Dùng **page 1 GB** để gần như không còn trượt TLB, và phân bố trọng số đều trên các kênh nhớ.

### Ý tưởng 3: Speculative decoding chạy sẵn trong kernel

- Model nhỏ (ví dụ Qwen3-0.6B) đoán trước khoảng 4–8 token. Model lớn kiểm tra tất cả cùng lúc trong **một lượt**.
- Khi đó phép nhân ma trận với vector (**GEMV**, nghẽn băng thông) chuyển thành nhân ma trận với ma trận (**GEMM**, nghẽn tính toán). CPU vốn dư sức tính, nên tốc độ thực tế có thể tăng khoảng **2–3 lần**.
- Kernel có thể dành riêng vài core cho model nhỏ, số core còn lại cho model lớn, chạy song song kiểu pipeline.

### Ý tưởng 4: Giảm bit để giảm băng thông

- Dùng **Q4_K, Q3**, hoặc **ternary kiểu BitNet b1.58** (khoảng 1,6 bit/trọng số). Cùng băng thông RAM nhưng chở được nhiều tham số hơn khoảng 5 lần so với Q8.
- Kernel dùng **bảng tra (lookup table)** thay cho phép nhân, theo kiểu T-MAC. Rất hợp với SIMD viết tay.
- Lượng tử luôn cả **KV-cache** (Q8 hoặc Q4) để chạy được ngữ cảnh dài.

### Ý tưởng 5: Thiết bị LLM chạy unikernel (dạng sản phẩm)

- Boot thẳng vào LLM. Có driver mạng `virtio-net` và một TCP stack tối giản, cung cấp **API tương thích OpenAI** (`/v1/chat/completions`).
- **Nhiều người dùng cùng lúc:**
  - **Continuous batching** và **paged KV-cache** (giống PagedAttention của vLLM), dùng trực tiếp bảng trang phần cứng (page table) để quản lý KV-cache. Đây là chỗ một kernel làm tốt hơn hẳn chương trình chạy ở user space.
  - Batching cũng biến GEMV thành GEMM, cùng lợi ích như ý tưởng 3.
- **Ưu điểm vận hành:** bề mặt tấn công cực nhỏ, khởi động dưới 100 ms, hợp cho edge hoặc máy ảo trên cloud.
- **Tăng tốc phần cứng:** dùng **AMX** trên Xeon Sapphire Rapids trở lên và **AVX-512 VNNI** để tăng tốc xử lý prompt (prefill).

---

## 3. Lời khuyên về cách làm

1. **Đừng viết 100% bằng assembly.** Phần kernel (driver, bộ nhớ, lập lịch) nên viết bằng Rust, Zig hoặc C freestanding. Chỉ viết assembly hoặc intrinsics cho vài kernel tính toán chính (GEMV/GEMM, dequant, attention). Repo `llm.asm` viết toàn bộ bằng asm là để trình diễn, không phải để bảo trì lâu dài.
2. **Đo trên Linux trước.** Nhiều lợi ích có thể đạt được ngay trên Linux:
   - `isolcpus` để dành riêng core cho LLM,
   - hugepages 1 GB,
   - `numactl` để điều khiển NUMA,
   - `io_uring` + `O_DIRECT` để đọc SSD không qua page cache.

   Phần lợi ích còn lại mới là lý do để viết kernel riêng.

---

## 4. Lộ trình MVP gợi ý

Fork `llm.asm`, sau đó lần lượt:

| Bước | Việc cần làm | Kết quả |
| --- | --- | --- |
| 1 | Thêm hỗ trợ kiến trúc **MoE** (router, top-k experts) | Chạy được Qwen3-30B-A3B khi model nằm vừa RAM |
| 2 | Viết **driver NVMe** tối giản (admin queue + 1 I/O queue, DMA) | Đọc trọng số thẳng từ SSD |
| 3 | Thêm **expert cache** (LRU/LFU) + tải trước theo router | Giảm số lần đọc SSD |
| 4 | Benchmark trên máy **16 GB RAM** | Chạy Qwen3-30B-A3B trên máy nhỏ, mục tiêu llama.cpp hiện chưa làm tốt |
| 5 (tuỳ chọn) | Speculative decoding với Qwen3-0.6B làm model nháp | Tăng tốc độ decode khoảng 2–3 lần |
