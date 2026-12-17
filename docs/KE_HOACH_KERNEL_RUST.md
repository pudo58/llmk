# Plan code kernel suy luận bằng Rust

Kernel là một runtime Linux/Windows x86-64, viết bằng Rust, tự chạy forward Qwen4-35B-A3B. Máy nghiệm thu là cấu hình bình thường: khoảng 16–32 GB RAM, GPU rời 8 GB là tùy chọn. Bản Q4_K_M nặng khoảng 36 GB trên đĩa, trong đó khoảng 21,9 GB là phần resident và khoảng 14 GB là bảng n-gram. Bảng n-gram ở trên SSD. Mỗi token chỉ tra 16 hàng. Expert chỉ bị đưa ra SSD khi ngân sách RAM không chứa hết phần resident.

llama.cpp là thước đo bên ngoài. Runtime không liên kết llama.cpp, candle hay burn.

## 1. Quyết định đã chốt

| Việc | Quyết định |
|---|---|
| Ngôn ngữ | Rust stable, edition 2024. `unsafe` chỉ ở crate SIMD và crate đọc đĩa. |
| Hệ điều hành | CPU, GGUF, cache và graph model chạy được trên Windows và Linux. Đây là máy đang viết code. |
| File trọng số | Đọc GGUF có sẵn của Qwen4-35B-A3B. Mốc đầu không tạo định dạng pack riêng. |
| Model trong kernel | Text, greedy, một phiên, context nghiệm thu 4.096 token. Vision và MTP để sau. |
| Bộ nhớ | N-gram luôn đọc theo hàng từ file. Expert nạp hết nếu còn RAM. Hết RAM thì LRU nguyên expert. |
| Chuẩn số | Đường scalar FP32 là chuẩn. Đổi thứ tự I/O mà giữ thứ tự cộng thì logits từng bit giống nhau. |
| GPU, kernel tự boot, driver NVMe | Ngoài plan này. |

`bench/q4_gemv.c` giữ vai trò đo băng thông máy. Kernel nhân của model triển khai đúng kiểu lượng tử có trong file GGUF đã chọn, gồm Q4_K, Q5_0, Q8_0 và BF16. Khối Q4 18 byte trong file C đó là phép đo băng thông, không phải layout Q4_K của GGUF.

## 2. Bốn crate

```text
Cargo.toml                  workspace
crates/llmk-core/           GGUF, planner, I/O, cache expert, cache hàng n-gram
crates/llmk-cpu/            giải lượng tử và GEMV, scalar rồi AVX2
crates/llmk-decoder/          một bước decode và trạng thái phiên
crates/llmk-cli/            binary `llmk`
ref/                        Python sinh fixture, không nằm trong runtime
```

`llmk-decoder` gọi CPU qua trait `Gemv`. Graph lớp không chứa `unsafe`. Lỗi mang tên tensor hoặc `(layer, expert, offset)`.

Module trong `llmk-decoder` theo đúng thứ tự một token:

1. Tra embedding của token hiện tại.
2. Residual bốn nhánh, hidden 2.048. Trước mỗi khối, cổng trộn bốn nhánh thành một vector. Sau khối, mỗi nhánh cộng một bản đã nhân cổng của cùng đầu ra.
3. Mười nhóm lớp. Mỗi nhóm là ba lần (Gated DeltaNet rồi MoE) và một lần (Qwen Sparse Attention rồi MoE). Tổng 40 lớp MoE.
4. Ở lớp 2, tra 16 hàng n-gram từ token \(t\), \(t-1\), \(t-2\), rồi convolution ngắn và cổng vào bốn nhánh.
5. MoE: softmax FP32, đúng 8 expert trong 256, một shared expert, SwiGLU, cộng theo thứ tự top-k cố định.
6. Sau lớp cuối: norm, logits, argmax.

Công thức lấy từ file modeling Qwen4 của Transformers tại một commit ghim trong `ref/REVISION`. Khi file GGUF chưa có trên máy, mọi phép toán được kiểm trên config thu nhỏ cùng thứ tự phép toán. Số 40 lớp, 256 expert, top-8, hidden 2.048, FFN expert 512 và 10.000.000 hàng n-gram chỉ nằm trong fixture của config thật, đọc lại từ metadata GGUF khi mở model.

## 3. Bộ nhớ và I/O

`llmk plan` in từng khoản trước khi nạp trọng số.

| Khoản | Cách xử lý |
|---|---|
| Attention, DeltaNet, router, shared expert, norm, embedding, LM head | Resident. Thiếu chỗ thì dừng và in số byte thiếu. |
| Expert đã định tuyến | Nạp hết khi `resident + trạng thái + KV + đệm` còn nằm trong ngân sách. Hết chỗ thì cache LRU theo `(layer, expert)`. |
| `per_layer_token_embd` | Không nạp cả bảng. Cache LRU theo số hàng. Mỗi token cần 16 hàng. |
| KV của QSA và trạng thái DeltaNet | Cấp theo context lúc mở phiên. QSA giữ tối đa ngân sách 2.048 token đã chọn trên mỗi lớp sparse. |
| MTP, vision | Bỏ qua khi duyệt tensor. |

API cache:

- `with_expert(layer, id, f)` giữ slot đến khi `f` trả về. Hai lời gọi cùng khóa dùng chung một lần đọc.
- `gather_rows(ids, dst)` trả 16 hàng. Id hàng biết được ngay từ bộ ba token, nên lượt đọc n-gram gửi trước khi tính lớp 0.
- Slot đi qua `trống → đang đọc → sẵn sàng`. Đọc lỗi thì báo vị trí và dừng token. Cộng expert theo thứ tự id tăng dần trong top-8, không theo thứ tự SSD trả về.

Backend đọc là `read_at(offset, buf)`. Linux dùng `pread`. Windows dùng đọc không đệm cùng kiểu `bench/bench_expert_io.py`. Bật `O_DIRECT` hoặc `FILE_FLAG_NO_BUFFERING` khi đo, vì page cache giữ thêm một bản trọng số và làm hỏng trần RAM.

Công thức ngân sách worst-case trong `DINH_LY_CACHE_MOE.md` là một hàm thuần trong planner, có test đối chiếu các miền nhỏ đã vét. `llmk plan` in lượng đọc worst-case. Chính sách mặc định vẫn là LRU nguyên expert. Giữ sẵn khối đầu chỉ thành chế độ riêng sau khi replay trace thật thắng LRU.

## 4. Mốc code

Mỗi mốc xong khi test của mốc đó chạy bằng `cargo test` không cần file 36 GB, trừ các mốc ghi là cần model.

| Mốc | Code | Xong khi |
|---|---|---|
| 0. Khung | Workspace, `llmk probe` in AVX2/FMA/F16C/VNNI, RAM tiến trình đang dùng, GB/s một vòng đọc bộ đệm lớn, và MB/s đọc thẳng một file tạm. | Chạy được trên Windows của máy đang viết. |
| 1. GGUF | Đọc header, metadata, bảng tensor. Ghi một GGUF nhỏ trong test. Lệnh `llmk tensors` phân loại resident, expert, n-gram, MTP, vision. | Mở file nhỏ và từ chối tensor chồng lấn hoặc dtype lạ. Chưa cấp phát bảng n-gram. |
| 2. Planner | Tính placement từ kích thước tensor và một trần RAM. | Với số giả lập 21,9 GiB resident và 14 GiB n-gram, trần 24 GiB ra chế độ nạp expert. Trần 16 GiB ra LRU expert và in số byte resident còn thiếu nếu phần không-expert không vừa. |
| 3. Cache không trọng số | State machine expert và cache hàng n-gram, reader giả lập có thể trả chậm và đảo thứ tự. | Đủ một slot vẫn chạy hết top-8. Đọc trùng khóa chỉ thành một lần đọc. Kết quả cộng không phụ thuộc thứ tự trả. |
| 4. GEMV | Scalar cho BF16, Q8_0, Q5_0, Q4_K. Fixture sinh bởi `ref/`. | Sai số từng phần tử nằm trong ngưỡng đã ghi ở fixture. Sau đó AVX2 của Q4_K và Q8_0 đạt cùng ngưỡng, và in GB/s trên cùng máy với `q4_gemv`. |
| 5. MoE | Router top-8, SwiGLU, shared expert, nối với cache mốc 3 và `read_at` thật. | Logits của một MoE nhỏ giống bit giữa đường tất cả expert trong RAM và đường hai slot. |
| 6. Một nhóm lớp | Residual bốn nhánh, DeltaNet, QSA, tra n-gram, trên config thu nhỏ. | Khớp fixture Python trên một chuỗi teacher-forced, gồm trạng thái DeltaNet và chỉ số khối QSA đã chọn. |
| 7. Decode 35B | Nối 10 nhóm. `llmk run` nhận file id, sinh greedy. | Có file GGUF trên ổ đủ chỗ. Cùng id đầu vào, MTP tắt, 128 token khớp llama.cpp. `llmk plan` đã chạy trước và tiến trình nằm trong trần RAM. |
| 8. Tốc độ | GEMV theo hàng trên nhiều luồng. Đọc 16 hàng n-gram chồng với lớp 0. Đo tok/s, p95, byte SSD, RAM đỉnh. | Báo cáo cùng prompt với llama.cpp trên cùng máy. Chưa cần thắng ở mốc này. Cần chỉ ra thời gian đang nằm ở GEMV, ở expert miss, hay ở tra n-gram. |

Mốc 0 đến 6 không cần model 36 GB. Mốc 7 cần khoảng 40 GB trống trên một ổ khác ổ hệ thống.

## 5. Hợp đồng CLI

```bash
cargo build --release
llmk probe
llmk tensors --model D:\models\qwen4-35b-q4.gguf
llmk plan --model D:\models\qwen4-35b-q4.gguf --ram 24GiB
llmk run --model D:\models\qwen4-35b-q4.gguf --ids-file prompt.ids --ctx 4096 --max-new 128
llmk bench --model D:\models\qwen4-35b-q4.gguf --ids-file prompt.ids --ctx 4096 --max-new 128 --json
```

`run` tự gọi planner. Tokenizer và chat template chưa nằm trong binary. Đầu vào của các mốc này là token id.

## 6. Thứ tự viết trong ba mốc đầu

1. `cargo new` workspace và bốn crate rỗng, `llmk` in phiên bản.
2. `probe`: CPUID, một buffer lớn đọc lặp, file tạm đọc không đệm.
3. Parser GGUF đủ để dump tên tensor, shape, dtype, offset. Writer tối thiểu để test tự tạo file.
4. Hàm placement thuần, test bằng số 21,9 GiB và 14 GiB, chưa mở model thật.
5. Trait `Reader` và cache expert với reader giả.

Xong năm bước đó thì kiến trúc bộ nhớ đã chạy được trước khi có DeltaNet hay QSA.

## 7. Để sau mốc 8

MTP dùng đầu draft có sẵn trong repo GGUF, chỉ bật sau khi đường một token đã có tok/s. Vision cần `mmproj` và một encoder riêng. GPU chỉ xét khi trace thời gian của mốc 8 cho thấy GEMV resident là phần lớn thời gian và card còn VRAM sau khi đã chừa chỗ cho màn hình. Sửa định dạng file chỉ xét khi layout GGUF làm mỗi expert không đọc được bằng một khoảng offset liền.
