# Prefill GPU theo lô trên Qwen4-35B-A3B

Mục tiêu là giảm thời gian xử lý prompt trên RTX 4060 8 GiB. Lệnh `bench` dành token cuối để tính logits đầu tiên. Prompt 4.000 ID vì vậy có 3.999 token ở dòng `prefill`. Thời gian này không gồm nạp model và cần đọc riêng với tốc độ `generate`.

## Cách chọn đường chạy

`LLMK_GPU_DENSE_STAGE` chọn mức tích lũy. Bản mặc định dùng mức 7 trên Windows với `--gpu`. Các lớp không khớp kích thước hoặc kiểu trọng số có thể quay về đường cũ trước khi cập nhật state.

| Mức | Phần thay đổi |
|---:|---|
| 0 | Đường tính Step B để so A/B |
| 1 | QKVZ qua MMA, g/beta tính trên host và tải một lần, combine dùng lại `hcb_comb`. SSM output vẫn GEMV |
| 2 | SSM output qua MMA |
| 3 | Beta/alpha qua GEMM Q4/Q6, convolution và L2 theo lô |
| 4 | Giữ state FP32 qua nhiều token trong thanh ghi. Một warp phụ trách một kênh V, cùng thứ tự cộng với `gdn2` |
| 5 | QKV và output attention qua MMA, chuẩn hóa và RoPE theo lô. Indexer tính K một lần, Q cho phần sparse. Split-K đọc trực tiếp KV FP32 theo danh sách vị trí |
| 6 | Shared expert dùng `mma_gu` và phép nhân down ghi liên tiếp |
| 7 | MoE lấy activation trực tiếp từ GPU. Chỉ đọc hàng cần thiết khi chạy CPU. Dùng chung mốc đồng bộ copy cho các expert được giữ trong lớp |

Đợt dọn cờ 3 (21/12/2026, `docs/DON_CO_LLMK.md`) chỉ giữ mức 0 và 7; giá trị khác 0 chạy mức 7. Bảng trên giữ lại để biết mỗi bước thêm gì.

`LLMK_GPU_DENSE_WINDOW=512` chia riêng phần tính DeltaNet, vẫn giải lượng tử mỗi ma trận một lần mỗi lớp. Dùng chung vùng nhớ tạm 64 MiB cho trọng số FP16 và 104 KiB mỗi hàng cho activation, tổng 116 MiB với 512 hàng. Khi cấp phát thất bại do thiếu VRAM, giảm cửa sổ đến 64 rồi quay về đường cũ. Attention dùng tối đa 256 hàng trong vùng nhớ này. Bộ đệm được giải phóng trước khi làm nóng cache expert cho decode.

Kernel chiếu dense dùng ô 64×64. Biến thể warp rộng `LLMK_GPU_DENSE_TILE=16x64` đã bỏ ở Đợt dọn cờ 3 (21/12/2026, `docs/DON_CO_LLMK.md`). Kernel có đầu vào FP16, tích lũy FP32 và chỉ ghi các hàng hợp lệ. Chạy `python crates/llmk-decoder/src/gpu/gen_dense.py` để sinh lại `prefill.ptx`. Hai tệp `delta.ptx` và `attention_rows.ptx` được viết riêng, cùng nạp vào module PTX của driver.

## Phạm vi đã triển khai

C1–C4, D1–D3 được ghép vào cùng đường prefill để dễ so từng mức bằng biến môi trường. C1 dùng luôn combine theo lô của Step A. C3 giữ phép phi tuyến của beta/g trên host. C4 dùng 1.024 CTA, mỗi CTA bốn warp xử lý bốn kênh V. Chưa so riêng hai lưới 32 và 256 CTA. D3 đọc thẳng KV theo vị trí sparse, còn đọc K/V riêng cho mỗi query head. Chọn top-k chạy song song trên CPU.

Phần E dùng hai biến thể MMA qua thanh ghi cho projection và dùng MMA cho shared expert. PLE giữ nguyên. Phần F tận dụng stream copy hiện có, giảm số lần đồng bộ và số byte phải đọc về host. Chưa triển khai tiling qua shared memory, cặp buffer luân phiên cho trọng số expert đã giải lượng tử hay CUDA Graphs.

## Bất biến

- GDN lấy Q/K theo `head % n_qk`. Giữ nguyên sigmoid(z) của `gdn2`. Giữ nguyên sigmoid và softplus của Rust cho beta và g. GPU lấy exp của g như cũ.
- Convolution đọc hàng QKV thô và ghi QK/V tách biệt. Chỉ cập nhật ba hàng lịch sử sau khi toàn bộ cửa sổ đã đọc xong, kể cả đuôi một hoặc hai token.
- Với vị trí p tính từ 0, indexer chỉ xét `floor((p+1)/compress)` block đầy đủ. `select_blocks` giữ nguyên thứ tự xử lý điểm hòa và phần đuôi. Cả QK và PV dùng cùng danh sách, giới hạn đến p.
- Các kernel expert routed vẫn cập nhật `gbuf` nối tiếp trên một stream. Chỉ dùng mốc copy chung khi slot còn được giữ. Không thay đổi kernel decode.
- Các phép chiếu FP16 có thể thay đổi logits, lựa chọn expert và chuỗi sinh. Không suy ra độ chính xác trên prompt khác từ một hash.

## Kiểm tra

```powershell
cargo build --release
cargo fmt --check
cargo clippy --workspace --all-targets --release -- -D warnings
cargo test --workspace --release
pwsh -File ref/prefill_check.ps1 -Model $model -Ids $ids -DenseStage 7
```

Script chạy tuần tự từng token, mức 0 và hai lượt mức được chọn. Script so ID sinh thực tế, kiểm tra giá trị hữu hạn, top-1, max |Δlogit| và KL đến bước đầu tiên tách chuỗi. Ngưỡng mặc định cho KL tối đa là 0,0005. Kiểm tra trùng từng byte chỉ áp dụng cho hai lượt cùng cấu hình. Có thể thêm `-ExpertCap 2048` để giới hạn cache trong cả bốn lượt. Dùng cùng mức giới hạn khi đo hai bản.

Bật `LLMK_PROFILE=1` để kiểm tra `dense_delta`, `dense_attn`, `dense_window`, `gpu_resident` và `prefill_last_residual`. Mã residual chỉ phản ánh vector residual cuối prefill, không bao phủ toàn bộ KV và state. Khi đo tốc độ, tắt cả `LLMK_PROFILE` và `LLMK_GPU_KERNEL_PROFILE`.

## Số đo ngày 13/12/2026

RTX 4060 8 GiB, Windows, Qwen4-35B-A3B-Q4_K_M, `--ctx 4352 --ram 24GiB --gpu`. Mỗi lượt dùng một tiến trình mới. Các số đo dưới đây dùng cùng bộ ID cho mỗi độ dài. Một prompt không đại diện cho mọi phân bố expert hoặc mọi độ dài context.

| Prompt | Step B | Mức 7 | Kiểm tra |
|---|---:|---:|---|
| 400 ID | 6,46 s (61,80 tok/s) | 4,22 s (94,49 tok/s) | 256 token sinh ở 42,73 tok/s. Hash 656 ID trùng mốc `BB-48-08-02-5A-F8` |
| 2.000 ID | 17,87 s (111,87 tok/s) | 7,47 s (267,48 tok/s) | 8/8 top-1 trùng, KL tối đa 0,0011 |
| 4.000 ID | 40,24 s (99,37 tok/s) | 12,67 s (315,74 tok/s) | Trung vị riêng của mỗi cấu hình trong ba cặp dưới đây |

### Ba cặp 4K

Mỗi cặp chạy mức 7 rồi mức 0 với 8 token sinh, không bật profiler. Số đo trước khi thêm thống kê cache và cho phép cache tăng lại sau khi giải phóng vùng nhớ tạm. Tải nền và dung lượng bộ nhớ trống thay đổi rõ rệt, đặc biệt ở cặp đầu. Giữ cả ba cặp trong bảng.

| Cặp | Mức 0 (tok/s) | Mức 7 (tok/s) | Tỷ lệ | KL tối đa so với mức 0 |
|---|---:|---:|---:|---:|
| 1 | 66,47 | 172,39 | 2,59× | 0,00103 |
| 2 | 116,61 | 315,74 | 2,71× | 0,000730 |
| 3 | 99,37 | 322,62 | 3,25× | 0,000747 |

Cả ba cặp trùng 8 ID sinh. Trung vị tỷ lệ theo từng cặp là 2,71×. Hai lượt nhanh vượt mục tiêu 200 tok/s. Lượt chậm nhất ở dưới mốc này. Số đo riêng từng bước trong quá trình phát triển lần lượt là 27,93 s cho C1, 25,59 s cho C2, 24,14 s cho C4 và 15,95 s sau khi đưa attention lên GPU theo lô. Các lượt này dùng chế độ profile khác nhau, nên chỉ dùng để xem tiến độ.

### Độ chính xác và khả năng lặp lại

Hai lượt 4K bật `LLMK_PROFILE=1` chạy đủ 30 lớp DeltaNet và 10 lớp attention theo lô, mất 13,16 và 12,09 s. Cả hai có residual cuối `ab9b33710bf4699b` và trùng từng byte trên 8 hàng logits, không có NaN/Inf. So với bản Step B lưu riêng chạy từng token, top-1 trùng 8/8, max |Δlogit| 2,79658, KL tối đa 0,000779. So với Step B chạy theo lô, các giá trị tương ứng là 8/8, 2,59387 và 0,000686. Riêng Step B theo lô so với từng token có KL tối đa 0,000866.

**Chưa đạt ổn định ngưỡng KL 0,0005.** Các lượt A/B trước đó có trường hợp cùng ID nhưng logits khác byte ở cả hai mức. Số expert vừa VRAM có thể thay đổi giữa các tiến trình. Expert trượt khi decode có thể chạy trên CPU, nên sai lệch trên logits sinh gồm cả ảnh hưởng sau prefill. Chỉ nhìn mã residual cuối chưa đủ để quy nguyên nhân.

Bài `gpu_matches_cpu` với `LLMK_ACT_F32=1` trên model thật trùng top-1 44/44 và max |Δlogit| 0,00018. Bài này kiểm tra đường chạy từng token. Các test GPU riêng đối chiếu cả hai tile MMA, lịch sử convolution, state và output GDN qua các cửa sổ 17, 1, 2, 5 hàng, cùng giới hạn nhân quả của attention sparse.

### Cùng giới hạn 1.792 expert

Chạy `pwsh -File ref/prefill_check.ps1 -Ids $ids -ExpertCap 1792` trên 4.000 ID. Đường từng token mất 115,60 s, mức 0 mất 32,83 s, hai lượt mức 7 mất 19,68 và 14,41 s. Hai lượt mức 7 trùng từng byte. So với mức 0, max |Δlogit| là 2,54993 và KL tối đa 0,000380. So với từng token, max |Δlogit| là 3,04418 và KL tối đa **0,00209**. Cả hai phép so đều trùng 8/8 top-1 và ID sinh. Script trả mã 1 do vượt ngưỡng KL so với từng token. Giới hạn cache không giải quyết được sai lệch này. Không thay đổi ngưỡng kiểm tra hoặc áp dụng mức giới hạn này làm mặc định.

### Kiểm tra bản release cuối

Sau khi bổ sung xử lý lỗi sao chép bảng RoPE và test HC, chạy lại bản release không bật profiler và không giới hạn cache. Prefill mất **13,17 s (303,68 tok/s)**. Cả 8 ID sinh vẫn trùng. So với lượt chạy từng token đã lưu, max |Δlogit| 3,46053 và KL tối đa 0,000720. So với Step B đã lưu, max |Δlogit| 3,86850 và KL tối đa 0,000834. Logits khác byte so với cặp bật profile.

`cargo test --workspace --release` có 150 test đạt, 5 test mặc định bỏ qua. Test HC combine theo lô đối chiếu từng bit với đường từng hàng đã đạt. `cargo fmt --check` và Clippy ở cả debug lẫn release đều đạt.
