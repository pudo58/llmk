# Bàn giao Claude Code · llmk D3–D7

Bạn đang làm việc trực tiếp trong repo `C:/Users/ADMIN/OneDrive/Desktop/llmk` trên Windows, dùng PowerShell. Hãy **triển khai D3 trước, sau đó D4, D5, D6 và D7** theo `docs/ROADMAP_V2.md`. Đọc mã, sửa, chạy test, đo trên máy thật và ghi kết quả. Tiếp tục qua từng giai đoạn khi đủ điều kiện. Trả lời tôi bằng tiếng Việt.

Mục tiêu là **60 output tok/s cho một chuỗi greedy** trên i5-13400F, RTX 4060 8 GiB, RAM 32 GB với Qwen4-35B-A3B Q4_K_M. Giữ chất lượng, đường CPU, API hiện tại và hiệu năng khoảng 48 tok/s khi ít tải. Từ 48 lên 60 cần giảm từ 20,83 xuống 16,67 ms/token. Ưu tiên thay đổi giảm thời gian thực trên đường găng. Đo riêng prefill, TTFT, decode và tổng thông lượng nhiều phiên.

## Bắt đầu tại đây

1. Chạy `git status --short`, `git rev-parse HEAD` và xem cả file chưa được theo dõi. Đọc `AGENTS.md`, `docs/ARCHITECTURE_V2.md`, `docs/ROADMAP_V2.md`, `docs/D0_D1.md`, `docs/D2.md`, `docs/PREFILL_GPU.md` và các tài liệu `docs/DECODE_G1.md` đến `docs/DECODE_G4.md`. Dòng “bắt đầu từ D0” là ghi chú bàn giao cũ. D0–D2 đã triển khai. Dùng lại quy trình D0 để nghiệm thu từng bước.
2. HEAD lúc bàn giao là `284910e`. Nhiều phần đang chạy vẫn nằm trong working tree. Giữ toàn bộ thay đổi có sẵn, kể cả file untracked. Không reset, clean, checkout đè, stash toàn bộ, commit hoặc push khi chưa được yêu cầu. Nếu phát hiện phần đã có người làm tiếp, kiểm tra và nối tiếp phần còn thiếu.
3. Có thay đổi sau D2, gồm `crates/llmk-env`. Đọc registry và test của crate này. Nếu thêm biến `LLMK_*`, khai báo tại registry, dùng `llmk_env` và cập nhật bảng README theo quy ước hiện tại. Kiểm tra lại các mặc định thực tế trước khi sửa.
4. **Trước lần build đầu**, sao lưu binary đang có, hash và snapshot source hiện tại vào thư mục mới dưới `$HOME/llmk-opt`. Sau đó build từ working tree chưa sửa, lưu thành đối chứng A. Giữ riêng A, binary D2 đã đo và từng ứng viên B. Nếu A đã khác D2, đo và ghi nhận riêng để tránh quy chênh lệch có sẵn cho D3. Không ghi đè log hay dump cũ.

Bản D2 đã đo nằm ở `$HOME/llmk-opt/v2_1213/D2/final/D2.exe`, SHA-256 `48fd7da26a13257532c69a9b8fa30ca742e60781f644a4649210abaa6302c51b`. Xem `$HOME/llmk-opt/v2_1213/D2/retest-2113/summary.md`. D2 đạt 43,91 / 45,38 / 47,89 tok/s, trung vị 45,38. D1 đạt 19,39 / 45,64 / 46,26. Sáu lượt trùng toàn bộ 256 ID, 2.719 slot expert. Lượt D1 đầu xuống 27 MiB RAM trống. 47,89 là lượt tốt nhất, chưa phải tốc độ duy trì.

## D3 · Bộ nhớ và vòng đời CUDA

Bắt đầu bằng việc lần theo `exp/plan.rs`, `exp/forward.rs`, `exp/state.rs`, `gpu/owner.rs`, `gpu/rt.rs`, `gpu/drv/mem.rs`, `gpu/drv/graph.rs` và các đường cấp phát KV, SSM, scratch, expert. Đường dẫn tính từ `crates/llmk-decoder/src`.

- Đầu tiên đo đỉnh RAM và VRAM theo pha. Tách trọng số, trạng thái chuỗi, staging/pinned, scratch, vùng prefill, expert và phần dự phòng. Đối chiếu với dung lượng trống thực tế, tránh trừ hai lần. Báo số lần cấp phát và số slot trước, trong và sau prefill. Tắt đo chi tiết khi benchmark tốc độ.
- Thử gom các residual cấp phát theo token trong `prefill_chunk` thành một khối có các lát đúng căn chỉnh. Kiểm tra tràn kích thước, lỗi cấp phát giữa chừng và đường giải phóng khi trả lỗi. Chỉ dùng lại bộ nhớ sau event cuối. Khi prefill trả vùng tạm, khôi phục sức chứa expert nếu có thể.
- Khi địa chỉ thay đổi, hủy hoặc dựng lại CUDA Graph liên quan. Flush `hc_combine` đang chờ trước khi ghi đè nguồn. Không giải phóng slot đang copy hoặc tính. Callback G2/G4 đang mượn GPU chỉ làm việc trên host. Chỉ fallback trước khi ghi trạng thái hoặc sau khi phục hồi đầy đủ. Nếu chưa biết kernel đã ghi gì, trả lỗi.
- Nghiệm thu bằng nhiều vòng prefill → decode → reset trên cùng decoder, so với decoder mở mới. Kiểm tra 2.048 → 2.049 và 4.096 → 4.097, G3 tắt và mức 3, đường thiếu VRAM có kiểm soát. Kiểm tra không dùng địa chỉ cũ, không tăng bộ nhớ vô hạn, không mất slot sau mỗi vòng. Ghi số liệu trước/sau.

## D4 · Lập lịch MoE

- Giữ G1 làm đối chứng cùng sức chứa thực. Tách quyết định tính expert hiện tại trên CPU hay GPU khỏi quyết định nạp và giữ expert cho token sau.
- Đo theo lớp thời gian đọc SSD khi RAM trượt, chờ copy, byte truyền, tính CPU/GPU và chờ combine. Phân biệt `moe_cpu_n` với `gpu_miss`. Không cộng trùng thời gian chồng lấp hoặc cộng lại `g2_pick_ms` đã nằm trong `attn_wait_ms`.
- Cập nhật bảng expert sau khi copy xong. Mỗi expert đã chọn phải đóng góp đúng một lần, đúng thứ tự combine. Thử chính sách mới qua cờ mặc định tắt. Chỉ đổi mặc định khi thắng ổn định toàn vòng và qua kiểm tra số học.

## D5 · Xác minh nhiều token

- Làm checkpoint và phục hồi trước, rồi verifier nhân quả, sau đó thử n-gram 2 token rồi 4 token. G4 mới chuẩn bị embedding và PLE. `prefill_chunk` bỏ logits trung gian nên verifier cần LM head cho từng vị trí.
- Lưu trước token hiện tại `x` chưa forward. Chạy target trên `[x, d1, …, dk]`. Logits của `x` kiểm tra `d1`. Nếu khớp `a` token đầu, giữ trạng thái sau đúng `1+a` đầu vào. Token sửa sai hoặc thưởng chỉ forward ở vòng kế tiếp. Bản đầu có thể phục hồi rồi chạy lại phần cần giữ.
- Phục hồi KV host/device, `k_lanes`, `idx_k`, `idx_blk`, `idx_lanes`, SSM, convolution, PLE, residual, vị trí, lịch sử token và dự đoán. Kiểm soát cả thay đổi cache do nhánh bị loại vì việc đổi nơi tính expert có thể đổi làm tròn. Giảm độ dài dự đoán hoặc quay về greedy nếu thiếu bộ nhớ trước khi ghi.
- Test sai ngay, sai giữa, khớp hết, EOS, sát context và `max_new`. Kiểm từng ID và các bước sau phục hồi với greedy. Đo tỷ lệ chấp nhận, chi phí sai, bộ nhớ và output tok/s thực trên prompt lặp lẫn ít lặp. Giữ verifier mặc định tắt đến khi đủ bằng chứng.

## D6 và D7

- **D6** dựa trên `probe` để triển khai `llmk tune`. Chỉ xét cấu hình qua kiểm tra tính đúng, đo lặp lại, lưu theo GPU, driver, model và ngân sách nhớ. Cho phép ghi đè, bỏ cấu hình không còn phù hợp. Test cả trường hợp file lỗi hoặc thiếu.
- **D7** tách ba hạng mục độc lập gồm nhiều phiên, API và CUDA Linux. Giữ đường một chuỗi làm đối chứng. Kiểm cách ly, hủy yêu cầu, thu hồi tài nguyên và giới hạn bộ nhớ. Chỉ công bố hỗ trợ backend đã kiểm chứng trên phần cứng tương ứng. Ghi rõ phần chưa thể xác minh.

## Quy trình nghiệm thu từng giai đoạn

Chạy từ gốc repo và kiểm tra mã thoát từng lệnh.

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --release -- -D warnings
cargo test --workspace --release
cargo build --release
Get-FileHash -Algorithm SHA256 target/release/llmk.exe
```

Chạy riêng test model thật `reset` theo `docs/D0_D1.md`. Với `gpu_matches_cpu`, đặt `LLMK_GGUF` trỏ tới model, `LLMK_ACT_F32=1`, `LLMK_RAM=8589934592` rồi chạy `cargo test --release -p llmk-decoder --test gpu_matches_cpu -- --ignored --nocapture`. Giữ cấu hình test tách khỏi benchmark. Với refactor giữ nguyên phép tính, so từng ID và từng byte logits giữa hai binary trên cùng backend, cho cả dense và sparse cùng chính sách cache. Dùng `--cpu --logits` cho CPU, `--cap 2048 --logits` cho GPU. Dùng thư mục mới cho từng lần.

Ví dụ A/B trên 4.000 ID. Gán `$a`, `$b` cho hai binary đã lưu và `$out` cho thư mục kết quả chưa tồn tại.

```powershell
$d = "$HOME/llmk-opt/v2_1213"
$m = "$HOME/models/Qwen4-35B-A3B-Q4_K_M.gguf"
python -B -X utf8 ref/decode_cache_check.py --exe $a --candidate $b --model $m --ids "$d/ids_4000.txt" --ram 24GiB --ctx 4352 --tokens 256 --pairs 3 --out-dir $out
```

- Script xóa `LLMK_*` trong tiến trình con. Nếu thử cờ mới, bổ sung cách truyền cấu hình rõ ràng cho A/B và lưu giá trị thực tế. Xác nhận đường mới thực sự chạy. Profile hoặc dump sẽ bỏ qua G4. Kernel profile làm tắt Graph của G3.
- Chạy tuần tự, mỗi lần một model. Dùng thêm 400, 2.000 ID và `ref/fixtures/d0/` gồm tiếng Việt, mã nguồn, hội thoại. Tách preload 24 GiB khỏi LRU 8 GiB. Ghi tải CPU/GPU, RAM/VRAM trống, slot thực cấp, FFmpeg và từng lượt bất thường. Không đóng ứng dụng của tôi. Đo lại cặp nếu tải thay đổi mạnh, giữ cả log cũ.
- Với thay đổi ảnh hưởng prefill hoặc verifier, dùng `ref/prefill_check.ps1` và kiểm tra riêng verifier. So cùng tiền tố với từng token và Step B, kiểm độ lặp lại, top-1, max |Δlogit| và KL tối đa ≤ 0,0005. Stage 7 từng đạt 0,000720 dù trùng 8/8 ID. Không nới ngưỡng. Lưu bước đầu sai và cô lập nguyên nhân.
- Báo từng cặp, trung vị mỗi bản, trung vị và khoảng dao động tỷ lệ B/A. Không dùng lượt nhanh nhất hoặc số đo kernel riêng để kết luận đạt 60 tok/s. Nếu chưa thắng ổn định thì giữ đường cũ làm mặc định.
- Sau mỗi D, cập nhật `docs/ROADMAP_V2.md` và báo cáo trong `docs/` gồm thay đổi, test, lệnh tái hiện, số đo, giới hạn và quyết định giữ/tắt. Nếu thiếu điều kiện xác minh, ghi rõ phần bị chặn và tiếp tục phần độc lập an toàn. Khi cần bàn giao, ghi chính xác bước còn dang dở, đường dẫn binary/log và hành động tiếp theo.
