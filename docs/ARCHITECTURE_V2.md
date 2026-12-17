# llmk v2 — Kiến trúc runtime suy luận lai CPU và GPU

**Đề xuất ngày 13/12/2026.** Thiết kế này nhắm tới một luồng sinh greedy trên Qwen4-35B-A3B Q4_K_M, RTX 4060 8 GiB và RAM 32 GB. [Roadmap V2](ROADMAP_V2.md) theo dõi từng bước triển khai và cách nghiệm thu.

Quyết định chính là **tách vòng đời của trọng số, tài nguyên thực thi và trạng thái từng chuỗi**. Điều này cho phép mở model một lần, bắt đầu hội thoại mới mà không nạp lại expert và thử xác minh nhiều token mà vẫn có thể quay về đúng trạng thái trước đó.

## 1. Hệ thống đang chạy

| Điểm vào | Trách nhiệm hiện tại | Điều cần giữ khi chuyển đổi |
|---|---|---|
| [decode.rs](../crates/llmk-decoder/src/decode.rs) | Chia prompt thành lô, làm nóng cache, đo thời gian và chạy vòng greedy | Token cuối prompt đi vào bước sinh đầu tiên. Với 4.000 ID và có sinh token, bộ đếm prefill ghi 3.999. |
| [decoder.rs](../crates/llmk-decoder/src/decoder.rs) | Mở session, nạp trọng số, tạo pool, gắn GPU, chạy LM head | Giữ API của `GreedyDecoder`, kể cả `next_logits` và đường CPU. |
| [plan.rs](../crates/llmk-decoder/src/exp/plan.rs) và [weights.rs](../crates/llmk-decoder/src/exp/weights.rs) | Chọn đường prefill và decode, phân giải tensor và tính kích thước buffer khi mở Qwen4exp | Reset giữ kế hoạch. Chỉ lưu thông tin cố định của model, không lưu địa chỉ tạm trên GPU. |
| [forward.rs](../crates/llmk-decoder/src/exp/forward.rs) | `chunk_dev` xử lý nhiều token theo lớp, `step_dev` xử lý một token | Cùng vị trí, cùng lịch sử và quan hệ nhân quả khi chuyển từ prefill sang decode. |
| [state.rs](../crates/llmk-decoder/src/exp/state.rs) | Token, residual, SSM, convolution, KV, indexer và PLE phía host | Xác định bản dữ liệu nào mới nhất ở từng thời điểm, kể cả khi GPU cập nhật trước CPU. |
| [ffn.rs](../crates/llmk-decoder/src/exp/ffn.rs) và [decode_cache.rs](../crates/llmk-decoder/src/exp/decode_cache.rs) | Routing, chọn expert, phân việc CPU/GPU và chính sách cache | Một expert được tính đúng một lần cho mỗi lựa chọn của router. Giữ thứ tự cộng kết quả. |
| [gpu/owner.rs](../crates/llmk-decoder/src/gpu/owner.rs) và [gpu/rt.rs](../crates/llmk-decoder/src/gpu/rt.rs) | Decoder sở hữu runtime GPU, bảng con trỏ expert, trọng số resident, SSM và convolution trên card | Đồng bộ trước khi tái sử dụng vùng nhớ và giữ trọng số host sống đủ lâu cho các khóa dựa trên địa chỉ. |

Từ [D1](D0_D1.md), `GreedyDecoder` giữ `DecoderRuntime`, `DecoderModel` và `Sequence`. `Session` vẫn sở hữu dữ liệu GGUF và cache RAM. `ExpModel` giữ cấu hình và trọng số đã phân giải. `ExpSequence` giữ `ExpState`, các danh sách làm nóng cache, lịch sử trượt và dự đoán G1. Đường block group vẫn dùng `BlockGroupRunner` và tạo lại trạng thái của nó khi reset.

Một cờ nguyên tử dành GPU cho một decoder trước khi nạp model. Trong từng lời gọi đồng bộ, decoder chuyển quyền giữ `Box<Runtime>` cho luồng gọi rồi lấy lại khi ra khỏi phạm vi, kể cả khi lỗi. Worker và decoder CPU độc lập không nhìn thấy runtime. Callback G2 và G4 chỉ được làm việc trên host khi đang mượn GPU. Khi hủy decoder, Rust hủy runtime trước vùng trọng số host và chỉ trả quyền dùng GPU sau khi hủy device.

`GreedyDecoder::reset()` đợi các stream, đặt lại trạng thái theo chuỗi trên cả hai phía và giữ cache trọng số. G4 giữ dự đoán trong từng lượt `decode_timed`. Reset chỉ đưa về đầu chuỗi. Phục hồi một tiền tố bất kỳ vẫn thuộc D5.

## 2. Kiến trúc đích

```mermaid
flowchart TD
    A[CLI hoặc ứng dụng Rust] --> B[InferenceEngine]
    B --> C[Model và trọng số]
    B --> D[SequenceState]
    B --> E[Runtime]
    C --> F[ExecutionPlan]
    E --> F
    F --> G[Scheduler]
    G --> H[CPU workers]
    G --> I[CUDA compute]
    G --> J[CUDA copy]
    H --> K[Memory manager]
    I --> K
    J --> K
    K --> L[VRAM]
    K --> M[RAM và GGUF trên SSD]
```

Tên trong sơ đồ là vai trò dự kiến. Triển khai chúng dưới dạng module trong workspace hiện tại trước. Giữ `llmk-core` cho GGUF, kế hoạch lưu trữ và truy cập expert, `llmk-cpu` cho toán tử và pool, `llmk-decoder` cho đồ thị model, `llmk-cli` cho giao diện. Chỉ tách crate CUDA hoặc runtime khi ranh giới đã ổn định và có nơi dùng chung.

| Thành phần | Vòng đời và quyền sở hữu | Khi đổi hội thoại |
|---|---|---|
| `Model` | Cấu hình, metadata tensor, ID trọng số, nguồn dữ liệu ổn định theo model | Dùng lại. Không di chuyển vùng host khi GPU còn tham chiếu. |
| `Runtime` | Một chủ sở hữu device, stream, event, worker pool, cache expert RAM/VRAM và vùng tạm | Giữ các trọng số hợp lệ. Đợi công việc cũ kết thúc trước khi gán lại buffer. |
| `ExecutionPlan` | Kế hoạch theo model, thiết bị, dtype, ngữ cảnh, cấu hình và khả năng driver | Dùng lại khi các điều kiện còn khớp. Kiểm tra lại khi đổi cấu hình hoặc cấp lại buffer. |
| `SequenceState` | Token đã xử lý, vị trí, KV, SSM, convolution, PLE, indexer, lịch sử dự đoán theo chuỗi | Tạo mới hoặc reset toàn bộ, kể cả trạng thái nằm trên GPU. |
| `Scheduler` | Một lượt prefill, decode hoặc verify. Theo dõi tác vụ phụ thuộc nhau và slot đang bận | Hủy dự đoán chưa dùng, hoàn tất tác vụ đã gửi, trả slot và bộ đếm theo lượt. |

Trong bước đầu có thể giữ `llmk_core::Session` làm chủ vùng trọng số và cache RAM. Tách cách truy cập chỉ đọc khỏi thao tác thay đổi cache trước khi tách cấu trúc vật lý. Duy trì một chuỗi hoạt động tại một thời điểm cho tới khi có kiểm thử cách ly phiên.

## 3. Lập kế hoạch và quản lý bộ nhớ

[D2](D2.md) đã chuyển các lớp Qwen4exp, embedding, PLE và LM head sang dùng định danh hoặc bảng đã phân giải. `LLMK_PLAN=1` in kế hoạch từng lớp ra stderr. Kế hoạch chọn đường ưu tiên theo shape, dtype và cấu hình. Runtime vẫn kiểm tra số vị trí, độ dài lô, tình trạng resident và khả năng cấp phát trước khi chạy. Verify nhiều token thuộc D5.

**Khi mở model**, đọc cấu hình một lần, phân giải các biến `LLMK_*` thành cấu hình có thể in ra, chọn kernel theo shape và dtype, tính kích thước vùng tạm cho từng pha. Dùng lại [Weights](../crates/llmk-decoder/src/exp/weights.rs). Tách kế hoạch prefill theo lô, decode một token và verify nhiều token. Routing, vị trí attention và tình trạng cache vẫn được quyết định lúc chạy.

**Khi cấp phát**, tính ngân sách riêng cho RAM và VRAM. Dùng dung lượng trống thực đo, tránh trừ hai lần những phần đã cấp phát. Theo dõi cả mức đỉnh khi tăng KV hoặc đổi cửa sổ prefill.

| Vùng | Chính sách đề xuất |
|---|---|
| Trọng số resident | Địa chỉ ổn định tới khi đóng model. |
| Trạng thái theo chuỗi | Tính theo context thực, gồm bản sao host/device và các cấu trúc phụ như `k_lanes`, `idx_blk`, `idx_lanes`. Đối chiếu với [ước lượng hiện tại](../crates/llmk-decoder/src/exp/config.rs). |
| Vùng tạm | Chia lát theo thời gian sử dụng. Thử gom các cấp phát residual theo token trong `prefill_chunk` thành một khối. Chỉ tái sử dụng sau event cuối. |
| Expert | Dùng phần còn lại sau dự phòng. Cho prefill mượn slot rảnh và trả lại sức chứa khi kết thúc. Không đẩy slot còn đang tính hoặc sao chép. |
| Bản lưu phục hồi | Tính riêng chi phí lưu trạng thái của D5. Giảm số token dự đoán khi không đủ chỗ. |

CUDA Graph lưu địa chỉ buffer. Khi địa chỉ đổi, hủy hoặc tạo lại Graph liên quan. Giữ nguyên nguyên tắc trong [G3](DECODE_G3.md) và bảo đảm `hc_combine` đang chờ được thực hiện trước khi ghi đè nguồn. Chỉ chuyển sang đường dự phòng trước khi cập nhật trạng thái, hoặc sau khi đã phục hồi. Nếu không biết kernel đã ghi tới đâu, trả lỗi thay vì chạy lại trên trạng thái có thể đã thay đổi.

## 4. Điều phối MoE trên đường găng

Giữ cơ chế hiện có cho expert trúng cache và shared expert trên GPU. Với expert trượt, tách hai quyết định độc lập.

1. **Tính token hiện tại ở đâu?** So thời điểm hoàn tất dự kiến trên CPU với thời điểm hoàn tất sau khi đọc dữ liệu, chờ hàng đợi copy, chuyển sang VRAM và tính trên GPU. Tính cả thời gian chờ đọc SSD khi cache RAM trượt.
2. **Có nên giữ expert cho lượt sau?** Ước lượng khả năng dùng lại theo lớp, chi phí nạp và giá trị slot bị thay thế. Có thể tính trên CPU ngay và nạp cho lần sau như G1.

Mục tiêu là giảm thời điểm nhánh chậm nhất hoàn tất trước combine. Không cộng thời gian các nhánh đã chồng lấp. Gắn event vào lần dùng cuối, cập nhật bảng expert sau khi copy hoàn tất và giữ thứ tự combine ổn định. Callback đang giữ khóa GPU chỉ được làm việc phía host. Ghi riêng số expert CPU, số lần copy, byte truyền và thời gian chờ thực.

## 5. Xác minh nhiều token và phục hồi

[G4](DECODE_G4.md) chỉ chuẩn bị embedding và PLE cho một dự đoán. D5 cần LM head cho từng vị trí cùng cách phục hồi trạng thái. `prefill_chunk` hiện bỏ qua logits trung gian nên chưa thể dùng nguyên hàm này làm verifier.

Quy ước đề xuất cho greedy khi token hiện tại `x` chưa được forward và có `k` token dự đoán.

1. Lưu trạng thái ngay trước `x`. Chạy target trên `[x, d1, …, dk]` với attention nhân quả. Logits của `x` kiểm tra `d1`, logits của `d1` kiểm tra `d2`, tiếp tục theo thứ tự.
2. Nếu khớp `a` token đầu, giữ trạng thái sau đúng `1 + a` đầu vào gồm `x` và phần khớp. Token target tiếp theo là token sửa sai hoặc token thưởng khi khớp hết. Token này chỉ được forward ở vòng sau. Giới hạn cả số đầu vào và đầu ra theo context và `max_new`.
3. Bản đầu ưu tiên tính đúng. Nếu sai, phục hồi trước `x` rồi chạy lại phần cần giữ. Sau đó mới thử lưu trạng thái từng vị trí để giảm chi phí chạy lại.

Phục hồi cả số token, KV host/device, K xếp làn, indexer, PLE, SSM và lịch sử convolution. KV có thể cắt theo chiều dài, còn SSM và convolution phải có bản lưu hoặc được dựng lại. Vô hiệu hóa dữ liệu dẫn xuất bị ảnh hưởng. Tách thay đổi cache do nhánh bị loại vì chuyển expert giữa CPU và GPU có thể đổi làm tròn và top-1. Kiểm tra cả các token sau lần phục hồi.

## 6. Giới hạn của số đo

Mốc khoảng 48 tok/s tương ứng 20,83 ms/token. Để đạt 60 tok/s cần còn 16,67 ms/token, tức giảm khoảng 4,17 ms. [G4](DECODE_G4.md) tiết kiệm 0,535 ms trong phép đo riêng LM head. Ngay cả khi toàn bộ khoản đó nằm trên đường găng, vẫn cần tối ưu các phần khác. Mọi quyết định bật mặc định dựa trên số đo toàn vòng sinh và kết quả kiểm tra tính đúng trong [D0](ROADMAP_V2.md).
