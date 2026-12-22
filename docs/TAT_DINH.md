# Chế độ tất định (`LLMK_DETERMINISTIC=1`)

Cùng binary, cùng đầu vào và cùng cờ thì cho cùng logits từng byte, dù ứng dụng khác đang chiếm bao nhiêu VRAM. Dùng khi so A/B, chạy cổng nghiệm thu và gỡ lỗi.

```powershell
$env:LLMK_DETERMINISTIC = '1'
./llmk.exe bench --model $model --ids-file $ids --ctx 4352 --max-new 256 --ram 24GiB --gpu --json
```

## Vì sao cần

Expert trúng card tính trên card, expert trượt tính trên CPU, và hai bên làm tròn khác nhau. Vì vậy nơi tính đổi thì logits đổi, và chuỗi greedy tách nhánh ở bước có hai ứng viên sát nhau. Có hai thứ làm nơi tính đổi giữa các lần chạy:

1. **VRAM trống lúc chạy.** Số ô expert, việc đẩy expert và kernel lùi khi thiếu chỗ đều hỏi driver còn trống bao nhiêu. Ứng dụng khác chiếm thêm 20 MiB từ đầu là đủ để số ô khi decode giảm từ 2.432 xuống 2.397 và logits khác đi.
2. **Thứ tự lặp của `HashMap`.** Trong prefill, `Heat::candidates` trả danh sách expert chưa sắp rồi dùng nó để đóng dấu LRU. Thứ tự này ngẫu nhiên theo từng tiến trình, nên khi phải lấy chỗ, card trả khối expert khác nhau. Lỗi này đã sửa cho mọi chế độ.

## Cách hoạt động

- **Ngân sách cố định.** Lúc mở card, llmk chốt ngân sách bằng tổng VRAM trừ 1,25 GiB, làm tròn xuống 128 MiB (RTX 4060 8 GB: 6.784 MiB). Đặt `LLMK_GPU_VRAM_LIMIT=<MiB>` để chọn mức khác. Sau đó mọi câu hỏi "còn trống bao nhiêu" trả lời bằng sổ cấp phát của llmk, không hỏi driver.
- **Sổ tính theo trang.** Driver cấp vùng lớn theo trang 2 MiB, nên vùng từ 1 MiB trở lên được tính tròn trang. Không tính thì sổ thấp hơn thực tế khoảng 340 MiB.
- **Chừa 256 MiB.** Cache expert dừng trước phần này, để KV và vùng tạm cấp giữa lô không phải đẩy expert.
- **Báo lỗi thay vì đổi đường.** Card không đủ ngân sách lúc mở thì lỗi kèm mức nên đặt. Hết VRAM thật giữa chừng cũng là lỗi, không phải lý do đẩy expert.
- **Mỗi yêu cầu độc lập.** Reset bỏ cache expert, nên với `serve` kết quả không phụ thuộc yêu cầu trước. Đổi lại, yêu cầu sau phải chép lại expert lên card.

## Kết quả

RTX 4060 8 GB, Qwen4-35B-A3B Q4_K_M, `docs_4000`, 64 token sinh, so logits từng byte. Một tiến trình khác giữ VRAM từ trước khi mở model, hoặc từ lúc prefill xong ("giữa chừng").

| VRAM bị chiếm | Mặc định | Tất định |
|---|---|---|
| 0 | nhóm A | nhóm D (4 lượt) |
| 20 MiB | nhóm B | nhóm D |
| 100 MiB | nhóm C | nhóm D |
| 250 MiB | khác nữa; prefill 216 tok/s, decode 22 tok/s | nhóm D; 1.037 và 34,7 tok/s |
| 100 và 200 MiB, giữa chừng | nhóm A | nhóm D |
| 1.500 MiB | không đo | nhóm D; 157 và 15 tok/s |

Cùng chữ là trùng từng byte. Ở 1.500 MiB, Windows phải đẩy bộ nhớ card ra RAM nên chậm hẳn, nhưng kết quả không đổi.

**Tốc độ.** Khi máy rảnh, prefill 1.023–1.040 tok/s so với 989 tok/s ở mặc định. Card giữ 2.112 ô expert khi decode thay vì 2.432, nên decode chậm hơn vài phần trăm. Đừng dùng số của chế độ này làm tốc độ công bố.

Hai test reset trên model thật (`reset_qwen_gpu_matches_fresh`, `reset_cycles_cross_kv_boundaries`) trùng bit ở chế độ này với chính sách expert mặc định.

## Giới hạn

- So hai lượt thì ngân sách phải bằng nhau. Hai card khác dung lượng có ngân sách khác, trừ khi đặt cùng `LLMK_GPU_VRAM_LIMIT`.
- Đổi cờ hay đổi binary làm đổi nơi tính thì logits vẫn có thể đổi. Chế độ này bỏ nhiễu giữa các lượt, không làm CPU và card trùng bit.
- `LLMK_VERIFY` (D5) chạy lại thì trùng chính nó, nhưng có thể khác lượt không bật, vì lượt kiểm chạy theo lô.

Code: `crates/llmk-decoder/src/gpu/drv/mem/budget.rs`.

## Hai lỗi thiếu VRAM tìm thấy khi làm

- `pinned_vec` không đẩy expert khi hết chỗ, nên một vector 32 KB làm hỏng cả lượt chạy.
- Attention prefill gặp thiếu VRAM khi cấp KV thì về đường từng token. Giờ nó đẩy expert LRU như decode.
