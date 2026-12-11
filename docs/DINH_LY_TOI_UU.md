# Định lý tối ưu planner (suy ra từ giá và thời gian)

Tài liệu này **không thay** [DINH_LY_TRUYEN_THAM_SO.md](DINH_LY_TRUYEN_THAM_SO.md), [DINH_LY_THOI_GIAN_TOKEN.md](DINH_LY_THOI_GIAN_TOKEN.md), [DINH_LY_CACHE_MOE.md](DINH_LY_CACHE_MOE.md). Nó chứng minh vài quy tắc **tối ưu** mà `llmk plan` / `decide` / `perf.rs` có thể áp dụng an toàn. Mọi hàm tương ứng nằm trong `crates/llmk-core/src/plan/perf.rs` (và `decide.rs`).

**Giả định chung:** logits đúng theo graph; băng thông \(B_{\mathrm{ram}}, B_{\mathrm{ssd}}\) cố định trong cửa sổ đo; mỗi expert cùng cỡ \(E\); LRU không giảm lượng đọc **xấu nhất** (đã có ở định lý thời gian mục 6).

---

## Định lý 1 (Chia spare tối ưu: slot trước, n-gram sau)

**Bài toán.** Sau khi trừ `pinned_bytes`, còn `spare` byte RAM. Mỗi slot expert tốn đúng \(E\) byte. Cache hàng n-gram tốn byte tỉ lệ tuyến tính với dung lượng cấp (lợi ích cận trên: mỗi byte cache giảm tối đa một byte SSD n-gram mỗi lần hàng được tái dùng — không mạnh hơn trong mô hình xấu nhất).

**Chính sách `decide`:** \(s = \lfloor \mathrm{spare}/E\rfloor\) slot, \(R = \mathrm{spare} - sE\) byte cho `ngram_cache_bytes`.

**Khẳng định.** Trong lớp chính sách “chỉ cấp RAM cho tổ hợp nguyên slot + phần dư cho n-gram”, cách trên **tối đa hóa** số slot \(s\) và do đó **tối thiểu hóa** `expert_shortfall_bytes` (thiếu tối đa \(E - \mathrm{spare}\) khi \(s=0\)).

**Chứng minh.** Mỗi slot cần \(\ge E\) byte. Với mọi chính sách khả thi \(s' \le \lfloor \mathrm{spare}/E\rfloor = s\). Số slot lớn nhất đạt được là \(s\). Phần dư \(\mathrm{spare} - sE < E\) không đủ thêm slot mà không vi phạm ràng buộc. Gán toàn bộ dư cho n-gram không làm giảm \(s\). □

**Code:** `optimal_spare_split(spare, expert_unit_bytes)` → khớp nhánh LRU của `decide`.

---

## Định lý 2 (Byte ngoài giá \(S(x)\) là lãng phí đúng nghĩa)

**Phát biểu.** Gọi \(S(x)\) như [định lý truyền tham số](DINH_LY_TRUYEN_THAM_SO.md). Mọi byte đọc từ storage thuộc tensor/tọa độ \(\notin S(x)\) **không đổi** \(f(x,\theta)\). Dưới giả định đọc không tác động side-channel, thời gian tối thiểu để đúng logits **không cần** các byte đó.

**Chứng minh (sketch).** Nếu \(\theta_i \notin S(x)\) thì \(\partial f/\partial \theta_i = 0\) theo định nghĩa giá. Thay \(\theta_i\) không đổi \(f\). Mọi phép tính forward đúng chỉ phụ thuộc \(\theta|_{S(x)}\). □

**Hệ quả tối ưu (prefetch).**

- Prefetch expert **trước** khi biết router không đổi logits, nhưng nếu tập prefetch không chắc chắn \(\subseteq S(x)\) thì tồn tại input \(x\) làm một phần prefetch nằm ngoài giá, tức tốn byte SSD thừa.
- Định lý này nói về **byte**, không nói về **thời gian**. Prefetch theo dự đoán (ví dụ dùng router lớp \(\ell\) đoán lớp \(\ell+1\)) đổi byte thừa lấy độ trễ thấp hơn. Nó đáng làm khi SSD còn rảnh trong lúc CPU chạy phần dày, và tỉ lệ đoán trúng đủ cao để byte đúng đến trước khi GEMV cần. Đánh giá bằng thời gian đo được, không bằng \(|S|\).
- `gather_rows` chỉ đọc chỉ số phân biệt: đọc lại cùng hàng **không** tăng \(|S|\) (định lý truyền tham số mục 4). Runtime nên dedup (đã có trong `RowCache`).

**Code:** `wasted_prefetch_bytes(prefetched, in_support)` — cảnh báo benchmark, không đổi logits.

---

## Định lý 3 (Cận thời gian phân cấp và lợi ích chồng I/O)

**Mô hình.** `hierarchy_transfer`: CPU luôn đọc \(|S| = W_{\mathrm{hot}} + AE + N_{\mathrm{row}}\); SSD nạp \(W_{\mathrm{fill}} = N_{\mathrm{row}} + ME\).

\[
T_{\mathrm{lower}} = \max\left(\frac{|S|}{B_{\mathrm{ram}}}, \frac{W_{\mathrm{fill}}}{B_{\mathrm{ssd}}}\right), \quad
T_{\mathrm{seq}} = \frac{|S|}{B_{\mathrm{ram}}} + \frac{W_{\mathrm{fill}}}{B_{\mathrm{ssd}}}.
\]

**Khẳng định.** Luôn \(T_{\mathrm{lower}} \le T_{\mathrm{seq}}\). Chồng pipeline đạt cận \(T_{\mathrm{lower}}\) **iff** có lịch trình mà hai chặng chạy song song và \(\max\) đạt tại cả hai (điều kiện bão hòa đường).

**Chứng minh.** \(\max(a,b) \le a+b\) với \(a,b\ge 0\). □

**Thứ tự ba mô hình.** Với cùng \(M\), gọi \(T_{\mathrm{swap}}\) là thời gian của mô hình thay thiết bị ([DINH_LY_THOI_GIAN_TOKEN.md](DINH_LY_THOI_GIAN_TOKEN.md) mục 2). Khi đó

\[
T_{\mathrm{lower}}(M) \le T_{\mathrm{swap}}(M) \le T_{\mathrm{seq}}(M).
\]

**Chứng minh.** Viết \(a = (W_{\mathrm{hot}}+(A-M)E)/B_{\mathrm{ram}}\), \(c = (N+ME)/B_{\mathrm{ssd}}\), \(d = (N+ME)/B_{\mathrm{ram}}\). Ta có \(T_{\mathrm{swap}} = a + c\), \(T_{\mathrm{seq}} = a + d + c\), \(T_{\mathrm{lower}} = \max(a+d,\ c)\). Vế phải bất đẳng thức đầu là \(a+c\). Nó \(\ge c\), và \(\ge a+d\) vì \(c \ge d\) khi \(B_{\mathrm{ssd}} \le B_{\mathrm{ram}}\). Bất đẳng thức sau vì \(d \ge 0\). □

**Hệ quả.** Tập miss khả thi dưới cùng một trần thời gian thu hẹp dần theo thứ tự `lower` → `swap` → `seq`.

- \(T_{\mathrm{lower}}\) là **cận lạc quan**: nó giả sử SSD chồng hoàn toàn với RAM trên cả token. Chuỗi phụ thuộc router lớp \(\ell\) → miss lớp \(\ell\) → GEMV lớp \(\ell\) (định lý truyền tham số mục 4) thường không cho phép điều đó. Dùng nó để in **trần** token/giây, không dùng để lập ngân sách.
- Khi lập `budget` token/giây, dùng `feasible_misses_sequential` (\(T_{\mathrm{seq}}\)) cho tới khi runtime có overlap I/O thật và một mô hình thời gian theo từng lớp.

> **Đính chính.** Bản trước viết ngược: khuyên lập ngân sách bằng `feasible_misses_hierarchy` (\(T_{\mathrm{lower}}\)) để “tránh quá lạc quan”. Theo thứ tự trên, \(T_{\mathrm{lower}}\) cho **nhiều** miss nhất, tức lạc quan nhất. Test `estimate_on_small_moe_gguf` đã assert đúng điều này.

**Code:** `hierarchy_overlap_gain_nanos`, `feasible_misses_hierarchy` (trần), `feasible_misses_sequential` (ngân sách). `llmk plan` in cả ba: `feasible_misses_at_1s_budget`, `feasible_misses_at_1s_bound`, `feasible_misses_at_1s_device_swap`.

---

## Định lý 4 (Miss khả thi là dãy tiền tố khi \(B_{\mathrm{ssd}} \le B_{\mathrm{ram}}\))

**Mô hình thay thiết bị:** \(T(M) = W_{\mathrm{ram}}(M)/B_{\mathrm{ram}} + W_{\mathrm{ssd}}(M)/B_{\mathrm{ssd}}\) với \(W_{\mathrm{ram}}\) **giảm** tuyến tính theo \(M\), \(W_{\mathrm{ssd}}\) **tăng** tuyến tính.

**Khẳng định.** Nếu \(B_{\mathrm{ssd}} \le B_{\mathrm{ram}}\) thì \(T(M+1)-T(M) = E(1/B_{\mathrm{ssd}} - 1/B_{\mathrm{ram}}) \ge 0\). Tập \(\{M : T(M)\le T^\star\}\) là \(\{0,1,\ldots,M^\star\}\) hoặc rỗng.

**Chứng minh.** Như [DINH_LY_THOI_GIAN_TOKEN.md](DINH_LY_THOI_GIAN_TOKEN.md) mục 2. □

**Mô hình phân cấp:** Khi \(M\) tăng, chỉ \(W_{\mathrm{fill}}\) tăng; \(|S|\) không đổi. Với **mọi** cặp băng thông,

\[
T_{\mathrm{lower}}(M) = \max\left(C,\ \frac{N + ME}{B_{\mathrm{ssd}}}\right), \qquad T_{\mathrm{seq}}(M) = C + \frac{N + ME}{B_{\mathrm{ssd}}}
\]

với \(C = |S|/B_{\mathrm{ram}}\) hằng. Cả hai không giảm theo \(M\), nên tập miss khả thi luôn là **tiền tố**, kể cả khi SSD nhanh hơn RAM: lõi vẫn đọc mọi expert từ RAM, nên miss không bao giờ làm token nhanh hơn. Binary search trong `feasible_misses_hierarchy` / `feasible_misses_sequential` là đúng.

> **Đính chính.** Bản trước của `feasible_misses_hierarchy` chép nhánh “SSD nhanh hơn RAM → tập khả thi là hậu tố” từ mô hình thay thiết bị. Trong mô hình phân cấp nhánh đó sai: khi \(M = A\) quá trần, hàm trả “không khả thi” dù \(M = 0\) vẫn kịp. Đã bỏ nhánh này.

---

## Định lý 5 (So slot expert vs cache n-gram)

**Phát biểu.** Một slot expert hit thêm \(h\) lần trong một token (cùng expert, cùng \(E\)) tiết kiệm (trong mô hình thay thiết bị) tối đa \(hE\) byte “tính trên SSD”. Cache đủ 16 hàng n-gram tiết kiệm tối đa \(N\) byte SSD/token. Slot **tốt hơn** margin cache n-gram khi \(hE > N\), tức \(h > N/E\).

**Chứng minh.** Mỗi byte đọc từ SSD thay RAM có hệ số \(1/B_{\mathrm{ssd}} - 1/B_{\mathrm{ram}}\) dương khi SSD chậm hơn; so sánh tuyến tính hai khoản. □

**Code:** `hits_to_beat_ngram`, `compare_slot_to_ngram`; planner: `ngram_cache_bytes` chỉ nhận phần dư sau slot (Định lý 1).

---

## Định lý 6 (Nạp hết expert khi vừa spare — tối ưu tuyệt đối miss)

**Phát biểu.** Nếu `expert_total ≤ spare` và \(B_{\mathrm{ram}} > B_{\mathrm{ssd}}\), chính sách preload mọi expert đạt \(M=0\) và mọi chính sách còn miss có \(T(M)\ge T(0)\).

**Chứng minh.** [DINH_LY_THOI_GIAN_TOKEN.md](DINH_LY_THOI_GIAN_TOKEN.md) mục 3; `preload_rank` → `UniqueMinimum`. □

**Code:** nhánh `ExpertMode::Preload` trong `decide`.

---

## Định lý 7 (Ghim khối — tối thiểu RAM cho bảo đảm \(G\))

**Phát biểu.** [DINH_LY_CACHE_MOE.md](DINH_LY_CACHE_MOE.md): \(B_{\min}(G) = G + (n-k)\lceil G/k\rceil\). Đây là **cận dưới số khối** mọi cách ghim; cách bố trí trong chứng minh **đạt** cận.

**Hệ quả tối ưu.** Với ngân sách khối \(B\), lượng đọc SSD xấu nhất là `worst_case_read_bytes` / `pinned_traffic` — dùng để **không** cấp phát expert slot LRU vào vai trò “ghim” khi đã có công thức pin rõ hơn cho 80B; với 35B PerExpert, `decide` + LRU là lớp thứ hai.

---

## Áp dụng vào llmk (checklist)

| Mục tiêu | Định lý | Hành động runtime |
|--------|---------|-------------------|
| Chia `--ram` | 1, 5, 6 | `decide`, `optimal_spare_split` |
| Trần token/giây (lạc quan) | 3, 4 | `feasible_misses_hierarchy`, `hierarchy_overlap_gain_nanos` |
| Ngân sách token/giây (thận trọng) | 3, 4 | `feasible_misses_sequential` |
| Prefetch / đọc sớm | 2 | N-gram trước L0 không thừa byte. Expert trước router: chỉ khi đo thấy lợi về thời gian |
| So sánh với nạp hết | 6 | `preload_rank` |
| Kernel block 80B | 7 | `blocks_to_guarantee`, `pinned_traffic` |

**`llmk plan`:** sau dòng `can_run`, in băng thông từ `probe`, `tokens_per_sec_lower_*`, `feasible_misses_at_1s_budget` / `_bound` / `_device_swap`, `overlap_gain_all_miss_ms`, `preload_rank` (hàm `plan_token_estimate`).

**Việc tiếp (chưa code):** lịch trình IO chồng thật trong `Session` để tiến tới \(T_{\mathrm{lower}}\); quantization theo Định lý 7 DINH_LY_THOI_GIAN (tỉ lệ \(b\)) khi chọn dtype planner.