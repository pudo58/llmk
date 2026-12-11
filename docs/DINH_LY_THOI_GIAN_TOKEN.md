# Định lý thời gian một token

Thời gian một token là byte đọc từ RAM chia cho băng thông RAM, cộng byte đọc từ SSD chia cho băng thông SSD. Spare RAM dùng để mua hit expert trước. Với Qwen4-35B-A3B bản Q4_K, một slot expert thắng việc cache đủ 16 hàng n-gram của token khi slot đó trúng dày hơn một lần mỗi 27 token. Slot LRU không được trừ vào lượng đọc xấu nhất: chỉ khối đã ghim, và không bị đẩy ra trước router, mới vào công thức trong [định lý cache](DINH_LY_CACHE_MOE.md).

Các hàm thuần nằm ở `crates/llmk-core/src/plan/perf.rs` và được xuất từ `llmk_core`. `llmk plan` chạy `probe` và in ước lượng qua `plan_token_estimate` (xem `DINH_LY_TOI_UU.md`).

## 1. Định nghĩa

Băng thông \(B_{\mathrm{ram}}\) và \(B_{\mathrm{ssd}}\) là byte/giây đo được, coi là hằng trong lúc đọc đúng tập đang xét. Nếu nạp thêm làm \(B_{\mathrm{ram}}\) giảm thì đo lại rồi thay số.

Một token đã định tuyến có:

- \(W_{\mathrm{hot}}\): byte luôn đọc từ RAM mỗi token, gồm attention, DeltaNet, router, shared expert, norm, LM head và trạng thái phiên. Không gồm cả bảng embedding token (`Gather`) hay cả bảng n-gram; những phần đó chỉ đóng góp qua hàng đã chọn (mục 11 và `row_bytes_per_token` trong `llmk plan`).
- \(A\): số expert đã định tuyến phải đọc. Qwen4-35B-A3B có \(A = 40 \times 8 = 320\).
- \(E\): byte của một expert.
- \(N\): byte n-gram của token, tối đa 16 hàng.
- \(M\): số expert trong \(A\) lần đọc bị trượt. Hit là \(A-M\).

Lượng đọc:

\[
W_{\mathrm{ram}}(M) = W_{\mathrm{hot}} + (A-M)E, \qquad W_{\mathrm{ssd}}(M) = N + ME.
\]

Thời gian, khi hai thiết bị không che nhau:

\[
T(M) = \frac{W_{\mathrm{ram}}(M)}{B_{\mathrm{ram}}} + \frac{W_{\mathrm{ssd}}(M)}{B_{\mathrm{ssd}}}.
\]

GEMV dùng hai phép tính trên mỗi trọng số và đọc trọng số đó một lần. Kiểu lượng tử có \(b\) byte mỗi trọng số. Kernel kẹt băng thông khi

\[
\frac{2 B_{\mathrm{ram}}}{b} < P,
\]

với \(P\) là đỉnh FLOP/giây của các lõi đang chạy GEMV. Điều kiện này chỉ đếm 2 phép tính mỗi trọng số. Giải lượng tử (tách nibble, nhân scale, trừ min của Q4_K) tốn thêm nhiều lệnh mỗi trọng số. Nên thay \(2\) bằng số lệnh thật trên mỗi trọng số của kernel đang dùng, hoặc đo trực tiếp. Kernel scalar một luồng hiện tại kẹt ở phần tính, chưa kẹt băng thông, nên các mục dựa trên băng thông dưới đây mô tả chế độ mà kernel SIMD nhiều luồng mới đạt tới. Cộng expert theo id tăng dần, nên đổi lịch đọc không đổi tổng. Điều đó cho phép phát lệnh SSD trong lúc RAM vẫn bận, mà logits giữ nguyên.

## 2. Miss trong mô hình thay thiết bị (`token_traffic`)

Các đẳng thức mục 1–2 và mục 10–11 dùng mô hình **thay thiết bị**: hit expert đọc RAM, miss expert đọc SSD *thay cho* cùng byte đó trên RAM. Dùng khi so một slot expert với một hàng n-gram và khi tính `misses_matching_preload`.

Khi lõi đã nạp vào buffer rồi CPU đọc từ RAM (runtime thật), dùng `hierarchy_transfer` trong [định lý truyền tham số](DINH_LY_TRUYEN_THAM_SO.md): miss **cộng** \(E/B_{\mathrm{ssd}}\), không thay cho chặng RAM.

Trong mô hình thay thiết bị, khi \(B_{\mathrm{ssd}} < B_{\mathrm{ram}}\):

\[
T(M+1)-T(M) = E\left(\frac{1}{B_{\mathrm{ssd}}}-\frac{1}{B_{\mathrm{ram}}}\right).
\]

Hiệu không đổi. Dấu của hiệu là dấu của \(B_{\mathrm{ram}}-B_{\mathrm{ssd}}\).

Vì vậy, với một trần thời gian \(T^\star\), tập các \(M\) thỏa \(T(M)\le T^\star\) có một trong hai dạng. Khi \(B_{\mathrm{ssd}}\le B_{\mathrm{ram}}\), tập đó là \(0,1,\ldots,M^\star\) nếu \(M=0\) còn kịp, và rỗng nếu không. Khi \(B_{\mathrm{ssd}}>B_{\mathrm{ram}}\), tập đó là \(M^\star,\ldots,A\) nếu \(M=A\) còn kịp.

`feasible_misses` trả khoảng đó. So sánh dùng số hữu tỉ, không làm tròn. `token_nanos` chỉ để in, mỗi thiết bị làm tròn lên tới nano giây.

## 3. Nạp hết expert khi phần đó vừa RAM

Nếu tổng byte expert không vượt spare và \(B_{\mathrm{ram}}>B_{\mathrm{ssd}}\), chính sách nạp hết đạt \(M=0\) và mọi chính sách còn miss đều chậm hơn. Khi hai băng thông bằng nhau, miss không đổi \(T\). Khi SSD nhanh hơn RAM, nạp vào RAM làm chậm. Khi tổng expert lớn hơn spare, nạp hết không nằm trong các chính sách xét được.

`preload_rank` trả bốn trường hợp này. Nhánh `Preload` của `decide` trùng trường hợp thứ nhất trên máy đang đo, vì SSD chậm hơn RAM.

## 4. Slot expert và cache n-gram

Mỗi token xin tối đa 16 hàng n-gram, nên mọi cache hàng bỏ được nhiều nhất \(N\) byte SSD của token đó.

Một slot expert trúng \(h\) lần trong token thì bỏ \(hE\) byte SSD expert, và đổi chúng thành đọc RAM. Hai khoản cùng đi từ file trên SSD, nên cùng một hệ số \(1/B_{\mathrm{ssd}}-1/B_{\mathrm{ram}}\). So thời gian quy về so byte:

\[
hE \gtrless N.
\]

Ngưỡng là \(h = N/E\). Slot tốt hơn cache đủ 16 hàng khi \(h\) lớn hơn ngưỡng.

Kết luận chỉ đi **một chiều**. \(N\) là mức tiết kiệm tối đa của *mọi* cache hàng, nên \(hE > N\) đủ để slot thắng. Khi \(hE \le N\), slot chưa chắc thua: \(E\) byte RAM giao cho cache hàng chỉ tiết kiệm phần hàng thực sự trúng trong \(E\) byte đó, thường ít hơn \(N\) nhiều. Muốn quyết định ở biên phải so \(hE\) với số byte SSD n-gram mà thêm \(E\) byte cache giảm được, đo trên trace. Phép so này đúng ở cả mô hình thay thiết bị và mô hình phân cấp, vì hai vế có cùng hệ số trên mỗi byte SSD.

Với expert SwiGLU ba ma trận \(512\times 2048\) và khối Q4_K 144 byte cho 256 trọng số:

\[
E = 3 \times 512 \times 2048 \times \frac{144}{256} = 1\,769\,472.
\]

Hàng n-gram BF16, hidden 2048:

\[
N = 16 \times 2048 \times 2 = 65\,536, \qquad \frac{N}{E} = \frac{1}{27}.
\]

Slot phải trúng dày hơn một lần mỗi 27 token thì mới đáng lấy RAM khỏi phần có thể giữ hàng n-gram. Bảng n-gram trong file Q4 nhỏ hơn bản BF16 này, nên \(N\) thực tế nhỏ hơn và ngưỡng còn thấp hơn.

Byte spare không đủ mua thêm một slot thì không mua được hit expert. Phần dư đó mới vào cache hàng. `decide` đang để `ngram_cache_bytes = spare - slots × E`, đúng với câu này.

## 5. Khi nào lần đọc SSD biến mất khỏi đồng hồ

Che hết thời gian SSD khi phần RAM đang chạy cùng lúc đủ dài:

\[
\frac{W_{\mathrm{ssd}}}{B_{\mathrm{ssd}}} \le \frac{W_{\mathrm{ram}}}{B_{\mathrm{ram}}} \iff W_{\mathrm{ssd}} B_{\mathrm{ram}} \le W_{\mathrm{ram}} B_{\mathrm{ssd}}.
\]

Một expert đã nằm trong RAM, cùng cỡ \(E\), chỉ tạo được khoảng chồng \(E/B_{\mathrm{ram}}\). Lần đọc SSD của expert khác tốn \(E/B_{\mathrm{ssd}}\). RAM nhanh hơn thì một expert resident không che hết một expert SSD.

Áp vào 320 expert Q4_K, \(W_{\mathrm{ssd}} = 320E = 566\,231\,040\) byte, \(B_{\mathrm{ram}} = 15\) GiB/s và \(B_{\mathrm{ssd}} = 1742\) MiB/s. Muốn che hết phải có \(4\,992\,714\,567\) byte RAM đang được đọc cùng lúc, tức 4,65 GiB. Riêng khoản expert trượt, chưa cộng \(W_{\mathrm{hot}}\) và \(N\), trần tốc độ là

\[
\frac{1742 \times 2^{20}}{566\,231\,040} = 3{,}23 \text{ token/giây}.
\]

`ssd_fully_hidden` và `ram_bytes_to_hide` kiểm tra điều kiện này.

Điều kiện trên là điều kiện **cần**, chưa phải điều kiện đủ. Nó so tổng cả token. Miss của lớp \(\ell\) chỉ biết sau router lớp \(\ell\), nên chỉ chồng được với phần RAM chạy sau router đó: phần expert trúng và shared expert của lớp \(\ell\), cùng các lớp sau nếu lịch cho phép. Muốn điều kiện đủ phải xét từng lớp.

Hai băng thông trong ví dụ là số đo của một máy. \(B_{\mathrm{ram}} = 15\) GiB/s nhiều khả năng là số đo một luồng của `llmk probe`. RAM hai kênh đọc nhiều luồng thường đạt vài chục GB/s. Khi probe đổi, tính lại các con số ở mục này và mục 10.

## 6. LRU không làm giảm lượng đọc xấu nhất

Router nhìn thấy cache rồi chọn expert nằm ngoài cache. Lớp \(\ell\) đang giữ \(c_\ell\) expert thì số miss xấu nhất của lớp là \(\min(k, n-c_\ell)\). Khi \(c_\ell \le n-k\) ở mọi lớp, miss của token là \(A\). Cách xếp đó tồn tại khi tổng slot \(S \le L(n-k)\).

Công thức \(D_{\max}\) chỉ đứng khi các khối được giữ trước token và không bị đẩy ra trước khi router chạy. LRU đẩy slot đang rảnh, nên số slot LRU không được trừ vào \(D_{\max}\). `pinned_traffic` lấy byte miss từ `worst_case_read_bytes`, cộng vào SSD, và cộng phần expert đã ghim vào RAM.

## 7. Đổi kiểu lượng tử khi còn kẹt băng thông

Cùng một tập trọng số, byte đọc tỷ lệ với \(b\). Khi định lý mục 1 kết luận kernel kẹt băng thông và toàn bộ byte đi trên một thiết bị, token/giây tỷ lệ nghịch với \(b\).

Tỷ số token/giây của Q4_K trên các kiểu sau, lấy từ kích thước khối GGUF:

| Kiểu kia | Byte / trọng số | Q4_K nhanh hơn |
|---|---:|---:|
| Q8_0 | 34/32 | 17/9 |
| Q6_K | 210/256 | 35/24 |
| Q5_0 | 22/32 | 11/9 |
| BF16 | 2/1 | 32/9 |

`quant_speed_ratio` và `bandwidth_bound` tính hai vế này. Tỷ số không áp vào expert đang trượt SSD nếu đổi kiểu làm \(E\) đổi mà \(M\) không đổi theo cùng tỷ lệ: lúc đó phải tính lại \(T(M)\), không nhân tỷ số.

## 8. Thêm luồng đọc

Gọi \(\Theta(n)\) là thông lượng đọc thẳng với \(n\) luồng. Nếu \(\Theta(1) \ge (1-\varepsilon)\max_n \Theta(n)\) thì luồng thứ hai trở đi chỉ thêm tối đa phần \(\varepsilon\). `one_reader_covers` nhận \(\Theta(1)\), \(\max \Theta\) và \(\varepsilon\) theo phần triệu. Nó không gắn sẵn kết quả bench. Bench expert của máy này bão hòa từ một luồng, nên \(\varepsilon\) nhỏ và một luồng đọc là đủ.

## 9. Chỗ nối vào planner

1. Lấy \(B_{\mathrm{ram}}\) từ `llmk probe`, \(B_{\mathrm{ssd}}\) từ lần đọc thẳng cùng cỡ một expert.
2. Lấy \(W_{\mathrm{hot}}\) từ phần resident của `llmk plan`, \(E\) từ `moe_expert_bytes` đúng kiểu trong file, \(N\) từ 16 hàng của tensor n-gram.
3. `preload_rank` xác nhận nhánh nạp hết. Hết chỗ thì `feasible_misses` cho biết còn được trượt bao nhiêu expert để giữ một trần token/giây.
4. Trace router sau này so \(h\) của slot biên với `hits_to_beat_ngram`. Trên ngưỡng thì giữ expert. Dưới ngưỡng thì chưa kết luận: so tiếp \(hE\) với lượng byte n-gram mà \(E\) byte cache hàng thực sự giảm được trên cùng trace (mục 4).
5. `misses_matching_preload` cho biết được bỏ bao nhiêu lượt expert khỏi RAM mà thời gian chồng vẫn bằng lúc những lượt đó đọc từ RAM.

## 10. Giữ ít trọng số hơn, tốc độ không đổi

Gọi \(U_t\) là byte thực sự đọc để sinh token \(t\), \(C\) là byte đang nằm trong RAM. Tốc độ chỉ phụ thuộc \(U_t \cap C\) và \(U_t \setminus C\). Byte nằm trong \(C \setminus U_t\) chiếm chỗ và không đổi \(T\).

Khi hai lần đọc xếp nối tiếp và \(B_{\mathrm{ram}} > B_{\mathrm{ssd}}\):

\[
U_t \cap C = U_t \cap C' \text{ với mọi token } t \implies T(C) = T(C').
\]

Chiều ngược lại không đúng: \(T\) chỉ phụ thuộc **kích thước** \(|U_t \cap C|\) và \(|U_t \setminus C|\), nên hai tập khác nhau có cùng kích thước giao vẫn cho cùng \(T\).

Tập nhỏ nhất cùng tốc độ là phần hợp các byte đã đọc:

\[
C_{\min} = \bigcup_t U_t.
\]

Với expert, bảng đủ có \(L n = 40 \times 256 = 10\,240\) expert, tức \(10\,240 E = 18\,119\,393\,280\) byte. Một token đọc \(A = 320\) expert, \(320 E = 566\,231\,040\) byte. Bỏ \(9\,920\) expert không được chọn thì RAM expert giảm \(17\,553\,162\,240\) byte và \(T\) giữ nguyên, với điều kiện 320 expert của token đó có mặt trong \(C\) trước khi GEMV của chúng chạy. Router chạy xong mới biết 320 expert này là expert nào.

Con số này chỉ đúng cho **một** token và với một bộ biết trước router. Trên một đoạn văn dài, \(C_{\min} = \bigcup_t U_t\) tiến dần tới toàn bộ expert, nên mục này không cho phép giữ ít expert hơn trong thực tế. Giá trị thực của nó là định nghĩa giới hạn: mọi chính sách cache chỉ có thể tiến gần tới \(C_{\min}\) bằng dự đoán hoặc tần suất.

Mỗi expert đang dùng mà bị chuyển sang SSD, khi chưa chồng I/O, làm tăng

\[
\Delta T = E\left(\frac{1}{B_{\mathrm{ssd}}} - \frac{1}{B_{\mathrm{ram}}}\right).
\]

Trên \(B_{\mathrm{ram}} = 15\) GiB/s và \(B_{\mathrm{ssd}} = 1742\) MiB/s, một expert Q4_K thêm khoảng 0,86 ms.

Khi lần đọc SSD chạy cùng lúc với lần đọc RAM, có thêm một khoảng slack. Thời gian nạp hết expert từ RAM là \((W_{\mathrm{hot}} + AE) / B_{\mathrm{ram}}\). Sau khi chuyển \(M\) lượt sang SSD:

\[
T_{\parallel}(M) = \max\left( \frac{W_{\mathrm{hot}}+(A-M)E}{B_{\mathrm{ram}}}, \frac{N+ME}{B_{\mathrm{ssd}}} \right).
\]

\(T_{\parallel}(M)\) không vượt thời gian nạp hết khi

\[
M \le M^\star = \left\lfloor \frac{ B_{\mathrm{ssd}}(W_{\mathrm{hot}}+AE) - B_{\mathrm{ram}} N }{ E\, B_{\mathrm{ram}} } \right\rfloor.
\]

Byte expert còn phải nằm trong RAM:

\[
R_{\mathrm{expert}} = (A - M^\star)\, E.
\]

Với \(W_{\mathrm{hot}} = 0\), \(N = 65\,536\), \(E = 1\,769\,472\), \(A = 320\) và hai băng thông ở trên, \(M^\star = 36\) và \(R_{\mathrm{expert}} = 502\,530\,048\) byte. Slack này chỉ bỏ được 36 trong 320 lượt của chính token đó. Ví dụ đặt \(W_{\mathrm{hot}} = 0\) nên \(M^\star\) nhỏ hơn thực tế. Tử số tăng thêm \(B_{\mathrm{ssd}} W_{\mathrm{hot}}\), nên với attention, DeltaNet, shared expert và LM head thật, \(M^\star\) lớn hơn. Công thức \(T_{\parallel}\) ở đây dùng mô hình thay thiết bị và giả sử chồng trên cả token, nên nó là cận lạc quan theo [Định lý 3](DINH_LY_TOI_UU.md). Khoản lớn vẫn là 9.920 expert không được chọn. `misses_matching_preload` và `expert_ram_matching_preload` tính \(M^\star\) và \(R_{\mathrm{expert}}\).

## 11. Bảng tra theo hàng không được tính vào \(W_{\mathrm{hot}}\)

Công thức cũ gộp mọi tensor không phải expert vào \(W_{\mathrm{hot}}\). Embedding token chỉ đọc một hàng. Gọi \(B_{\mathrm{table}}\) là cả bảng, \(b_{\mathrm{row}}\) là một hàng, trục cuối là chiều gather của ggml. Byte mỗi token là

\[
b_{\mathrm{row}}\times\min(\text{số hàng cần}, \text{độ dài trục}).
\]

N-gram cần 16 hàng. Embedding token cần 1 hàng. Q4_K, vocab 248.320, hidden 2.048: một hàng embedding là 1.152 byte, cả bảng là hàng đó nhân 248.320.

Ghim cả bảng để khỏi đọc một hàng làm mất \(\lfloor B_{\mathrm{table}}/E\rfloor\) slot expert. Một slot trúng dày hơn \(b_{\mathrm{row}}/E\) lần mỗi token đã giảm nhiều byte SSD hơn cả hàng đó. Với hàng 1.152 byte và \(E = 1\,769\,472\), ngưỡng là \(1/1\,536\) lần mỗi token. Planner xếp tensor `token_embd` vào lớp gather: không cộng vào phần resident, cộng \(b_{\mathrm{row}}\) vào byte SSD của token. `token_traffic` và `gathered_bytes` tính lượng đọc sau khi tách. `output.weight` vẫn resident vì logits đọc cả ma trận.
