# Định lý truyền tham số

Một token chỉ phụ thuộc một tập con của file trọng số. Chuyển phần ngoài tập đó không đổi logits. Lõi phải đọc đúng tập đó từ RAM, nên token/giây không vượt quá băng thông RAM chia cho kích thước tập. `gather_rows` bỏ phần bảng không được chọn. `support_bytes_per_token` là kích thước tập đó.

## 1. Giá của một token

Gọi \(\theta\) là toàn bộ tham số trong file, \(x\) là token cùng trạng thái đang có, \(f(x,\theta)\) là logits. Tọa độ \(i\) nằm trong giá \(S(x)\) khi tồn tại một thay đổi của riêng \(\theta_i\) làm đổi \(f(x,\cdot)\).

Với đồ thị decode đúng như kế hoạch Qwen4, \(S(x)\) gồm:

- mọi trọng số của GEMV dày đang chạy, vì từng trọng số được nhân đúng một lần (khi phần tử tương ứng của vector đầu vào khác 0, xem mục 2);
- expert mà router gán hệ số khác 0, tức đúng top-k mỗi lớp, cộng shared expert;
- một hàng `token_embd`, không phải cả bảng;
- các hàng n-gram có chỉ số phân biệt, không phải 10 triệu hàng;
- không gồm tensor MTP, vision, expert không được chọn, và hàng không được gather.

Hệ số của expert ngoài top-k trong tổng MoE là 0 đúng bằng cấu trúc, không phải xấp xỉ. Đạo hàm của logits theo các trọng số đó là 0. Chúng không thuộc \(S(x)\).

## 2. GEMV dày không bớt được trọng số bằng cách chia khối

Xét \(y = Wx\) với \(W\) cỡ \(m \times n\) và \(x_j \ne 0\) với mọi \(j\). Phần tử \(w_{ij}\) xuất hiện đúng một lần, trong số hạng \(w_{ij} x_j\) của \(y_i\). Đổi \(w_{ij}\) thì \(y_i\) đổi. Mọi thuật toán cho đúng \(y\) với mọi \(W\) đều phải đọc cả \(mn\) trọng số.

Chia khối, đổi thứ tự nhân, hay giữ \(x\) trong cache không giảm số trọng số phải chuyển. Cache chỉ tái sử dụng activation. Đây là trường hợp GEMV của cận bộ nhớ hai tầng: không có tái sử dụng trọng số thì số byte chuyển từ bộ nhớ chậm ít nhất là số byte của \(W\).

Hệ quả: token/giây của một GEMV đúng không vượt băng thông của đường mà lõi dùng để đọc \(W\).

## 3. Hai tầng và token/giây

Lõi nạp từ RAM. Byte đã nằm trong RAM chỉ đi một chặng. Byte chưa nằm sẵn đi SSD vào một buffer, rồi lõi vẫn đọc buffer đó từ RAM.

Gọi \(|S|\) là số byte của giá, \(W_{\mathrm{fill}}\) là phần của \(S\) chưa nằm sẵn. Với \(B_{\mathrm{ssd}} \le B_{\mathrm{ram}}\):

\[
T \ge \max\left(\frac{|S|}{B_{\mathrm{ram}}}, \frac{W_{\mathrm{fill}}}{B_{\mathrm{ssd}}}\right), \qquad \tau = \frac{1}{T} \le \frac{B_{\mathrm{ram}}}{|S|}.
\]

Cận thứ nhất vì lõi đọc hết \(S\). Cận thứ hai vì phần fill phải tới từ SSD.

**Giả định của cận.** (i) Mỗi lượt forward cho ra **một** token. Speculative decoding, MTP hay batch dùng một lần đọc trọng số cho nhiều token, nên khi đó \(\tau \le B_{\mathrm{ram}}/|S|\) chỉ đúng tính trên mỗi **lượt**, không phải mỗi token xuất ra. (ii) DMA từ SSD cũng ghi \(W_{\mathrm{fill}}\) byte vào RAM, nên bus RAM thật chở \(|S| + W_{\mathrm{fill}}\) byte. Phần này nhỏ khi \(B_{\mathrm{ssd}} \ll B_{\mathrm{ram}}\) và được bỏ qua ở đây. (iii) Cận \(\max\) xét cả token. Expert lớp \(\ell\) chỉ biết sau router lớp \(\ell\) (mục 4), nên phần SSD của lớp \(\ell\) chỉ chồng được với phần RAM chạy sau router đó. Cận theo từng lớp chặt hơn và chưa được viết ở đây.

Khi hai chặng xếp nối tiếp,

\[
T_{\mathrm{seq}} = \frac{|S|}{B_{\mathrm{ram}}} + \frac{W_{\mathrm{fill}}}{B_{\mathrm{ssd}}}.
\]

Một miss expert vì thế không đổi \(|S|\): expert đó vẫn bị lõi đọc. Miss chỉ tăng \(W_{\mathrm{fill}}\) thêm \(E\). So với bản đã nằm trong RAM, mỗi miss cộng thêm \(E/B_{\mathrm{ssd}}\), không thay cho chặng RAM.

`hierarchy_transfer` tách hai số này. `hierarchy_lower_nanos` là cận \(\max\). `hierarchy_sequential_nanos` là tổng. Mô hình `token_traffic` cũ vẫn dùng khi so một slot với một hàng: ở đó hit và miss được xem như hai thiết bị thay nhau.

## 4. Thứ tự chuyển

Chỉ số 16 hàng n-gram là hàm của token \(t, t-1, t-2\). Chúng không phụ thuộc hidden state, nên lệnh đọc phát được trước layer 0.

Tập expert lớp \(\ell\) là hàm của router lớp \(\ell\), và router phụ thuộc hidden state. Đọc expert trước router thì hoặc phải chờ, hoặc phải đọc một tập lớn hơn \(S(x)\). Phần đọc thừa nằm ngoài giá. Lịch **ít byte nhất** là: router trên trọng số resident, rồi chuyển đúng top-k.

Ít byte nhất không đồng nghĩa nhanh nhất. Prefetch theo dự đoán đọc thừa byte nhưng có thể giấu độ trễ SSD sau phần tính dày, khi SSD đang rảnh và dự đoán đủ trúng. Hai lịch được so bằng thời gian đo được.

Hàng lặp trong một lần gather có cùng tọa độ trong \(S(x)\). Chuyển lần thứ hai không đổi \(f\). `gather_rows` đọc mỗi chỉ số một lần và chép vào các chỗ lặp.

## 5. Phần đã lược trong runtime

`llmk plan` in `support_bytes_per_token` bằng resident đọc trọn, cộng hàng embedding và n-gram được chọn, cộng expert được router chọn. Cả bảng embedding và các expert không được chọn không có trong số này. `gather_rows` thực hiện vế hàng: byte đi từ thiết bị bằng số hàng phân biệt nhân kích thước hàng.
