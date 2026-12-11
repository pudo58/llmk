# Định lý ngân sách cache MoE trong trường hợp xấu nhất

Định lý trả lời câu hỏi của bộ lập kế hoạch: cần giữ cố định ít nhất bao nhiêu khối trọng số trong RAM để dù router chọn nhóm expert nào, một token vẫn lấy được ít nhất một lượng dữ liệu đã đặt từ RAM? Công thức dưới đây được xây dựng cho [kế hoạch kernel MoE 80B](KE_HOACH_KERNEL_MOE_80B.md). Chứng minh dùng thống kê thứ tự, tính nguyên của số khối và phép chia có dư.

## 1. Mô hình

- Có $L$ lớp chạy trên CPU. Mỗi lớp có $n$ routed expert. Mỗi expert gồm $t$ khối trọng số cùng cỡ $s$ byte.
- Khi sinh một token, router chọn đúng $k$ expert khác nhau ở mỗi lớp, với $1\le k\le n$. Phép bảo đảm xét mọi tổ hợp top-k qua các lớp.
- Bộ lập kế hoạch giữ cố định một số khối trong RAM trước khi token đến. Khi xét trường hợp xấu nhất, chỉ tính các khối đã giữ cố định. Mỗi khối còn thiếu được tính một lần vào lượng dữ liệu expert cần đọc.

Lượng RAM trong định lý dành cho các khối giữ cố định, sau khi đã dành chỗ cho trọng số dùng chung, trạng thái phiên, vùng tính và bộ đệm I/O.

## 2. Phát biểu

Cho $G$ là số khối muốn bảo đảm có sẵn trong RAM cho **mỗi token**, với $0\le G\le Lkt$. Số khối tối thiểu phải giữ trong RAM là

$$
B_{\min}(G)=G+(n-k)\left\lceil\frac{G}{k}\right\rceil.
$$

Mỗi token cần $Lkt$ khối expert. Với ngân sách $B=qn+r$, $0\le r<n$ và $0\le B\le Lnt$, lượng dữ liệu phải đọc lớn nhất sau khi bố trí RAM tối ưu là

$$
D_{\max}^{\star}(B)=s\left[Lkt-kq-\max(0,r-(n-k))\right].
$$

## 3. Chứng minh

**Cận dưới.** Xét một lớp $\ell$. Sắp các expert theo số khối được giữ trong RAM, từ ít tới nhiều. Gọi $g_\ell$ là tổng số khối của $k$ expert đầu tiên. Router có thể chọn chính nhóm đó, nên $g_\ell$ là số khối có sẵn ít nhất mà lớp bảo đảm được.

Expert đứng thứ $k$ phải có ít nhất $\lceil g_\ell/k\rceil$ khối. Nó có số khối lớn nhất trong $k$ expert đầu tiên, nên số khối của nó ít nhất bằng trung bình làm tròn lên. Mỗi expert trong $n-k$ expert còn lại cũng phải có ít nhất bằng số đó. Vì vậy, số khối giữ trong RAM của lớp $\ell$ thỏa

$$
B_\ell\ge g_\ell+(n-k)\left\lceil\frac{g_\ell}{k}\right\rceil.
$$

Đặt $g=\sum_\ell g_\ell$. Tổng các trần số nguyên luôn lớn hơn hoặc bằng trần của tổng, vì tổng các trần là một số nguyên lớn hơn hoặc bằng tổng ban đầu. Cộng qua các lớp thu được

$$
B\ge g+(n-k)\left\lceil\frac{g}{k}\right\rceil.
$$

Muốn bảo đảm $G$ cho mọi tổ hợp lựa chọn thì $g\ge G$. Do vế phải tăng theo $g$, mọi cách bố trí đều cần ít nhất $B_{\min}(G)$ khối.

**Cách bố trí đạt cận.** Viết $G=ak+u$ với $0\le u<k$. Một vòng gồm việc giữ thêm một khối cho **mọi expert của một lớp**. Một vòng tốn $n$ khối RAM và bảo đảm mọi nhóm top-k của lớp gặp thêm đúng $k$ khối. Dùng $a$ vòng đầy đủ, mỗi lớp tối đa $t$ vòng.

Nếu $u>0$, chọn một lớp còn chỗ cho một vòng nữa và giữ thêm một khối ở $n-k+u$ expert của lớp đó. Chỉ còn $k-u$ expert ngoài nhóm được cấp thêm. Vì router chọn $k$ expert khác nhau, nó buộc phải lấy ít nhất $u$ expert trong nhóm được cấp thêm. Tổng bảo đảm là $ak+u=G$. Ngân sách đã dùng là $an$ khi $u=0$, và $an+n-k+u$ khi $u>0$. Hai trường hợp đều đúng bằng $B_{\min}(G)$, nên cận dưới đạt được.

**Đổi từ mục tiêu sang ngân sách.** Với $B=qn+r$, có đủ ngân sách cho $q$ vòng đầy đủ. Phần dư $r$ bảo đảm thêm được $u$ khối khi $r\ge n-k+u$. Do đó mức bảo đảm lớn nhất là $kq+\max(0,r-(n-k))$. Lấy tổng số khối mỗi token trừ số khối bảo đảm sẵn có rồi nhân với $s$ cho ra công thức lượng đọc. □

## 4. Áp dụng cho kernel 80B

Qwen3-Next-80B có 512 routed expert mỗi lớp và router chọn 10. Theo định dạng đang đề xuất, mỗi expert gồm bốn khối 432 KiB. Xét cấu hình 6 lớp đã nằm trọn trên GPU, còn 42 lớp thuộc CPU. [Cấu hình Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json)

| Cách giữ cố định | RAM chỉ tính phần giữ cố định | Lượng đọc expert xấu nhất |
|---|---:|---:|
| Chưa giữ khối nào | 0 | 708,75 MiB/token |
| Giữ 1 khối ở mỗi expert CPU | **8,859 GiB** | **531,56 MiB/token** |
| Giữ 2 khối ở mỗi expert CPU | 17,719 GiB | 354,38 MiB/token |

Hàng thứ hai đạt **giới hạn tốt nhất có thể** với đúng ngân sách 8,859 GiB. Một vòng đầy đủ ở cả 42 lớp bảo đảm 420 khối/token. Phát biểu của định lý cũng chứng minh rằng muốn bảo đảm giảm 25% lượng đọc trong tình huống xấu nhất thì không thể dùng ít RAM cố định hơn con số đó, theo các giả thiết trên.

Phần dư có một ngưỡng đáng chú ý. Khi đã giữ 1 khối ở mỗi expert, thêm 256 khối vào vùng giữ cố định tốn **108 MiB** mà vẫn chưa cải thiện được giới hạn xấu nhất. Để bảo đảm thêm đúng một khối, mức tối thiểu là $512-10+1=503$ khối, tức **212,20 MiB**. Có thể đạt cận bằng cách giữ khối thứ hai của 503 expert trong cùng một lớp. Với ngân sách dư dưới ngưỡng này, planner có thể giao phần dư cho LRU để khai thác tần suất dùng thực tế.

### Cách đưa vào planner

1. Tính số khối cần có sẵn $G$ từ giới hạn MiB/token do người dùng chọn. Lấy $Lkt$ trừ số khối được phép đọc, rồi giới hạn $G$ trong miền hợp lệ.
2. Dùng $B_{\min}(G)\times s$ để quyết định ngân sách. Nếu không đủ, xuất mức đọc thấp nhất có thể bảo đảm với RAM hiện có.
3. Rải các vòng đầy đủ qua các lớp khi có thể để tránh dồn toàn bộ lượt chờ vào một nhóm lớp. Mỗi expert giữ các khối liên tiếp từ đầu, để phần thiếu phía sau vẫn đọc được bằng một vùng liên tục. Bố trí đủ ngân sách bảo đảm trước, rồi cấp phần còn lại cho cache thích nghi.

**Phạm vi của bảo đảm.** Kết quả tính byte trọng số được yêu cầu. Băng thông, độ sâu hàng đợi, chi phí mỗi lượt đọc, đọc bù của filesystem và mức chồng lấp với CPU quyết định độ trễ. Router thực tế cũng có thể chỉ tạo một phần các tổ hợp được mô hình cho phép. Vì thế planner có thể dùng công thức làm cận dự phòng và dùng trace để chọn cấu hình nhanh trong thực tế.

**Kiểm tra độc lập.** Ngoài chứng minh, đã vét cạn mọi cách pin một lớp với 1–5 expert và 1–4 khối/expert, rồi tổ hợp các lớp bằng quy hoạch động với 1–3 lớp và mọi $k$ hợp lệ. Công thức theo ngân sách khớp **3.480 trường hợp**. Công thức theo mục tiêu cũng được đối chiếu trong cùng các miền tham số.
