# Nhớ thói quen

`llmk api` nhớ mỗi loại câu hỏi hay dùng expert nào. Gặp câu hỏi tương tự, nó đưa sẵn những expert đó lên card, nên viết nhanh hơn khoảng 5%. Tính năng tự bật, câu trả lời không bị ảnh hưởng ngoài sai khác số lẻ vốn có khi expert đổi chỗ tính.

## Kết quả

RTX 4060, Qwen4-35B-A3B Q4_K_M. Cho llmk trả lời 12 câu thuộc 12 chủ đề (kể chuyện, kinh tế, Python, nấu ăn, lịch sử, email, Rust, sức khoẻ, tiếng Anh, toán, du lịch, tóm tắt truyện), tắt đi mở lại, rồi hỏi 12 câu **khác** cùng các chủ đề đó, mỗi câu 220 token, `temperature` 0:

| | Không nhớ | Có nhớ |
| --- | ---: | ---: |
| Câu mới, chủ đề đã gặp, có [đọc trước](API.md#đọc-trước-lúc-gõ) như trang chat | 71,9 token/s | 75,5 token/s (+5%) |
| Như trên nhưng gửi thẳng qua API | 72,3 token/s | 73,8 token/s (+2,1%) |
| Chủ đề chưa gặp bao giờ (6 câu) | 71,2 token/s | 72,0 token/s |
| Câu nối tiếp trong cùng hội thoại (9 câu) | 71,7 token/s | 71,7 token/s |
| Hỏi lại gần giống câu vừa hỏi, trí nhớ chỉ có chủ đề khác | 76,2 token/s | 76,1 token/s |

Thời gian tới chữ đầu không đổi. Câu nối tiếp không lợi thêm vì card vốn đang giữ expert của câu trước. Hỏi thêm nhiều lần cũng không nhanh lên mãi: lần đầu gặp lại chủ đề đã được gần hết phần lợi.

## Vì sao có lợi

Card 8 GB giữ được khoảng một phần tư số expert. Mỗi token chọn 320 expert, trung bình khoảng 50 cái không có trên card. Đo trên 24 câu trả lời:

`ms mỗi token = 10,9 + 0,063 × số expert trượt` (hệ số tương quan 0,97)

Trước đây llmk chỉ biết các expert mà câu hỏi dùng. Câu trả lời dùng thêm nhiều expert khác, và phải trượt vài lần mới được đưa lên card. Mô phỏng trên router ghi lại từ model thật, số expert trượt mỗi token:

| Cách chọn expert lúc bắt đầu trả lời | Trượt |
| --- | ---: |
| Theo câu hỏi (cách cũ) | 47,6 |
| Thêm expert hay dùng nhất nói chung | 47,5 |
| Thêm expert của câu trả lời cũ cùng chủ đề | 37,4 |
| Biết trước cả câu trả lời (không đạt được) | 25,9 |

Dòng thứ hai là lý do phải nhớ theo loại câu hỏi: đếm chung mọi câu thì gần như không giúp gì.

## Cách làm

- **Dấu vết của câu hỏi** là số lần từng expert được chọn khi đọc câu hỏi, mờ dần theo token (`FADE`). Lùi về một mốc của hội thoại thì dấu vết cũng lùi theo.
- **Ghi nhớ.** Trả lời xong từ 64 token trở lên thì lưu một note: dấu vết câu hỏi và số lần chọn từng expert trong câu trả lời. Cả hai cùng giống một note cũ thì gộp vào đó. Tối đa 64 note, đầy thì bỏ note lâu không dùng nhất.
- **Nhận ra câu tương tự** bằng cosine giữa hai dấu vết, expert càng hiếm càng nặng cân. Câu đang hỏi cũng được đếm khi tính độ hiếm: nếu không, lúc mới có vài note thì câu nào cũng giống nhau vì chung mẫu chat. 12 trên 12 câu thử tìm đúng note cùng chủ đề. Càng giống thì càng tin note cũ; không giống note nào thì gần như theo cách cũ.
- **Dùng.** Lúc đọc trước, card đang rảnh, nên chép sẵn các expert được đoán (`warm_ahead`). Chỉ làm khi câu đã có 8 token (`GUESS_MIN`) và độ giống từ 0,42 trở lên (`SURE`): đoán sai thì đẩy mất expert của câu trước, bản thử đầu tiên viết chậm đi 11–15% vì vậy. Một phần mười chỗ dành cho expert vừa dùng ở câu trước (`LATELY`). Khi gửi thẳng thì không chép thêm gì để chữ đầu không chậm đi: chỉ xếp lại thứ tự giữ, và expert được đoán chỉ cần trượt hai lần trong 32 token là được lên card, thay vì ba lần trong 16 (`copy_plan/g1.rs`).

Các ngưỡng và số đo để chọn chúng nằm ở `llmk_consts::decoder::exp::habit`.

## File lưu

`MODEL.llmk-habit` nằm cạnh file model, tối đa 1,3 MB, ghi sau mỗi câu trả lời. File chỉ có số đếm expert, không có chữ nào của hội thoại; tuy vậy số đếm có thể gợi ý bạn hay hỏi về lĩnh vực nào. Xoá file là quên hết. `LLMK_HABIT=0` để tắt, hoặc đặt một đường dẫn để lưu chỗ khác.

llmk không nhớ khi chạy CPU, khi card chứa cả model, hoặc với `LLMK_DETERMINISTIC=1`. `run`, `bench` và `serve` không dùng tính năng này.

## Giới hạn

- Số đo ở trên là trên một máy, với các câu hỏi do mình soạn. Người dùng thật hỏi lộn xộn hơn nên lợi có thể ít hơn.
- Card nhỏ hơn hoặc lớn hơn chưa đo. Card giữ được càng nhiều expert thì phần lợi càng nhỏ.
