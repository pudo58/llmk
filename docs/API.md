# API chat

`llmk api` mở model một lần rồi phục vụ qua HTTP theo API chat của OpenAI. Giao diện chat hay thư viện nào cho đổi địa chỉ máy chủ OpenAI đều dùng được.

```powershell
llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --thinking off
```

Khi in ra `http://127.0.0.1:8080/v1` là dùng được. Ctrl+C để dừng.

## Trang chat

Mở `http://127.0.0.1:8080` trong trình duyệt để chat ngay, không cần cài gì thêm.

- Chữ hiện dần, bấm Dừng để ngắt. Ô "Suy nghĩ trước khi trả lời" bật thinking cho các câu sau; phần suy nghĩ thu gọn bên trên câu trả lời.
- Góc trên bên phải là số token của hội thoại trên giới hạn `--ctx`. Gần đầy thì bấm Chat mới.
- Hội thoại đang mở được lưu trong trình duyệt nên tải lại trang vẫn còn. Trang chỉ giữ một hội thoại, Chat mới sẽ xoá nó.
- Trang không gửi lại phần suy nghĩ của các câu cũ, để hội thoại đỡ tốn chỗ.
- Đang gõ hay vừa dán tài liệu thì llmk đọc trước, xem [Đọc trước lúc gõ](#đọc-trước-lúc-gõ). Dòng cạnh nút Gửi báo khi đọc xong đoạn dài, hoặc khi nội dung đã vượt giới hạn hội thoại.
- Model không tự biết mình chạy ở đâu, nên trang gửi kèm một đoạn `system` ở đầu mỗi hội thoại: đang chạy bằng llmk, tên file model, card, `--ctx` và ngày hôm nay. Câu đầu dài từ 60.000 chữ thì ngày nằm ở cuối câu đó và không có `--ctx`, để hôm khác vẫn dùng lại được phần đã đọc. Rê chuột lên tên model để xem nguyên văn. Đoạn này khoảng 170 token, đọc một lần ở câu đầu và giữ nguyên tới khi bấm Chat mới. Bên gọi API trực tiếp thì llmk không thêm gì.

| Cờ | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--port` | 8080 | Cổng. `0` để hệ điều hành chọn, đọc địa chỉ ở dòng in ra. |
| `--ctx` | tự chọn | Số token tối đa của cả hội thoại, gồm câu trả lời. Tự chọn là 32.768, hoặc 8.192 khi chạy CPU hay máy không nạp hết được model. Qwen4 trên card nhận tới 400.000 ([ngữ cảnh dài](NGU_CANH_DAI.md)). |
| `--thinking on\|off`, `--effort` | `on`, `high` | Dùng khi yêu cầu không nói gì về thinking. |

Các cờ chọn card và RAM giống `serve`.

## Gọi thử

```powershell
$cau = @{ messages = @(@{ role = "user"; content = "Xin chào" }) } | ConvertTo-Json -Depth 5
$tra = Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($cau))
$tra.choices[0].message.content
```

Với thư viện `openai` của Python:

```python
from openai import OpenAI

llm = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="khong-can")
for part in llm.chat.completions.create(
    model="llmk", stream=True, messages=[{"role": "user", "content": "Xin chào"}]
):
    print(part.choices[0].delta.content or "", end="", flush=True)
```

`model` và `api_key` điền gì cũng được: máy chủ chỉ có một model và không kiểm khoá. Trong các giao diện chat, đặt địa chỉ máy chủ là `http://127.0.0.1:8080/v1`. Giao diện chạy trong Docker trên cùng máy thì dùng `http://host.docker.internal:8080/v1`.

## Nhận gì, trả gì

| Đường dẫn | Việc |
| --- | --- |
| `POST /v1/chat/completions` | Trả lời hội thoại, cả câu một lần hoặc gửi dần (`"stream": true`). |
| `POST /v1/chat/read_ahead` | Đọc trước câu đang gõ, không trả lời. Đường dẫn riêng của llmk. |
| `GET /v1/models` | Tên model đang mở, `max_model_len` là giới hạn của một hội thoại, `device` là tên card hoặc `CPU`. |
| `GET /` | Trang chat. |
| `GET /health` | `{"status":"ok"}`. |

- `messages` nhận vai `system`, `developer`, `user`, `assistant`, `tool`. `content` là chuỗi hoặc các phần `text`. Mỗi lần phải gửi lại cả hội thoại, như API của OpenAI; phần trùng với yêu cầu trước không phải đọc lại, xem [Giữ hội thoại](#giữ-hội-thoại).
- `max_tokens`, `max_completion_tokens`, `stop`, `stream_options.include_usage` hoạt động như của OpenAI. Không đặt số token thì viết tới khi model dừng hoặc hết ngữ cảnh.
- Thinking: `reasoning_effort` (`none`, `low`, `medium`, `high`, `xhigh`) hoặc `enable_thinking` (đặt ngoài hay trong `chat_template_kwargs` đều được). Phần suy nghĩ nằm ở `reasoning_content`, tách khỏi `content`.
- `temperature` (0–2), `top_p` (0–1), `top_k` và `seed`: xem [Độ ngẫu nhiên](#độ-ngẫu-nhiên). `language_lock`: xem [Khoá chữ viết](#khoá-chữ-viết). Tham số chọn token khác, như `presence_penalty`, bị bỏ qua.
- `tools`, `tool_choice`, `parallel_tool_calls`: xem [Gọi tool](#gọi-tool).
- Ảnh, `n` khác 1, `logprobs` và `response_format` khác `text` thì báo lỗi 400 thay vì trả lời sai ý.

Lỗi có dạng `{"error": {"message": ..., "type": ..., "code": ...}}`. Hội thoại dài hơn ngữ cảnh thì `code` là `context_length_exceeded`.

## Gọi tool

Dùng như API của OpenAI: gửi `tools`, model trả `tool_calls` với `finish_reason` là `tool_calls`, bên gọi tự chạy tool rồi gửi lại kết quả bằng lượt `tool`. llmk không tự chạy tool nào. Mới có cho Qwen4.

```python
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Xem thời tiết của một thành phố",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
chat = [{"role": "user", "content": "Hà Nội có mưa không?"}]
hoi = llm.chat.completions.create(model="llmk", messages=chat, tools=tools).choices[0].message
chat.append(hoi)
for goi in hoi.tool_calls or []:
    chat.append({"role": "tool", "tool_call_id": goi.id, "content": '{"mưa": true}'})
print(llm.chat.completions.create(model="llmk", messages=chat, tools=tools).choices[0].message.content)
```

- **`tool_choice`**: `auto` (mặc định), `none`, `required`, hoặc tên một tool. Hai kiểu sau llmk viết sẵn phần mở đầu của lời gọi nên model chắc chắn gọi tool; bật suy nghĩ thì model nghĩ xong rồi mới gọi. `none` thì model không thấy tool nào.
- **`parallel_tool_calls: false`** dừng sau lời gọi đầu tiên.
- **`"stream": true`** gửi tên tool ngay khi biết, rồi gửi dần tham số. Giá trị kiểu chuỗi ra từng chữ, kiểu khác ra một lần khi đủ.
- **Kiểu của tham số** theo `parameters.properties`. Model viết `5` thì tham số khai báo `integer` ra số, khai báo `string` hoặc không khai báo ra chuỗi. llmk không ép model theo đúng schema: thiếu tham số hay sai kiểu vẫn có thể xảy ra, bên gọi phải tự kiểm. `strict` được chuyển cho model nhưng không có tác dụng ràng buộc.
- **Hết token giữa lời gọi** (`finish_reason` là `length`) thì JSON tham số bị cụt, như OpenAI.
- Khai báo tool nằm ở đầu hội thoại và tính vào ngữ cảnh. Công cụ viết code hay gửi vài nghìn token khai báo cùng nhiều file: hết chỗ thì mở `llmk api` với `--ctx` lớn hơn, ví dụ `--ctx 200000`.

Chữ trong khai báo, tham số và kết quả tool luôn được mã hoá như văn bản thường, nên nội dung một file hay trang web không giả được thẻ điều khiển của model. Nó vẫn có thể viết lời dụ model làm việc khác, nên tool nào có hậu quả thì bên gọi phải hỏi người dùng trước khi chạy.

`tool_prompts_match_the_reference_template` so từng token với prompt dựng bằng Jinja của llama.cpp trên template gốc trong GGUF. Phần đọc lời gọi ở `api/tools.rs` được thử với mọi cách cắt chữ giữa các token.

### OpenCode

Chạy `llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --ctx 131072`, rồi tạo `~/.config/opencode/opencode.json` (dùng cho mọi dự án) hoặc `opencode.json` trong thư mục dự án:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "llmk/Qwen4-35B-A3B-Q4_K_M",
  "providers": {
    "llmk": {
      "name": "llmk",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "headerTimeout": false,
        "chunkTimeout": false
      },
      "models": {
        "Qwen4-35B-A3B-Q4_K_M": {
          "name": "Qwen4 35B (llmk)",
          "limit": { "context": 131072, "output": 16384 },
          "capabilities": { "tools": true }
        }
      }
    }
  }
}
```

`limit.context` phải bằng `--ctx`: OpenCode dựa vào đó để tự rút gọn hội thoại. Hai dòng `Timeout` để OpenCode không bỏ cuộc khi llmk đang đọc tài liệu rất dài.

Đã thử ngày 24/12/2026 với `opencode-cli` 2.2.1 đi kèm bản desktop: tìm và sửa lỗi trong một file Python (30 giây), viết và chạy bốn unit test (31 giây), nối tiếp phiên đó để thêm kiểm tra đầu vào và hai test (20 giây). Lần đầu OpenCode gửi khoảng 9.800 token hướng dẫn và khai báo tool, đọc mất 10 giây; các bước sau chỉ đọc 16–220 token mới. OpenCode 1.x khai báo theo kiểu khác, chưa thử.

## Giới hạn

- **Bốn câu trả lời cùng lúc.** Yêu cầu thứ năm trở đi xếp hàng, tối đa 32 kết nối. Bên gọi đóng kết nối thì câu trả lời đó dừng. Xem [Nhiều cuộc chat](#nhiều-cuộc-chat).
- **Hai mẫu chat.** Qwen4 giữ phần suy nghĩ của mọi lượt nếu bên gọi gửi lại `reasoning_content`. Qwen3.6 bỏ phần suy nghĩ trước câu hỏi cuối, và chỉ nhận `system` ở đầu hội thoại. Model có mẫu khác thì `llmk api` báo lỗi lúc mở.
- **Chỉ trong máy.** Máy chủ nghe ở 127.0.0.1 và ::1, không có mật khẩu và không có HTTPS. Đừng chuyển tiếp cổng này ra mạng.

## Độ ngẫu nhiên

Không đặt gì, hoặc `temperature` bằng 0, thì llmk luôn lấy token có điểm cao nhất. Lớn hơn 0 thì bốc theo xác suất: chia điểm cho `temperature`, giữ `top_k` token đứng đầu, rồi giữ nhóm nhỏ nhất có tổng xác suất đạt `top_p`.

- **Thông số thiếu lấy theo file model** (`general.sampling.*`). Qwen4 khuyên `temperature` 1, `top_p` 0,95, `top_k` 20. Muốn bốc trên cả từ vựng thì gửi `"top_p": 1, "top_k": 0`. Chỉ gửi `top_p` hoặc `top_k` cũng là bật ngẫu nhiên.
- **`seed`** cố định các số ngẫu nhiên theo vị trí token. Cùng seed thường cho cùng câu trả lời, nhưng nơi tính expert (CPU hay card) làm lệch số lẻ cuối nên không chắc trùng hẳn. Cần trùng hẳn thì chạy với `LLMK_DETERMINISTIC=1` ([tất định](TAT_DINH.md)).
- **Trang chat** có ba kiểu trả lời: Ổn định (0), Cân bằng (0,6, mặc định) và Sáng tạo (1). Đổi kiểu giữa hội thoại không phải đọc lại gì.

[D5](D5.md) vẫn đoán trước nhiều token khi bật ngẫu nhiên. Token đoán chỉ được nhận khi trùng token vừa bốc ở đúng vị trí đó, nên xác suất của câu trả lời không đổi.

## Khoá chữ viết

Qwen4 hay chen chữ Trung vào câu tiếng Việt ("mây积雨"), càng tăng `temperature` càng nhiều. `"language_lock": true` chặn việc đó. Trang chat luôn bật; bên gọi API phải tự gửi, vì đây là trường riêng của llmk.

Mỗi nhóm chữ ngoài bảng Latinh (Hán, kana, Hangul, Kirin, Ả Rập, Do Thái, các chữ Ấn Độ, Thái và Lào) bị khoá nếu không có trong câu hỏi hay `system`. Trong 20 token đứng đầu, token thuộc nhóm bị khoá được bỏ đi, **trừ khi chúng chiếm từ 80% xác suất**: khi đó model gần như chắc chắn muốn viết chữ ấy, nên khoá mở cho đúng vị trí đó. Nhờ vậy "Dạy mình năm câu chào tiếng Trung" vẫn ra chữ Hán dù câu hỏi không có chữ Hán nào.

Ngưỡng lấy từ đo trên Qwen4, `temperature` 1: trong 540 vị trí của ba bài tiếng Việt, chữ Hán chiếm trên 20% chỉ ở 2 vị trí, cao nhất dưới 80%; trong ba bài thật sự cần chữ Hán, 25 trên 26 vị trí mà chữ Hán chiếm từ 20% trở lên đều trên 90%.

| Bốn bài viết tiếng Việt, 2.400 token mỗi ô | Không khoá | Khoá |
| --- | ---: | ---: |
| `temperature` 0,6 | 3 chỗ lẫn (`top_p` 0,8) | 0 |
| `temperature` 1 | 8 chỗ lẫn | 1 |

Siết `top_p` xuống 0,8 không thay được khoá: vẫn còn 3–4 chỗ. Khoá không nhận ra từ tiếng Anh chen vào, vì cùng bảng Latinh. Nhóm chữ của mỗi token tính một lần lúc mở (`Tokenizer::token_scripts`), phần lọc nằm ở `Sampling::hold`.

## Nhường máy cho ứng dụng khác

Mở game hay ứng dụng nặng trong lúc llmk đang chạy thì llmk tự trả bớt VRAM và RAM, trả lời chậm hơn nhưng không khựng, rồi lấy lại khi ứng dụng kia xong. Cửa sổ lệnh in một dòng mỗi lần nhường. Xem [Nhường máy](NHUONG_MAY.md); tắt bằng `LLMK_SHARE=0`.

Máy chủ cũng nhớ mỗi loại câu hỏi hay dùng expert nào để lần sau trả lời nhanh hơn, xem [Nhớ thói quen](THOI_QUEN.md).

## Đọc trước lúc gõ

Model phải đọc hết câu hỏi rồi mới viết được chữ đầu tiên. Trang chat gửi phần đã gõ cho llmk đọc trong lúc bạn còn đang gõ, nên lúc bấm Gửi chỉ còn vài token. Thời gian tới chữ đầu, đo trên RTX 4060 với trang chat và script qua API:

| | Không đọc trước | Đọc trước |
| --- | ---: | ---: |
| Tài liệu 3.900 token kèm câu hỏi | 3,1 s | 0,2 s |
| Câu hỏi ngắn | 0,45 s | 0,15 s |
| Câu hỏi nối tiếp, bật suy nghĩ | 0,96 s | 0,24 s |
| Dán 7.600 token rồi bấm Gửi sau 0,3 s | 6,9 s | 6,3 s |

Bên gọi khác dùng được bằng cách gửi `POST /v1/chat/read_ahead` với đúng `messages` và chế độ suy nghĩ của yêu cầu sắp gửi, câu cuối là phần đã gõ. Câu trả lời:

```json
{"object":"chat.read_ahead","read_tokens":3910,"usage":{"prompt_tokens":3934,"completion_tokens":0,"total_tokens":3934,"prompt_tokens_details":{"cached_tokens":23}}}
```

`prompt_tokens` là độ dài hội thoại nếu gửi ngay. Dài quá ngữ cảnh thì trả lỗi `context_length_exceeded`, như khi gửi thật.

- **Đọc tới đâu.** Từ cuối còn đang gõ dở nên chỉ đọc tới trước khoảng trắng cuối cùng, và chỉ những token không đổi khi gõ tiếp (`api/ahead.rs`). Yêu cầu thật luôn so lại từng token với phần đã đọc, nên đọc trước sai cũng chỉ tốn công, không đổi câu trả lời.
- **Sửa câu.** llmk giữ tối đa bốn mốc quay về: trước câu đang gõ, cuối đoạn dài vừa đọc, và cách nhau ít nhất 32 token. Sửa ở đâu thì đọc lại từ mốc ngay trước đó. Mỗi mốc tốn khoảng 66 MB RAM.
- **Nhường đường.** Có yêu cầu khác tới thì ngừng đọc ở cuối lô đang chạy (một lô 4.096 token mất khoảng 3 giây) và giữ phần đã đọc. Đang nhường nhiều VRAM hay RAM cho ứng dụng khác thì không đọc trước.
- **Vài token thì đọc từng token.** Nối tiếp từ 32 token trở xuống không đi đường prefill theo lô: lô ngắn mất khoảng 0,3–0,5 giây và đổi expert đang nằm trên card.

Đọc trước dùng chung phần giữ hội thoại ở dưới nên `LLMK_DETERMINISTIC=1` cũng tắt nó. `reading_ahead_matches_a_full_read`: chạy CPU thì logits sau khi đọc trước từng đoạn, sửa ba lần rồi hỏi trùng từng bit với đọc một lần.

## Nhiều cuộc chat

Nhiều cửa sổ hay nhiều công cụ cùng gọi thì các câu trả lời được viết xen kẽ, mỗi câu 24 token một lượt. Đo trên RTX 4060, câu ngắn, không có tài liệu:

| Số câu cùng viết | Mỗi câu | Tổng | Chỗ ngắt dài nhất |
| ---: | ---: | ---: | ---: |
| 1 | 73 token/s | 73 token/s | 0,03 s |
| 2 | 32–34 token/s | 66 token/s | 0,4 s |
| 4 | 14–15 token/s | 55 token/s | 1,4 s |

Làm vậy để không ai phải đợi người khác xong, chứ không làm tổng nhanh hơn. Card chỉ giữ được một phần tư số expert, và hai câu khác chủ đề cần những expert khác nhau.

**Chuyển qua lại không phải đọc lại.** Cuộc chat đã xong được cất trong RAM. Hai cuộc chat xen kẽ, mỗi cuộc một tài liệu khoảng 2.500 token: câu đầu chờ 2,4 giây, các câu sau 0,4 giây, kể cả khi có yêu cầu lạ chen giữa như đặt tên hội thoại.

**Cuộc chat mới dùng lại phần đầu chung.** `system` và khai báo tool giống cuộc trước thì không phải đọc lại. Phần này phải dài từ 256 token.

- **RAM.** Giữ tối đa 8 cuộc và 6 GB. Mỗi cuộc khoảng 130–200 MB, cộng 40–60 KB mỗi token khi dưới 16.384 token, 11 KB khi dài hơn. Chật thì bỏ trước cuộc đọc lại nhanh nhất: ngắn, hoặc lâu không dùng. Máy còn dưới 2 GB trống thì giữ ít hơn, dưới 1,5 GB thì bỏ các cuộc ngắn. Cuộc từ 32.768 token trở lên phải đọc lại lâu nên được giữ tới khi còn dưới 0,75 GB. Tài liệu dài còn được [lưu xuống đĩa](NGU_CANH_DAI.md#lưu-tài-liệu-đã-đọc), nên tắt llmk vẫn không phải đọc lại.
- **Tài liệu dài chen vào** thì các câu đang viết phải đợi đọc xong nó: 3.700 token khoảng 3,5 giây, 100.000 token khoảng 80 giây.
- **Đọc trước** chỉ chạy khi không có câu nào đang viết.
- `LLMK_DETERMINISTIC=1` thì làm lần lượt từng câu và không cất gì.

Decoder chỉ có một chuỗi trên card. Đổi sang chuỗi khác là chép trạng thái DeltaNet (66 MB) về RAM và chép của chuỗi kia lên, khoảng 20 ms; K/V luôn có bản đầy đủ trong RAM nên chỉ cần chép lên (`decoder/shelf.rs`). Vòng sinh token chạy được từng nhịp (`decode/writing.rs`, `decode/talk.rs`), và `Desk` trong `api.rs` chia lượt.

**Kiểm tra.** `interleaved_answers_match_answers_written_alone`: ba câu viết xen kẽ 7 token một lượt trùng từng token với khi viết riêng. `conversations_survive_each_other`: cất, sao phần đầu rồi lấy lại thì logits trùng từng bit với đọc một mạch (chạy CPU). Ngoài ra đã thử sáu bên gọi hỏi, đọc trước và bỏ ngang ngẫu nhiên, mỗi cuộc nhớ một con số riêng: không cuộc nào lẫn số của cuộc khác.

## Giữ hội thoại

Yêu cầu sau của cùng hội thoại chỉ phải đọc phần mới. Đo trên RTX 4060, tài liệu 3.500 token rồi ba câu hỏi nối tiếp, thời gian tới chữ đầu tiên:

| | Câu 1 | Câu 2 | Câu 3 | Câu 4 |
| --- | ---: | ---: | ---: | ---: |
| Đọc lại từ đầu, trước khi sửa lỗi VRAM bên dưới | 3,2 s | 100,8 s | 105,8 s | 15,8 s |
| Giữ hội thoại, tắt suy nghĩ | 3,1 s | 0,5 s | 0,4 s | 0,5 s |
| Giữ hội thoại, bật suy nghĩ | 3,0 s | 1,4 s | 1,2 s | 0,6 s |

`usage.prompt_tokens_details.cached_tokens` cho biết số token được giữ.

Yêu cầu sau nối tiếp được từ hai chỗ (`DecodeSession::run_next`):

- **Cuối câu trả lời.** Hội thoại mới nối tiếp đúng các token đã đọc và đã sinh thì chạy tiếp luôn. Bên gọi gửi lại câu trả lời dưới dạng chữ, mã hoá lại có thể ra dãy token khác, nên khi chữ giống nhau thì `api/history.rs` dùng lại dãy đã sinh.
- **Cuối câu hỏi.** Câu trả lời trong hội thoại mới khác câu đã sinh, thường vì phần suy nghĩ đã bị bỏ, thì quay về đây và chỉ đọc lại câu trả lời.

Không khớp cả hai thì tìm trong các [cuộc chat đang cất](#nhiều-cuộc-chat), rồi mới đọc từ đầu. Sửa một câu hỏi cũ, hoặc đổi chế độ suy nghĩ (Qwen4 ghi chế độ đó ở đầu prompt), thì phải đọc lại từ chỗ đó.

DeltaNet cộng dồn trạng thái qua từng token nên không cắt lùi về chỗ bất kỳ như K/V được. Vì vậy mỗi mốc phải chép sẵn một bản trạng thái về RAM (`rt::turn_save`) cùng độ dài K/V (`StateMark`). Quá bốn mốc thì bỏ mốc mà mất đi phải đọc lại ít nhất (`Resume::mark_turn`).

Phần giữ lại do lượt sinh tính ra, làm tròn khác với đường prefill, nên câu trả lời có thể khác chút ít so với đọc lại từ đầu. `serve` không giữ hội thoại: ở đó mỗi yêu cầu vẫn độc lập ([D7](D7.md)). `LLMK_DETERMINISTIC=1` cũng tắt việc giữ.

**Kiểm tra.** `resumed_turns_match_a_full_read` và `resumed_turns_cross_the_sparse_boundary`: chạy CPU thì logits sau khi nối tiếp và sau khi lùi trùng từng bit với đọc lại từ đầu; trên card với chính sách expert cố định ([D5](D5.md)), lùi về mốc trùng từng bit với một chuỗi chưa từng sinh gì, kể cả khi câu trả lời đi qua mốc 2.048 vị trí.

**Lỗi VRAM đã sửa cùng lúc.** Từ prompt dài thứ hai của một phiên, tốc độ đọc rơi từ khoảng 1.200 xuống 110–200 token/s, có lúc 36. Sau câu đầu, cache expert lấp gần kín VRAM; lô prefill kế cần thêm vài trăm MB vùng tạm, và Windows vẫn cấp nhưng đẩy bớt sang RAM thay vì báo thiếu. Giờ mỗi lô prefill gỡ bớt expert cũ cho tới khi card còn đủ chỗ thật (`rt::prefill_reserve`): lần hai và lần ba đạt 1.350 token/s. `serve` cũng được lợi.

## An toàn với trang web lạ

Trang web mở trong trình duyệt cũng gọi được vào 127.0.0.1. Máy chủ chặn bằng ba cách: `Host` phải là tên của máy này, `Origin` nếu có cũng vậy, và `Content-Type` phải là `application/json`. Trang chạy trên `localhost` ở cổng khác thì được phép.

Trang chat của llmk chỉ tải file và gọi API của chính máy chủ này (Content-Security-Policy), và chữ của model luôn được hiện như văn bản, không chạy thành HTML.

## Code

`crates/llmk-cli/src/api.rs` giữ luồng chính và luồng của từng kết nối, `api/http.rs` đọc và viết HTTP, `api/json.rs` đọc JSON, `api/request.rs`, `api/tools.rs` và `api/reply.rs` lo định dạng của OpenAI, `api/answer.rs` sinh câu trả lời. Phần ghép hội thoại nằm ở `Tokenizer::chat_messages`. Trang chat là ba file trong `api/page/`, được gộp vào `llmk` lúc build. Không thêm thư viện ngoài.
