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

| Cờ | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--port` | 8080 | Cổng. `0` để hệ điều hành chọn, đọc địa chỉ ở dòng in ra. |
| `--ctx` | 8192 | Số token tối đa của cả hội thoại, gồm câu trả lời. |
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
| `GET /v1/models` | Tên model đang mở, và `max_model_len` là giới hạn của một hội thoại. |
| `GET /` | Trang chat. |
| `GET /health` | `{"status":"ok"}`. |

- `messages` nhận vai `system`, `developer`, `user`, `assistant`. `content` là chuỗi hoặc các phần `text`. Máy chủ không nhớ gì giữa hai yêu cầu, nên mỗi lần phải gửi lại cả hội thoại, như API của OpenAI.
- `max_tokens`, `max_completion_tokens`, `stop`, `stream_options.include_usage` hoạt động như của OpenAI. Không đặt số token thì viết tới khi model dừng hoặc hết ngữ cảnh.
- Thinking: `reasoning_effort` (`none`, `low`, `medium`, `high`, `xhigh`) hoặc `enable_thinking` (đặt ngoài hay trong `chat_template_kwargs` đều được). Phần suy nghĩ nằm ở `reasoning_content`, tách khỏi `content`.
- `temperature`, `top_p`, `seed` và các tham số chọn token khác bị bỏ qua: llmk luôn chọn token có điểm cao nhất.
- Tool, ảnh, `n` khác 1, `logprobs` và `response_format` khác `text` thì báo lỗi 400 thay vì trả lời sai ý.

Lỗi có dạng `{"error": {"message": ..., "type": ..., "code": ...}}`. Hội thoại dài hơn ngữ cảnh thì `code` là `context_length_exceeded`.

## Giới hạn

- **Một yêu cầu một lúc.** Yêu cầu khác xếp hàng, tối đa 32 kết nối. Bên gọi đóng kết nối thì lượt sinh dừng và tới yêu cầu kế.
- **Đọc lại cả hội thoại mỗi lượt.** Chưa giữ lại phần đã đọc của lượt trước.
- **Hai mẫu chat.** Qwen4 giữ phần suy nghĩ của mọi lượt nếu bên gọi gửi lại `reasoning_content`. Qwen3.6 bỏ phần suy nghĩ trước câu hỏi cuối, và chỉ nhận `system` ở đầu hội thoại. Model có mẫu khác thì `llmk api` báo lỗi lúc mở.
- **Chỉ trong máy.** Máy chủ nghe ở 127.0.0.1 và ::1, không có mật khẩu và không có HTTPS. Đừng chuyển tiếp cổng này ra mạng.

## An toàn với trang web lạ

Trang web mở trong trình duyệt cũng gọi được vào 127.0.0.1. Máy chủ chặn bằng ba cách: `Host` phải là tên của máy này, `Origin` nếu có cũng vậy, và `Content-Type` phải là `application/json`. Trang chạy trên `localhost` ở cổng khác thì được phép.

Trang chat của llmk chỉ tải file và gọi API của chính máy chủ này (Content-Security-Policy), và chữ của model luôn được hiện như văn bản, không chạy thành HTML.

## Code

`crates/llmk-cli/src/api.rs` giữ luồng chính và luồng của từng kết nối, `api/http.rs` đọc và viết HTTP, `api/json.rs` đọc JSON, `api/request.rs` và `api/reply.rs` lo định dạng của OpenAI. Phần ghép hội thoại nằm ở `Tokenizer::chat_messages`. Trang chat là ba file trong `api/page/`, được gộp vào `llmk` lúc build. Không thêm thư viện ngoài.
