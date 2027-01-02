# Hướng dẫn dùng llmk

[English](GUIDE.md) · **Tiếng Việt** · [简体中文](GUIDE.zh-CN.md)

llmk chạy model MoE 35B lớn hơn RAM của máy trên một card 8 GB. Trang này dành cho người dùng: mở model, chat, gọi API, đọc tài liệu dài và các tuỳ chọn. Muốn sửa code thì đọc [DEVELOPER.vi.md](DEVELOPER.vi.md).

Mọi số đo ở đây lấy trên RTX 4060 8 GB, i5-13400F, 32 GB RAM, Windows 11, với `Qwen4-35B-A3B-Q4_K_M.gguf`.

- [Bắt đầu](#bắt-đầu)
- [llmk tự chọn gì cho máy](#llmk-tự-chọn-gì-cho-máy)
- [Trang chat](#trang-chat)
- [API](#api)
- [Gọi tool và OpenCode](#gọi-tool-và-opencode)
- [Tài liệu dài](#tài-liệu-dài)
- [Dùng chung máy với ứng dụng khác](#dùng-chung-máy-với-ứng-dụng-khác)
- [Các lệnh](#các-lệnh)
- [Kết quả lặp lại được](#kết-quả-lặp-lại-được)
- [Biến môi trường](#biến-môi-trường)
- [Khi gặp lỗi](#khi-gặp-lỗi)

## Bắt đầu

Cần file chạy `llmk` và một file model GGUF. Tải file chạy cho Windows hoặc Linux x86-64 ở [trang phát hành](https://github.com/pudo58/llmk/releases), hoặc tự dựng bằng Rust 1.98.1 như dưới đây. Muốn chạy bằng card thì cần Windows hoặc Linux x86-64, driver NVIDIA và card từ đời Ampere (RTX 30xx) trở lên. Không cần cài CUDA toolkit.

```powershell
cargo build --release   # chỉ khi tự dựng; đã tải file chạy thì dùng `llmk` thay cho `target/release/llmk`
$m = "$HOME/models/Qwen4-35B-A3B-Q4_K_M.gguf"

# Hỏi một câu
target/release/llmk run --chat --model $m --prompt "Xin chào"

# Mở trang chat và API ở http://127.0.0.1:8080
target/release/llmk api --model $m
```

Từ lúc gõ lệnh tới chữ đầu tiên của một câu ngắn mất 4–5 giây. llmk trả lời ngay khi model còn đang nạp: expert nào câu hỏi cần thì đọc trước, phần còn lại nạp ở nền. Vì vậy vài giây đầu tốc độ viết chỉ khoảng 20–40 token/s.

| Model | Dùng được gì |
| --- | --- |
| Qwen4-35B-A3B (`qwen4exp`) | Tất cả |
| Qwen3.5, Qwen3.6-35B-A3B (`qwen35moe`) | Chat, API và gọi tool. Quá 16.384 token thì attention về CPU và chậm đi vài lần |
| Qwen3-30B-A3B (`qwen3moe`) | Thử nghiệm: chat, API và gọi tool. Đọc prompt dài nhanh ngang Qwen4 trên RTX 4060 |
| Qwen3 (`qwen3`), Qwen2.5 (`qwen2`), Llama 3.1 và 3.2, Mistral 7B v0.3 (`llama`) | Thử nghiệm: chat, API và gọi tool. Card không chứa hết model thì một phần chạy trên CPU lúc viết; prompt vẫn đọc trên card. Đã thử với Qwen3-0.6B, 4B và 14B, Qwen2.5-1.5B và 7B, Llama-3.2-1B và 3B, Llama-3.1-8B, Mistral-7B-v0.3; chat cần đúng mẫu chat của một trong các model này |
| gpt-oss-20b và 120b (`gpt-oss`) | Thử nghiệm: chat, API và gọi tool. Chạy bản 120b (59 GiB) trên card 8 GB và 32 GB RAM: viết khoảng 7,5 token/s, hơn gấp đôi llama.cpp, và đọc prompt 2.766 token ở khoảng 150 token/s (llama.cpp 23). Prompt ngắn vẫn mất khoảng 10 giây, vì phần lớn expert phải đọc từ SSD. Bản 20b viết khoảng 34 token/s |

Kiến trúc khác bị từ chối lúc mở.

**Ngôn ngữ.** llmk in thông báo bằng tiếng Anh, hoặc tiếng Việt khi hệ điều hành đặt tiếng Việt. Đặt `LLMK_LANG=vi` hoặc `LLMK_LANG=en` để chọn. Trang chat lúc đầu theo ngôn ngữ của trình duyệt và có nút đổi riêng ở phía trên.

## llmk tự chọn gì cho máy

Cờ nào bạn đặt thì llmk giữ nguyên, phần còn lại llmk chọn và in ra.

| Thứ được chọn | Luật | Đặt tay |
| --- | --- | --- |
| Card | Dùng card khi card từ đời Ampere và VRAM trống đủ cho phần nền của model (khoảng 1,6 GiB). Không cần chứa hết expert. Không đạt thì chạy CPU và in lý do | `--gpu`, `--cpu` |
| RAM | Mức nhỏ nhất nạp hết model. Không đủ thì đọc expert từ SSD khi cần, với ngân sách bằng RAM trống trừ 1 GiB | `--ram 24GiB` |
| Ngữ cảnh | `run`: vừa đủ prompt và phần sinh. `serve`, `api`: 32.768, hoặc 8.192 khi chạy CPU hay không nạp hết được model. Với `qwen3`, `qwen2` và `llama` nằm trọn trên card thì không quá mức card chứa được cùng model (khoảng 25.000 cho Qwen3-4B trên card 8 GB); đặt `--ctx` dài hơn thì llmk cảnh báo | `--ctx` |
| Số token mới | Chat 4.096, văn bản 1.024, file ID, `bench` và `tune` 128 | `--max-new` |

Đặt `--ram` bằng số thì phải thêm `--gpu` mới dùng card.

**RAM quan trọng nhất.** Nạp hết model cần khoảng 21 GiB. Thiếu RAM thì đọc prompt chậm đi khoảng năm lần, còn RAM dư không làm nhanh hơn. Trên máy 32 GB, đóng bớt ứng dụng nặng trước khi mở là đáng nhất.

| Trần RAM | Đọc prompt 500 token | Viết |
| --- | ---: | ---: |
| 22–24 GiB, nạp hết | 285–289 token/s | 56–59 token/s |
| 16–20 GiB, đọc SSD | 55–56 token/s | 40–43 token/s |
| 12 GiB, đọc SSD | 43 token/s | 31 token/s |

**Card nhỏ vẫn đáng dùng.** Chỉ được 2.500 MiB VRAM thì viết 27 token/s, 4.000 MiB được 40, còn CPU không card là 11.

## Trang chat

Chạy `llmk api` rồi mở `http://127.0.0.1:8080`.

- Chữ hiện dần, bấm Dừng để ngắt. Ô "Suy nghĩ trước khi trả lời" bật phần suy luận cho các câu sau.
- Ba kiểu trả lời: Ổn định, Cân bằng (mặc định) và Sáng tạo.
- Góc trên bên phải là số token đã dùng trên giới hạn. Gần đầy thì bấm Chat mới.
- Hội thoại đang mở được lưu trong trình duyệt. Trang chỉ giữ một hội thoại, Chat mới sẽ xoá nó.
- Trang gửi kèm một đoạn mở đầu cho model biết nó chạy bằng llmk, tên model, card, ngữ cảnh và ngày hôm nay. Rê chuột lên tên model để xem.

**Đọc trước lúc gõ.** Trang gửi phần đang gõ cho llmk đọc sẵn, nên bấm Gửi là gần như có chữ ngay:

| Thời gian tới chữ đầu | Không đọc trước | Đọc trước |
| --- | ---: | ---: |
| Câu hỏi ngắn | 0,45 s | 0,15 s |
| Tài liệu 3.900 token kèm câu hỏi | 3,1 s | 0,2 s |

**Câu sau chỉ đọc phần mới.** Tài liệu 3.500 token rồi hỏi tiếp: câu đầu chờ 3,1 giây, các câu sau khoảng 0,5 giây. Sửa một câu cũ, hoặc đổi chế độ suy nghĩ, thì đọc lại từ chỗ đó.

**Nhiều cửa sổ cùng lúc.** Tối đa bốn câu trả lời được viết xen kẽ, câu thứ năm xếp hàng. Làm vậy để không ai phải đợi, không phải để nhanh hơn: một câu viết 73 token/s, hai câu mỗi câu 32–34, bốn câu mỗi câu 14–15. Chuyển qua lại giữa các cuộc chat không phải đọc lại, vì llmk cất tối đa 8 cuộc trong 6 GB RAM.

## API

Máy chủ theo chuẩn chat của OpenAI. Công cụ nào cho đổi địa chỉ máy chủ OpenAI đều dùng được: điền `http://127.0.0.1:8080/v1`, `model` và khoá API điền gì cũng được. Giao diện chạy trong Docker trên cùng máy dùng `http://host.docker.internal:8080/v1`.

```python
from openai import OpenAI

llm = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="khong-can")
for part in llm.chat.completions.create(
    model="llmk", stream=True, messages=[{"role": "user", "content": "Xin chào"}]
):
    print(part.choices[0].delta.content or "", end="", flush=True)
```

| Cờ của `llmk api` | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `--port` | 8080 | `0` để hệ điều hành chọn, đọc địa chỉ ở dòng in ra |
| `--ctx` | tự chọn | Số token tối đa của cả hội thoại, gồm câu trả lời. Qwen4 trên card nhận tới 400.000 |
| `--thinking on\|off`, `--effort` | `on`, `high` | Dùng khi yêu cầu không nói gì về suy nghĩ |

| Đường dẫn | Việc |
| --- | --- |
| `POST /v1/chat/completions` | Trả lời hội thoại, một lần hoặc gửi dần |
| `POST /v1/chat/read_ahead` | Đọc sẵn `messages` của yêu cầu sắp gửi, không trả lời. Riêng của llmk |
| `GET /v1/models` | Tên model, `max_model_len` và `device` |
| `GET /health` | `{"status":"ok"}` |

**Tham số được hiểu**

- `messages` với vai `system`, `developer`, `user`, `assistant`, `tool`; `content` là chuỗi hoặc các phần `text`. Mỗi lần gửi lại cả hội thoại, phần trùng với lần trước không phải đọc lại. `usage.prompt_tokens_details.cached_tokens` cho biết giữ được bao nhiêu.
- `max_tokens`, `max_completion_tokens`, `stop`, `stream_options.include_usage` như của OpenAI.
- Suy nghĩ: `reasoning_effort` (`none`, `low`, `medium`, `high`, `xhigh`) hoặc `enable_thinking`. Phần suy nghĩ nằm ở `reasoning_content`.
- `temperature` (0–2), `top_p`, `top_k`, `seed`. Không đặt gì thì luôn lấy token có điểm cao nhất. Bật ngẫu nhiên mà thiếu thông số nào thì lấy theo file model; Qwen4 khuyên 1, 0,95 và 20.
- `language_lock` (riêng của llmk, trang chat luôn bật): chặn chữ Trung, Kirin, Ả Rập... chen vào câu khi câu hỏi không dùng chữ đó. Qwen4 hay chen chữ Trung vào tiếng Việt: bốn bài 2.400 token ở `temperature` 1 có 8 chỗ lẫn, bật khoá còn 1. Khi model gần như chắc chắn muốn viết chữ đó (từ 80% xác suất) thì khoá tự mở, nên vẫn nhờ dạy tiếng Trung được.

- `response_format` ép câu trả lời thành JSON: `json_object` cho object bất kỳ, `json_schema` theo schema của bạn. Xem dưới đây.

**Trả lời bằng JSON.** Khi có schema, llmk chỉ cho model chọn token hợp khuôn, nên câu trả lời luôn là JSON đúng schema, trừ khi hết `max_tokens` giữa chừng.

```python
reply = llm.chat.completions.create(
    model="llmk",
    messages=[{"role": "user", "content": "Chị Mai, 34 tuổi, sống ở Đà Nẵng, biết Python và SQL."}],
    response_format={"type": "json_schema", "json_schema": {"name": "nguoi", "schema": {
        "type": "object",
        "properties": {
            "ten": {"type": "string"},
            "tuoi": {"type": "integer"},
            "ky_nang": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["ten", "tuoi", "ky_nang"],
    }}},
)
# {"ten": "Mai", "tuoi": 34, "ky_nang": ["Python", "SQL"]}
```

- JSON viết trên một dòng, trường theo thứ tự khai báo. Object có `properties` thì chỉ nhận các trường đó, trừ khi đặt `additionalProperties`.
- Ép được: `type`, `enum`, `const`, `anyOf`, `oneOf` (như `anyOf`), `$ref` trong cùng schema kể cả đệ quy, `required`, `minItems`, `maxItems`, `minLength`, `maxLength`. `pattern`, `format`, `maximum`, `uniqueItems` bị bỏ qua, và `minimum` chỉ dùng để cấm số âm: hãy tự kiểm những thứ này. `not`, `if`, `prefixItems`, `patternProperties` trả lỗi 400.
- Khuôn chỉ bảo đảm dạng, không bảo đảm nội dung đúng. Để model suy nghĩ thì trả lời tốt hơn; phần suy nghĩ không bị ép. Với Qwen4, viết JSON nhanh ngang văn bản thường.

Tham số chọn token khác, như `presence_penalty`, bị bỏ qua. Ảnh, `n` khác 1 và `logprobs` trả lỗi 400. Hội thoại quá dài trả `context_length_exceeded`.

**Giới hạn và an toàn.** Máy chủ chỉ nhận kết nối từ chính máy này, không có mật khẩu và HTTPS, nên đừng chuyển tiếp cổng ra mạng. Trang web lạ mở trong trình duyệt bị chặn bằng cách kiểm `Host`, `Origin` và `Content-Type`.

## Gọi tool và OpenCode

Dùng như API của OpenAI: gửi `tools`, model trả `tool_calls`, bên gọi tự chạy rồi gửi kết quả bằng lượt `tool`. llmk không tự chạy tool nào. Dùng được với mọi model hỗ trợ.

- `tool_choice` nhận `auto`, `none`, `required` hoặc tên một tool. `parallel_tool_calls: false` dừng sau lời gọi đầu.
- Với mọi model Qwen và gpt-oss, llmk ép lời gọi theo khai báo: tên tool và tên tham số phải có thật, tham số bắt buộc phải đủ, số, danh sách và `enum` phải đúng kiểu. Nội dung chuỗi vẫn do model quyết định, và việc có gọi tool hay không cũng vậy. Llama và Mistral không được ép, nên bên gọi phải tự kiểm. Với các model viết lời gọi bằng JSON (mọi model trừ Qwen4, 3.5 và 3.6), llmk sửa giúp vài lỗi hay gặp: số hay danh sách viết thành chuỗi, dấu `"` thiếu `\`, thiếu ngoặc đóng.
- Dùng tool với Qwen4 thì nên để model suy nghĩ. Tắt đi thì có lúc nó chọn nhầm tool; chạy bằng llama.cpp cũng vậy.
- gpt-oss gọi một tool mỗi câu trả lời, việc cần nhiều tool thì gọi lần lượt. Hãy để nó suy nghĩ: tắt đi thì trong 82 câu thử trên bản 20b, nó gọi thừa 7 trên 44 câu không cần tool, và với việc nhiều bước có lúc nói đã làm xong mà chưa gọi tool.
- Llama gọi một tool mỗi câu trả lời, và hay gọi cả khi không cần. Mistral 7B có lúc trả lời bằng chữ thay vì gọi; muốn chắc chắn thì đặt `tool_choice`. Khi có tool, Mistral đọc lại cả hội thoại ở mỗi câu hỏi mới, vì định dạng của nó đặt danh sách tool ngay trước câu hỏi cuối.
- Chữ trong khai báo và kết quả tool không giả được thẻ điều khiển của model, nhưng vẫn có thể viết lời dụ. Tool nào có hậu quả thì hỏi người dùng trước khi chạy.

**OpenCode.** Chạy `llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --ctx 131072`, rồi tạo `~/.config/opencode/opencode.json`:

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

`limit.context` phải bằng `--ctx`. Đã thử với `opencode-cli` 2.2.1: tìm và sửa lỗi trong một file Python (30 giây), viết và chạy bốn unit test (31 giây). OpenCode 1.x khai báo kiểu khác, chưa thử. Bản thân OpenCode cần khoảng 1 GB RAM. Sau đó mà máy còn dưới 1,5 GB trống thì llmk phải trả bớt expert và viết chậm hẳn: với khoảng 22 GB trống trước khi mở, file nhẹ do `llmk shrink` tạo làm xong ba việc sửa code trong trung bình 116 giây, file gốc 212 giây.

App có cửa sổ lúc đầu ẩn model này: nó chỉ hiện model phát hành trong sáu tháng gần đây, mà file cấu hình không có chỗ ghi ngày. Mở bảng chọn model, bấm **Manage models** rồi bật **Qwen4 35B (llmk)**. App nhớ lựa chọn này.

## Tài liệu dài

```powershell
llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf --ctx 400000
```

Chỉ cho Qwen4 chạy bằng card. Nên có khoảng 26 GB RAM trống trước khi mở với tài liệu cỡ này.

| Tài liệu | Đọc lần đầu | Viết câu tiếp theo |
| ---: | ---: | ---: |
| 38.032 token | 31 giây | 50–54 token/s |
| 120.733 token | 1,5 phút | 43 token/s |
| 393.824 token | 6,0 phút | 45 token/s |

- **Hỏi tiếp** chỉ đọc câu mới. Mở cuộc chat mới hỏi câu khác về cùng tài liệu mất vài giây.
- **Tắt llmk vẫn nhớ.** Tài liệu từ 32.768 token trở lên được ghi vào thư mục `MODEL.llmk-books` cạnh model. Mở lại và hỏi câu khác về tài liệu 393.356 token: trả lời xong sau 5,5 giây thay vì 6 phút.
- **Dung lượng** khoảng 11 KB mỗi token, 4,1 GB cho tài liệu trên. Cả thư mục dùng tối đa 16 GB, luôn chừa 5 GB trống trên ổ đĩa, đầy thì xoá tài liệu lâu không mở.
- **Riêng tư.** File chứa nguyên văn tài liệu và không mã hoá. Xoá thư mục là xoá hết; `LLMK_BOOKS=0` để không lưu.
- **Khi nào dùng lại được.** Mọi token từ đầu hội thoại tới hết tài liệu phải giống hệt, kể cả đoạn `system`.
- Trong lúc đọc tài liệu rất dài, câu hỏi khác phải đợi.

Đã thử tới 396.545 token bằng cách giấu ba mật mã trong tài liệu rồi hỏi lại. Chưa phải bài kiểm tra suy luận trên toàn bộ tài liệu.

## Dùng chung máy với ứng dụng khác

**Nhường máy.** Mở game hay ứng dụng nặng trong lúc `llmk api` chạy thì llmk tự trả bớt VRAM và RAM, vẫn trả lời tiếp nhưng chậm hơn, rồi lấy lại khi ứng dụng kia xong. Hội thoại không mất. Có trên Windows với card NVIDIA; tắt bằng `LLMK_SHARE=0`.

| Ứng dụng khác giành 3 GB VRAM lúc llmk đang viết | Không nhường | Nhường |
| --- | --- | --- |
| Ứng dụng kia | gần như khựng hẳn | chạy bình thường sau khoảng 1 giây |
| llmk | 0–64 token/s, hơn nửa thời gian đứng | 40–52 token/s |

llmk giữ lại ít nhất khoảng 2,2 GB VRAM. Mới thử với chương trình giành card giả lập, chưa đo với game thật.

**Nhớ thói quen.** `llmk api` nhớ mỗi loại câu hỏi hay dùng expert nào, trong file `MODEL.llmk-habit` cạnh model. Gặp chủ đề đã quen thì viết nhanh hơn khoảng 5%. File chỉ có số đếm, không có chữ nào của hội thoại, nhưng số đếm có thể gợi ý bạn hay hỏi lĩnh vực nào. Xoá file là quên hết; `LLMK_HABIT=0` để tắt.

## Các lệnh

```text
PROMPT = (--ids-file IDS | --prompt TEXT | --prompt-file FILE)
MÁY    = [--ram 24GiB|auto] [--gpu | --cpu]

llmk probe      [--ssd-file-mib 1024]
llmk tensors    --model MODEL
llmk shrink     --model MODEL --out FILE
llmk plan       --model MODEL [--ctx 4096] [--state 256MiB] [--ssd-file-mib 1024] [MÁY]
llmk tokenize   --model MODEL (--prompt TEXT | --prompt-file FILE) [--special literal|user|all | --chat] [--json]
llmk detokenize --model MODEL --ids-file IDS [--show-special] [--strict]
llmk run        --model MODEL PROMPT [--ctx 4096] [--max-new 128] [--state 256MiB] [MÁY]
llmk bench      --model MODEL PROMPT [--ctx 4096] [--max-new 128] [--state 256MiB] [--json] [MÁY]
llmk bench      --model MODEL --gate-list FILE --ctx 4352 --max-new 32 --ram 24GiB [--gpu] [--gate-warm]
llmk tune       --model MODEL PROMPT [--ctx 4096] [--max-new 128] [MÁY] [--repeats 3] [--min-gain 3] [--try TÊN=GIÁ_TRỊ] [--tune-file FILE]
llmk tune       --model MODEL PROMPT --costs [--ctx N] [MÁY] [--repeats 3]
llmk serve      --model MODEL [--ctx N] [--state 256MiB] [MÁY]
llmk api        --model MODEL [--port 8080] [--ctx N] [--thinking on|off] [--effort xhigh|high|low] [--state 256MiB] [MÁY]
```

| Lệnh | Việc làm |
| --- | --- |
| `probe` | Đo băng thông RAM và tốc độ đọc đĩa. Ghi một file tạm, mặc định 1 GiB |
| `plan` | In tensor nào nằm ở đâu và ước lượng tốc độ, không chạy model |
| `shrink` | Ghi một bản Qwen4 nhẹ và nhanh hơn, xem bên dưới |
| `tokenize`, `detokenize` | Đổi văn bản thành ID và ngược lại |
| `run` | Sinh văn bản, in dần, dừng ở EOS. Với `--ids-file` thì in mọi ID |
| `bench` | Luôn sinh đủ `--max-new`, in ID dạng JSON ra stdout và thời gian ra stderr |
| `tune` | Đo vài cấu hình khác mặc định trên máy bạn và lưu cái thắng |
| `serve` | Mở model một lần, nhận yêu cầu từng dòng qua stdin |
| `api` | Trang chat và API |

**`shrink`: file Qwen4 nhẹ và nhanh hơn, không phải tải gì.** Trong file Q4_K_M, 20 trên 40 lớp giữ phần `down` của expert ở Q6_K. Lệnh này nén chúng xuống Q4_K rồi ghi ra file mới; file cũ chỉ được đọc. Cần khoảng 33 GiB đĩa trống và vài phút:

```bash
llmk shrink --model Qwen4-35B-A3B-Q4_K_M.gguf --out Qwen4-35B-A3B-Q4_K.gguf
```

Trên RTX 4060 8 GB, bản nhẹ đọc prompt 2.400 token nhanh hơn khoảng 20%, viết nhanh hơn khoảng 4% và bớt 1,3 GiB cả trên đĩa lẫn RAM, vì card giữ được nhiều expert hơn. Loss trên 4.240 token văn bản là 2,759 so với 2,755, trong khoảng nhiễu. Trên 342 lượt câu hỏi, toán và code, bản nhẹ đúng 282, file cũ đúng 280. Hội thoại 13 đến 18 lượt: cả hai đúng 70/70 câu hỏi lại. 200 câu tra biên bản họp dài 5.000 token: 137 so với 136. Gọi tool: 106 so với 108 trên 108, hai lần trật là cùng một câu ghi file `.bat`. Tài liệu 22.000 token đọc nhanh gần như file cũ, vì quá 16.384 token thì llmk đi đường khác. Câu trả lời sẽ khác chữ với file cũ. File mới vẫn là GGUF thường. Lệnh chỉ nhận Qwen4 Q4_K_M.

**Văn bản và chat.** Văn bản thường được mã hoá nguyên chữ: `<|im_start|>` là các ký tự bình thường. Tự viết ChatML thì thêm `--special all`. `--chat` với `run`, `bench`, `tune`, `tokenize` tạo một lượt hỏi, thêm `--system TEXT` nếu cần. Suy nghĩ mặc định bật; `--thinking off` để tắt, `--show-thinking` để xem. Chỉ Qwen4 đổi được `--effort`. Văn bản không được chuẩn hoá NFC, nên dấu tiếng Việt dạng tổ hợp (chép từ macOS) tốn nhiều token hơn.

**`serve`.** In `ready` khi mở xong. Mỗi yêu cầu một dòng, bắt đầu từ chuỗi rỗng, trả về đúng một dòng theo thứ tự gửi:

```text
gen MAX_NEW ID ID ...        -> ok ID ... | full ID ... | stopped ID ... | err LÝ DO
next MAX_NEW ID ID ...       -> như gen
text MAX_NEW PAYLOAD         -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err LÝ DO
chat MAX_NEW on|off PAYLOAD  -> ok-text TEXT | full-text TEXT | stopped-text TEXT | err LÝ DO
stop                         -> dừng các yêu cầu gửi trước đó
quit                         -> thoát
```

`full` là hết ngữ cảnh. Các trường cách nhau đúng một dấu cách, mọi khoảng trắng còn lại thuộc `PAYLOAD`. Hai chiều dùng `\n`, `\r`, `\t`, `\\`. Thời gian in ra stderr: phải đọc hoặc chuyển hướng nó, vì ống stderr đầy sẽ chặn server.

`next` giống `gen`, nhưng đi đường của `api`: khi llmk còn giữ hội thoại của yêu cầu `next` trước thì chỉ đọc phần mới. Phần giữ lại có thể do lượt viết tính ra thay vì lượt đọc, hai đường làm tròn khác nhau, nên kết quả có thể lệch chút ít so với `gen`. Với `LLMK_DETERMINISTIC=1` thì `next` đọc lại từ đầu như `gen`.

**`tune`.** Chỉ giữ cấu hình sinh đúng ID trong lượt kiểm, viết nhanh hơn mặc định ở mọi cặp đo và nhanh hơn ít nhất `--min-gain` phần trăm. Kết quả lưu ở `MODEL.llmk-tune`, gắn với card, driver, model, trần RAM và ngữ cảnh (`--ctx`). Mục do bản cũ ghi không có ngữ cảnh, nên áp cho mọi ngữ cảnh. File này chỉ đặt được các biến hiệu năng mà `tune` đo (danh sách `TUNABLE` trong `llmk-consts`); có biến khác, như biến đường dẫn ghi file, thì cả file bị bỏ qua. Khi llmk tự chọn RAM thì mục khớp được áp luôn; đặt `--ram` bằng số thì thêm `--tuned`. Biến bạn tự đặt luôn thắng. Kết quả phụ thuộc prompt đem đo.

**`tune --costs`.** Đo trên máy bạn năm hệ số của các công thức chi phí trong [DEVELOPER.vi.md](DEVELOPER.vi.md#ước-lượng-tốc-độ) rồi in chúng cạnh giá trị llmk đang dùng. Lệnh chỉ chạy trên card, không lưu gì và không đổi cấu hình nào. Một phần ba đầu của prompt được đọc như prompt; phần còn lại được nối dần vào 40 lượt ngắn và 24 lượt dài hơn. Hãy đưa văn bản từ khoảng 3.400 token: văn bản ngắn hơn bị lặp lại, và `c` đo ra sẽ thấp. Mỗi vòng đo chạy ba phiên `llmk serve`: nấc nới K/V lớn nhất, nấc nhỏ nhất, và cache expert còn 3/4. Ba vòng mất khoảng 4 phút trên RTX 4060. Cột "từng vòng" là số nhỏ nhất và lớn nhất giữa các vòng; khi `R` hoặc `c` không dương ở mọi vòng, lệnh nói rõ là chưa kết luận được. `R` lớn dần theo ngữ cảnh, nên muốn có số cho ngữ cảnh dài thì đo với prompt dài. Lệnh cũng in nấc nới K/V mà số đo dẫn tới. Đừng giữ nấc nhỏ hơn mặc định khi chưa thử trên phiên dài: trên Windows mỗi lần nới để lại VRAM không dùng lại được, và phép đo ngắn này không thấy khoản đó.

## Kết quả lặp lại được

Expert nằm trên card tính trên card, expert khác tính trên CPU, và hai bên làm tròn khác nhau. Vì vậy cùng một câu hỏi có thể cho câu trả lời hơi khác giữa hai lần chạy, tuỳ VRAM lúc đó còn trống bao nhiêu.

Cần trùng hẳn thì đặt `LLMK_DETERMINISTIC=1`. llmk dùng một ngân sách VRAM cố định (RTX 4060: 6.784 MiB) thay cho số trống lúc chạy, và báo lỗi thay vì đổi cách tính khi thiếu chỗ. Viết chậm hơn vài phần trăm, và các tính năng giữ hội thoại, đọc trước, nhường máy, nhớ thói quen đều tắt. Card chứa đủ mọi expert cũng không nạp sẵn chúng: expert lên card khi được dùng, như trên card nhỏ. So hai máy khác dung lượng card thì đặt cùng `LLMK_GPU_VRAM_LIMIT`.

**So logits.** Thêm `--force-ids FILE` (đúng `--max-new` ID) vào `run` hoặc `bench` và đặt `LLMK_LOGITS_DUMP` tới một file mới. Mỗi bước tính logits rồi nối ID ép vào, nên hai bản được so trên cùng một chuỗi. Nhiều prompt trong một lần mở model thì dùng `bench --gate-list jobs.tsv`: mỗi dòng ba đường dẫn cách nhau bằng tab là prompt, ID ép và file dump mới.

## Biến môi trường

Mặc định là cấu hình nhanh nhất đã đo. Các biến dưới đây để thử, gỡ lỗi và kiểm. llmk cảnh báo khi gặp tên lạ hoặc giá trị sai kiểu rồi dùng mặc định.

### Hay dùng

| Biến | Mặc định | Tác dụng |
| --- | --- | --- |
| `LLMK_DETERMINISTIC` | tắt | `1`: [kết quả lặp lại được](#kết-quả-lặp-lại-được) |
| `LLMK_SHARE` | bật | `0`: không nhường máy |
| `LLMK_LANG` | auto | Ngôn ngữ của thông báo: `vi` hoặc `en`. `auto`: tiếng Việt khi hệ điều hành đặt tiếng Việt, còn lại tiếng Anh |
| `LLMK_HABIT` | cạnh model | `0`: không nhớ thói quen. Đường dẫn: lưu chỗ khác |
| `LLMK_BOOKS` | cạnh model | `0`: không lưu tài liệu dài xuống đĩa. Đường dẫn: lưu chỗ khác |
| `LLMK_LONG_CTX` | 16384 | Hội thoại dài hơn số này thì giữ K/V 8 bit trong RAM (Qwen4 trên card) |
| `LLMK_THREADS` | 3/4 số luồng | Số luồng CPU |
| `LLMK_TIMING` | tắt | `1`: in thời gian nạp, tới token đầu và phân vị mỗi token |
| `LLMK_GPU_VRAM_LIMIT` | tắt | Trần VRAM llmk được dùng, MiB |
| `LLMK_GPU_PIN_RAM` | auto | RAM ghim cho card đọc thẳng, GiB. `auto`: tối đa nửa RAM, không ghim khi trống dưới 2 GiB (`llmk api`: 1,25 GiB). `0`: tắt |

### Đọc prompt

| Biến | Mặc định | Tác dụng |
| --- | --- | --- |
| `LLMK_PREFILL_BATCH` | 4096 | Số token mỗi lô. `1`: đọc từng token |
| `LLMK_PREFILL_TAIL` | auto | Số token cuối đọc từng token: 0 khi RAM giữ được nửa số expert, không thì 128 |
| `LLMK_PREFILL_WARM` | 128 | Sau khi đọc, chép lên card expert hay dùng trong N token cuối. `0`: tắt |
| `LLMK_PREFILL_GPU` | bật | `0`: tính expert không có trên card bằng CPU |
| `LLMK_GPU_HC_MMA` | 6 | `0`: tính HC bằng FP32; `5`: bằng FP16 thay cho số nguyên |
| `LLMK_GPU_INT8` | bật | `0`: `qwen3`, `qwen2` và `llama` đọc prompt bằng phép nhân FP16 thay cho 8 bit. Sát FP32 hơn, chậm hơn khoảng 35% |
| `LLMK_GPU_MOE_MMA_MIN` | 16 | Expert có từ ngần này token thì chạy trên Tensor Core. `0`: tắt |
| `LLMK_GPU_DENSE_WINDOW` | 512 | Số hàng mỗi đoạn khi tính DeltaNet, 64–4096 |
| `LLMK_GPU_PREFETCH_MAX` | 128 | Số expert tối đa chép trước cho lớp kế |
| `LLMK_GPU_PREFETCH_RING` | 4 | Số lệnh chép chờ cùng lúc từ RAM chưa ghim, 2–16 |

### Viết token

| Biến | Mặc định | Tác dụng |
| --- | --- | --- |
| `LLMK_GPU_FLOW` | auto | `0`: card đợi CPU ở từng lớp. `1`: chỉ DeltaNet và attention chạy liền. `2`: chỉ để kiểm |
| `LLMK_GPU_G3` | bật | `0`: không gom lệnh của token vào CUDA Graph |
| `LLMK_GPU_G4` | 2 | Chọn token trên card: `2` lọc bằng bản phác, `1` chấm mọi hàng, `0` tải logits về CPU |
| `LLMK_VERIFY` | auto | Số token đoán trước mỗi lượt, 0–14. Tự động: 6, hoặc 0 khi card chứa cả model |
| `LLMK_GPU_G1` | auto | `1`: chính sách giữ expert theo từng lớp |
| `LLMK_GPU_INSERT` | 2 | Số expert mỗi lớp được chép lên card mỗi token |
| `LLMK_GPU_ADMIT` | 16 | Expert phải trượt lại trong N token mới được chép lên. `0`: nhận ngay |
| `LLMK_GPU_EXPERT_CAP` | auto | Trần số expert trên card |
| `LLMK_GPU_KV_STEP` | auto | Nấc nới K/V trên card, tính bằng vị trí, tối đa 4.096. Mặc định theo công thức trong [DEVELOPER.vi.md](DEVELOPER.vi.md#ước-lượng-tốc-độ) |

### Đọc đĩa

| Biến | Mặc định | Tác dụng |
| --- | --- | --- |
| `LLMK_LOAD_READ` | 4 | Số luồng nạp model ở nền, 1–16 |
| `LLMK_PAR_READ` | 4 | Số luồng đọc expert còn thiếu, 1–16 |
| `LLMK_READ_GAP`, `LLMK_READ_RUN` | 1, 16 | Gộp các expert có ID cách nhau tối đa GAP, dài tối đa RUN, thành một lần đọc |
| `LLMK_ROW_READ` | 16 | Số luồng đọc hàng embedding và PLE, 1–64 |
| `LLMK_GPU_PLE_READ` | 48 | Số luồng đọc hàng PLE cho prompt dài, 2–256 |

### Đo và gỡ lỗi

| Biến | Mặc định | Tác dụng |
| --- | --- | --- |
| `LLMK_PROFILE` | tắt | Đặt giá trị bất kỳ để in thời gian từng phần |
| `LLMK_PLAN` | tắt | `1`: in kế hoạch từng lớp và đường đã chạy |
| `LLMK_GPU_KERNEL_PROFILE` | tắt | `1`: đo từng kernel (làm chậm) |
| `LLMK_GPU_MEM` | tắt | `1`: in VRAM theo từng pha |
| `LLMK_LOGITS_DUMP` | — | File ghi logits f32 của mỗi bước |
| `LLMK_ROUTE_TRACE` | — | File ghi expert được chọn, đọc bằng `ref/route_union.py` |
| `LLMK_ACT_F32` | tắt | `1`: tính CPU bằng f32, dùng làm chuẩn so |
| `LLMK_FORCE_SCALAR` | tắt | `1`: tắt AVX2 |
| `LLMK_RELAY_STALL` | tắt | Chỉ để kiểm: cho CPU ngừng 4 giây ở token thứ N |

### Chạy test

| Biến | Mặc định | Tác dụng |
| --- | --- | --- |
| `LLMK_GGUF` | — | File Qwen4 cho test model thật |
| `LLMK_QWEN4_GGUF` | — | Như trên, được ưu tiên ở test tokenizer và llama.cpp |
| `LLMK_QWEN36_GGUF` | — | File Qwen3.6 cho test model thật |
| `LLMK_RAM` | 24 GiB | Ngân sách RAM của test model thật |
| `LLMK_TEST_GPU` | tắt | `1`: test cần card báo lỗi thay vì tự bỏ qua |

## Khi gặp lỗi

| Hiện tượng | Nguyên nhân và cách xử lý |
| --- | --- |
| Đọc và viết chậm hẳn, máy ì | RAM trống không đủ nên Windows đẩy bộ nhớ ra đĩa. Đóng bớt ứng dụng, hoặc đặt `--ram` thấp hơn để đọc từ SSD |
| In `ổ đĩa đang đọc rất chậm` hoặc `nạp trọng số đã quá 8 giây` | Ổ chứa model đang đọc dưới 100 MB/s, llmk chỉ đang đợi nó. Có ổ SSD tự đứng vài phút sau khi đọc nhiều rồi hồi, và llmk báo khi nó nhanh lại. Hay gặp thì xem nhiệt độ và firmware của ổ, hoặc chép model sang ổ khác |
| In "chạy CPU" dù có card | Card trước đời Ampere, thiếu driver, hoặc VRAM trống dưới khoảng 1,6 GiB. Lý do in ngay ở dòng đó |
| `context_length_exceeded`, hoặc "prompt dài hơn ctx" | Tăng `--ctx` |
| Chế độ lặp lại được báo cần thêm VRAM | Card không còn đủ. Đóng ứng dụng dùng card hoặc đặt `LLMK_GPU_VRAM_LIMIT` theo mức in ra |
| Câu trả lời mỗi lần hơi khác | Xem [Kết quả lặp lại được](#kết-quả-lặp-lại-được) |
| Công cụ gọi API bỏ cuộc khi gửi tài liệu dài | Tăng thời gian chờ của công cụ đó. Đọc 100.000 token mất khoảng 80 giây |
