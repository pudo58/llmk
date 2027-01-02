<div align="center">

# LLM Kernel

**Chạy model MoE 35B lớn hơn cả RAM của máy, trên một card đồ hoạ phổ thông 8 GB.**

Runtime suy luận lai CPU + CUDA cho các model MoE Qwen4, Qwen3.x và gpt-oss, cùng các model dense Qwen, Llama và Mistral, viết bằng Rust, không dùng crate ngoài nào.

[![CI](https://github.com/pudo58/llmk/actions/workflows/ci.yml/badge.svg)](https://github.com/pudo58/llmk/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/pudo58/llmk?include_prereleases)](https://github.com/pudo58/llmk/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.98.1](https://img.shields.io/badge/rust-1.98.1-orange.svg?logo=rust)](rust-toolchain.toml)
[![Dependencies: 0](https://img.shields.io/badge/crates.io%20deps-0-brightgreen.svg)](Cargo.lock)
[![CUDA sm_80+](https://img.shields.io/badge/CUDA-sm__80%2B-76B900.svg?logo=nvidia)](#nền-tảng)

[English](README.md) · **Tiếng Việt** · [简体中文](README.zh-CN.md)

</div>

---

## Điểm chính

- **Lớn hơn RAM vẫn chạy.** Trước khi chạy, planner dựa trên kích thước tensor, RAM và VRAM trống để quyết định trọng số nào nằm trên card, nằm trong RAM hay đọc từ SSD. Model 33,6 GiB chạy được trên máy 32 GB.
- **Vài giây là dùng được.** Chữ đầu tiên của câu trả lời ngắn hiện ra sau 4–5 giây từ lúc gõ lệnh, khi model còn đang nạp.
- **Trang chat và API.** `llmk api` mở trang chat và API theo chuẩn OpenAI, có gọi tool. llmk đọc câu hỏi ngay lúc bạn gõ và giữ hội thoại, nên câu sau gần như có chữ ngay.
- **Tài liệu dài.** Qwen4 đọc tới 400.000 token trên card 8 GB và 32 GB RAM. Tài liệu đã đọc thì mở lại sau vài giây, kể cả khi đã tắt llmk.
- **Biết nhường.** Khi game hay ứng dụng khác cần bộ nhớ, llmk trả bớt, vẫn trả lời tiếp, rồi lấy lại sau.
- **Không phải cài thêm gì.** Bảy crate, không lấy gì từ crates.io. Driver CUDA được nạp lúc chạy nên không cần CUDA toolkit; mọi kernel là PTX viết tay nằm trong binary.
- **Kiểm từng bit.** Thay đổi chỉ được nhận khi logits trùng từng byte với bản trước. Số ít thay đổi cố ý đổi cách làm tròn phải qua phép thử KL trước.

## Tài liệu

- [Hướng dẫn dùng](docs/GUIDE.vi.md): chat, API, tài liệu dài, các lệnh và cấu hình
- [Cho người phát triển](docs/DEVELOPER.vi.md): llmk chạy thế nào, kiểm một thay đổi ra sao, những gì đã thử

## Model hỗ trợ

| Kiến trúc | Model | Trạng thái |
| --- | --- | --- |
| `qwen4exp` | Qwen4-35B-A3B | Mục tiêu chính, dùng được mọi tính năng |
| `qwen35moe` | Qwen3.5/3.6-35B-A3B | Chat, API và gọi tool trên CPU và card. Quá 16.384 token thì attention về CPU và chậm đi vài lần |
| `qwen3moe` | Qwen3-30B-A3B | Thử nghiệm: chat, API và gọi tool. Đọc prompt dài nhanh ngang Qwen4 trên RTX 4060 |
| `qwen3`, `qwen2`, `llama` | Qwen3 0.6B–14B, Qwen2.5, Llama 3.1 và 3.2, Mistral 7B | Thử nghiệm: chat, API và gọi tool. Card không chứa hết model thì một phần chạy trên CPU lúc viết; prompt vẫn đọc trên card. Đã thử với Qwen3-0.6B, 4B và 14B, Qwen2.5-1.5B và 7B, Llama-3.2-1B và 3B, Llama-3.1-8B, Mistral-7B-v0.3; chat cần đúng mẫu chat của một trong các model này |
| `gpt-oss` | gpt-oss-20b và 120b (MXFP4) | Thử nghiệm: chat, API và gọi tool. Chạy bản 120b (59 GiB) trên card 8 GB và 32 GB RAM: viết khoảng 7,5 token/s, hơn gấp đôi llama.cpp, và đọc prompt 2.766 token ở khoảng 150 token/s (llama.cpp 23). Prompt ngắn vẫn mất khoảng 10 giây, vì phần lớn expert phải đọc từ SSD. Bản 20b viết khoảng 34 token/s |

Kiến trúc khác bị từ chối khi mở model.

## Hiệu năng

i5-13400F, RAM DDR4 32 GB, RTX 4060 8 GB (PCIe Gen4 x8), Windows 11, `Qwen4-35B-A3B-Q4_K_M.gguf` (33,60 GiB, lớn hơn RAM vật lý).

| Tác vụ | LLM Kernel | llama.cpp b13171 |
| --- | ---: | ---: |
| Đọc prompt 3.999 token | **1.320 token/s** | chưa đo ở độ dài này |
| Viết sau prompt đó | **61,7 token/s** | — |
| Viết sau prompt 400 token, trần RAM 24 GiB (12/12) | **45,9 token/s** | 29,1 token/s |
| Viết với trần RAM 8 GiB (12/12) | **34,8 token/s** | — |

Hai dòng đầu là trung vị của 8 và 4 lượt ngày 24/12/2026 với `--ram 22GiB`. Hai dòng sau đo ở commit `6bf40dd`; llama.cpp chạy cấu hình nhanh nhất của nó trên card này. Qwen3.6 đọc 1.317 token/s. Thêm số đo ở [trang cho người phát triển](docs/DEVELOPER.vi.md#số-đo) và [README tiếng Anh](README.md#detailed-benchmarks).

**Việc agent lúc máy hụt RAM.** OpenCode sửa một lỗi trong dự án Python nhỏ, 6 lượt, máy còn 19 GB RAM trống trước khi mở model (file của `llmk shrink`, ngày 01/01/2027): mỗi lượt mất 36 giây (trung vị), mỗi yêu cầu đợi 1,5 giây và llmk viết khoảng 60 token/s. Bản trước đó (commit `a4005ea`) mất 63 giây, đợi 5,6 giây mỗi yêu cầu và chỉ xong 3 trong 6 lượt trong vòng 5 phút. Phần so với các máy chủ khác nằm ở [trang cho người phát triển](docs/DEVELOPER.vi.md#số-đo).

## Bắt đầu nhanh

Tải gói cho Windows hoặc Linux x86-64 ở [trang phát hành](https://github.com/pudo58/llmk/releases) rồi giải nén, không phải cài gì. Muốn dùng card thì cần driver NVIDIA và card từ đời Ampere (RTX 30xx) trở lên. Bản Linux cần glibc 2.34 trở lên (Ubuntu 22.04+, Debian 12+).

```bash
# Trang chat và API ở http://127.0.0.1:8080
llmk api --model Qwen4-35B-A3B-Q4_K_M.gguf

# Hoặc hỏi một câu trên dòng lệnh
llmk run --chat --model Qwen4-35B-A3B-Q4_K_M.gguf --prompt "Xin chào"
```

llmk tự chọn card, RAM và ngữ cảnh cho máy bạn rồi in ra. Mọi lệnh và cấu hình nằm trong [hướng dẫn](docs/GUIDE.vi.md). Thông báo bằng tiếng Anh, hoặc tiếng Việt khi máy đặt tiếng Việt; chọn bằng `LLMK_LANG=vi` hoặc `en`.

Muốn tự dựng từ mã nguồn thì cần Rust 1.98.1 (ghim trong `rust-toolchain.toml`). File chạy nằm ở `target/release/llmk`:

```bash
git clone https://github.com/pudo58/llmk
cd llmk
cargo build --release
```

## Nền tảng

| Nền tảng | CPU | Card |
| --- | --- | --- |
| Windows x86-64 | ✅ AVX2/FMA, có đường scalar dự phòng | ✅ |
| Linux x86-64 | ✅ | ✅ Đã chạy trên RTX 4090, L40 và RTX PRO 4000 Blackwell |
| Linux aarch64 | ✅ Biên dịch được, đường scalar | ⚠️ Biên dịch được, chưa chạy |

Card cũ hơn Ampere (RTX 20xx, GTX 16xx) không dùng được. Trong container Linux, trần RAM theo giới hạn bộ nhớ của container.

## Đóng góp

```bash
cargo build --release
python -X utf8 ref/check.py        # mọi thứ một thay đổi phải qua; cần card và model
python -X utf8 ref/check.py code   # phần không cần card
```

Quy tắc code mà CI kiểm nằm ở [CLAUDE.md](CLAUDE.md): mỗi file tối đa 650 dòng, mỗi hàm 150 dòng, mỗi kiểu 25 method; hằng số chỉ ở `llmk-consts`; biến `LLMK_*` chỉ đọc qua `llmk-env`. Không có card thì ghi rõ trong pull request phần chưa kiểm. Thay đổi về tốc độ phải giữ logits trùng từng byte và kèm số đo A/B xen kẽ, có trung vị và khoảng.

LLM Kernel là bản hiện thực độc lập. llama.cpp chỉ là mốc tham chiếu bên ngoài về độ đúng và tốc độ.

## Giấy phép

[MIT](LICENSE) © 2026 Thọ Lã Văn (pudo58)
