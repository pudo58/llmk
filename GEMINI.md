# Hướng dẫn cho agent

Quy tắc code bắt buộc của repo: [docs/QUY_TAC_CODE.md](docs/QUY_TAC_CODE.md)

Tóm tắt: file `.rs`/`.py` tối đa 650 dòng, mỗi hàm tối đa 150 dòng (trừ test), mỗi kiểu tối đa 25 method, hằng số cấp module chỉ trong crate `llmk-consts`, biến `LLMK_*` chỉ đọc qua `llmk-env`. Chạy `python ref/limits.py` trước khi báo xong.
