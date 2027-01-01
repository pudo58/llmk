# Quy tắc code của repo

Áp dụng cho mọi thay đổi trong repo này, dù người viết là Claude, astra, Neon hay agent khác. Năm quy tắc đầu do `python ref/limits.py` kiểm và CI chặn khi vi phạm. Chạy script này trước khi báo xong việc; nó phải in `0 file dài, 0 hàm dài, 0 kiểu nhiều method, 0 const ngoài llmk-consts, 0 chỗ đọc env`.

## Bắt buộc (CI kiểm)

1. **Mỗi file `.rs` hoặc `.py` tối đa 650 dòng.** Khi file vượt khoảng 550 dòng thì tách ngay trong cùng thay đổi, đừng đợi chạm trần. Cách tách:
   - `foo.rs` thêm thư mục `foo/` chứa module con (`foo/bar.rs`).
   - Module con mở đầu bằng `use super::*;`.
   - File cha khai báo `mod bar;` và `use bar::*;`, visibility vừa đủ cho nơi gọi.
   - Test chuyển sang `foo/tests.rs` (hoặc `foo/<nhóm>_cases.rs`), giữ `#[cfg(test)]` ở dòng `mod`.
   - Generator Python dài thì tách kernel sang module riêng, như `gen_gemv.py` + `gemv_*.py`. Đầu ra sinh lại phải trùng byte. Mọi file `.ptx` do một script `gen_*.py` ghi ra; không sửa tay. Hai kernel gần trùng nhau thì dùng chung một khuôn của `ptx_text.py`.
2. **Mỗi hàm tối đa 150 dòng**, trừ test. Hàm mới nên dưới khoảng 120 dòng. Cách tách:
   - Mỗi bước có chú thích sẵn thành một hàm, tên nói việc nó làm. Hàm gọi chỉ còn thứ tự các bước.
   - Trạng thái dùng chung giữa các bước gom vào một struct, như `ChunkRun` (cả lô) và `LayerRun` (một lớp) trong `exp/forward/`, hay `MissJob` trong `exp/ffn/miss.rs`.
   - Giữ đúng thứ tự lệnh xếp lên card và thứ tự huỷ khi lỗi.
   - Tham số kernel dùng `args![...]` (`drv/mod.rs`), không viết từng `addr_of_mut!`.
3. **Mỗi kiểu tối đa 25 method.** Đếm gộp mọi khối `impl X` của kiểu đó; mỗi `impl Trait for X` tính riêng. Kiểu sắp vượt thì chia method theo nhóm chức năng thành trait.
   - `gpu::drv::Device` đã chia sẵn: mỗi file trong `drv/` có một trait (`HcOps`, `MoeBatchOps`, ...), gom ở `drv::ops`. Method mới thêm vào trait của file chứa nó. Doc đặt ở khai báo trait, còn `#[allow(...)]` và `#[cfg(...)]` có ở cả khai báo lẫn impl.
   - Không thêm method vào `impl Device` lõi (`drv/mod.rs`, `launch.rs`, `graph.rs`).
4. **Hằng số cấp module chỉ nằm trong crate `llmk-consts`.** Đặt ở `crates/llmk-consts/src/<crate>/<file>.rs` theo đường dẫn file dùng nó (`cli`, `cpu`, `engine` = llmk-core, `decoder` = llmk-decoder). Chỉ số kernel GPU nằm trong `llmk_consts::decoder::gpu::kernel`; kernel mới lấy chỉ số kế tiếp và thêm tên vào `KERNEL_NAMES`. Hằng số cục bộ trong thân hàm hoặc trong test được phép.
5. **Biến `LLMK_*` chỉ đọc qua `llmk-env`, kể cả trong test và example.** Biến mới:
   - khai báo trong registry `crates/llmk-env/src/lib.rs`;
   - thêm một dòng vào bảng biến môi trường của cả ba bản `docs/GUIDE.md`, `GUIDE.vi.md`, `GUIDE.zh-CN.md`;
   - đọc bằng `llmk_env::TEN.on()`, `.parse()` hoặc `.os()`.
   Giá trị mặc định thật nằm trong code, registry chỉ để hiển thị. Test chạy binary gọi `llmk_env::scrub(&mut cmd)`. Không gọi `std::env::var` ở ngoài `llmk-env`.

## Nên giữ (review kiểm)

- **Một file một nhóm chức năng.** Đặt tên module theo việc nó làm (`miss_card`, `chunk_layer`), không đặt `utils` hay `misc`.
- **Doc tiếng Việt, ngắn.** Nói hàm làm gì và bất biến cần giữ (ví dụ "trùng bit với đường cũ", "flush combine trước launch"). Không kể lại lịch sử thay đổi trong doc.
- **Chữ in ra cho người dùng viết hai thứ tiếng.** Thông báo, câu báo lỗi và trợ giúp đi qua `llmk_env::tr!`, `text!`, `say!`, `show!`, `put!` hay `putln!`: tiếng Việt trước, tiếng Anh sau, cùng placeholder và cùng thứ tự. Câu cho người viết code (`expect`, `assert!`, `panic!`) chỉ cần tiếng Việt. Chuỗi dùng làm khoá lưu xuống file thì không dịch. Chữ của trang chat thêm vào `TEXT` trong `api/page/page.js`. Thư viện mặc định tiếng Việt, `llmk` chọn theo `LLMK_LANG` rồi theo hệ điều hành; test chạy binary gọi `llmk_env::scrub` nên luôn đọc tiếng Việt. `python -X utf8 ref/lang_check.py` liệt kê chuỗi còn thiếu bản tiếng Anh, và `ref/check.py code` chạy nó.
- **Không đổi logic khi tách.** Một thay đổi tách file và một thay đổi sửa phép tính là hai patch riêng. Patch tách file phải cho dump logits trùng byte ở ba nhóm `prompts`, `loading` và `configs` của `ref/check.py`.
- **Trước khi báo xong:** chạy `python -X utf8 ref/check.py`, phải in `ĐẠT`. Lệnh này gồm định dạng, giới hạn của repo, clippy, test, biên dịch cho ARM và các phép so logits trên model thật ([cách kiểm](docs/DEVELOPER.vi.md#kiểm-một-thay-đổi)). Máy không có card thì chạy `ref/check.py code` và nói rõ phần card chưa kiểm.

## Tài liệu

Tài liệu chỉ gồm hai trang, mỗi trang ba ngôn ngữ: `docs/GUIDE*.md` cho người dùng, `docs/DEVELOPER*.md` cho người phát triển. Đừng tạo thêm file. Đổi cách dùng hay hành vi thì sửa cả ba bản cùng lúc. Kết quả đo của một thử nghiệm ghi vào commit; ý tưởng không giữ thì thêm một dòng vào mục "Đã thử và bỏ".
