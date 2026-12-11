# Ghi chú cho agent (llmk)

Tài liệu này ghi lại việc agent đã làm trong phiên gần nhất và trạng thái còn dở, để phiên sau không phải đoán lại.

## Workspace

- Thư mục làm việc: `c:\Users\tholv\Desktop\llm-kernel`
- Rust workspace: `llmk-core`, `llmk-cpu`, `llmk-qwen4`, `llmk-cli`, thư mục `ref/`
- Trọng tâm sản phẩm: Qwen4 MoE, planner-first (không phải clone llama.cpp)

## Code / mốc đã triển khai (tóm tắt)

### Decode và stack

- `GreedyDecoder`, `decode()`, CLI `llmk run` / `bench` trên toy GGUF.
- `block_group_load.rs`: tensor `llmk.bg{N}.*`, `load_or_fallback`, MoE qua `moe_layer_session`.
- `stack_map.rs`: map nhóm ↔ `blk.{N}`, `BlkMoeNames`, `moe_geom_from_index`.
- `forward_session.rs`: `QwenForwardSession`; `GreedyDecoder::step_token`, `session()`.
- `toy_gguf.rs`: tùy chọn `with_blk_moe`, `moe_layers`.

### Planner / lý thuyết / CLI

- `DINH_LY_TOI_UU.md`: các định lý tối ưu planner.
- `llmk-core`: `perf.rs` (`optimal_spare_split`, `feasible_misses_hierarchy`, …), `plan/estimate.rs` (`plan_token_estimate`, `bandwidths_from_probe`).
- `llmk plan`: chạy probe, in băng thông, bound tok/s, feasible misses, overlap gain, `preload_rank`.

### Test / chất lượng (lần kiểm tra cuối trong phiên)

- `cargo test --workspace` — pass.
- `cargo clippy --workspace --all-targets -- -D warnings` — pass.
- Test llama.cpp baseline greedy 128: `llamacpp_greedy_128.rs` — `#[ignore]` (cần GGUF thật ~36GB).

### Tài liệu đã cập nhật

- `ref/LLAMACPP_BASELINE.md`, `ref/README.md`, `KE_HOACH_FORWARD.md`, help CLI (`print.rs`).

### Chưa xong (mốc 7 / sản phẩm)

- Greedy 128 token khớp llama.cpp trên GGUF thật + `ref/fixtures/greedy_128_ids.txt`.
- Map tensor đầy đủ (DeltaNet/QSA từ GGUF thật, không chỉ `llmk.bg*`).
- Full Q4_K_M 40 lớp, overlap I/O thật trong `Session`, multi-model / full graph trong core.

## Git và Origin

### Đã làm

1. Khởi tạo git local (`main`).
2. Tạo repo trên Cursor Origin: **th-l-v-n/llmk** (private).
   - Clone HTTPS: `https://origin.cursor.com/th-l-v-n/llmk.git`
   - SSH: `git@origin.cursor.com:th-l-v-n/llmk.git`
3. Commit gốc: **`e0df475`** — *"Initial llmk runtime: core planner, qwen4 greedy decode, and CLI."* (93 file).
4. Remote `origin` trỏ HTTPS (đã từng thử SSH khi debug push).

### Chưa làm được từ agent (Windows native)

- **`git push` chưa lên Origin** — repo trên server vẫn trống (không có `main` trên remote khi kiểm tra qua Origin API).
- HTTPS: `git push` / `ls-remote` treo hoặc lỗi tại **Git Credential Manager** (autodetect host >2s); agent không có UI đăng nhập.
- **Origin CLI** (`origin auth login`): installer từ chối OS native Windows (chỉ macOS / Linux / WSL); WSL trên máy user lỗi mount VHDX.
- SSH: `git push` báo *"this SSH key is not registered to a Cursor account"* — cần đăng ký public key trong Cursor Codebase (ví dụ `C:\Users\tholv\.ssh\id_ed25519.pub`).
- `gh` / GitHub: không dùng trong phiên này trừ khi user thêm remote khác.

### Việc agent / user nên làm tiếp để đẩy code

1. **SSH (khuyên dùng trên Windows):** đăng ký SSH key trên Cursor →  
   `git remote set-url origin git@origin.cursor.com:th-l-v-n/llmk.git` → `git push -u origin main`
2. **HTTPS:** chạy `git push -u origin main` trong terminal trên máy user (có GCM/UI), hoặc sửa WSL rồi `origin auth login`.
3. Sau push thành công: kiểm `git branch -vv` có `origin/main`, hoặc Origin UI / `list_commits` API.

**Lưu ý:** Chỉ commit khi user yêu cầu. File `agents.md` này có thể commit cùng lần push đầu nếu user đồng ý.

## Quy ước khi agent tiếp tục

- `Session::step_token` trong core vẫn trả `ForwardPending` — forward đầy đủ nằm ở `llmk-qwen4`.
- Đừng force-push `main` trừ khi user yêu cầu rõ.
- Không in token / API key vào chat hoặc vào repo.