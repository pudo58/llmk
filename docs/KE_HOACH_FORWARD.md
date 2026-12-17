# Kế hoạch forward Qwen4-35B-A3B (mốc 4 → 7)

Tài liệu này mô tả đường đi **từ trạng thái hiện tại** tới `llmk run` sinh token greedy khớp llama.cpp. Chi tiết workspace và quyết định chung nằm ở [KE_HOACH_KERNEL_RUST.md](KE_HOACH_KERNEL_RUST.md). Định lý byte và thời gian: [DINH_LY_TRUYEN_THAM_SO.md](DINH_LY_TRUYEN_THAM_SO.md), [DINH_LY_THOI_GIAN_TOKEN.md](DINH_LY_THOI_GIAN_TOKEN.md).

## Trạng thái hiện tại (cập nhật)

| Thành phần | Trạng thái |
|---|---|
| Mốc 0–3 | Xong: probe, GGUF, planner, expert cache, `RowCache`, `Session::open`, `with_expert`, `gather_tensor_rows`. |
| Mốc 4–6 | Xong trên fixture nhỏ: GEMV Q4_K, MoE một lớp, một nhóm lớp + golden. |
| `HotPool` | `Session::open` nạp tensor `Resident` vào RAM (`resident_tensor`). |
| `llmk run` / `bench` | Greedy decode qua `llmk_decoder::decode`; exit 1 nếu plan/ decode lỗi, exit 0 khi in xong token ids. |
| Forward API | `QwenForwardSession` / `GreedyDecoder::step_token` trong `llmk-decoder`. `llmk_core::Session::step_token` cố ý trả `ForwardPending` (chỉ I/O + cache). |
| Mốc 7 (nghiệm thu) | **Chưa xong**: 128 token greedy khớp llama.cpp trên GGUF 35B thật; map tensor DeltaNet/QSA đầy đủ. |
| `llmk-cpu` | Scalar F32/BF16/Q8_0/Q4_K/Q5_0. Chưa AVX2 (mốc 8). |
| `ref/` | Fixture block group + hướng dẫn baseline `LLAMACPP_BASELINE.md`. |

**Ràng buộc giữ nguyên:** không crate ngoài, logits chuẩn scalar FP32, cộng expert theo id tăng dần, GGUF gốc, MTP/vision tắt, context nghiệm thu 4096.

---

## Tổng quan bốn mốc forward

```text
  [4 GEMV + dequant] ──► [5 MoE một lớp + Session]
         │                        │
         └──────────┬─────────────┘
                    ▼
         [6 một nhóm lớp + fixture]
                    │
                    ▼
         [7 full 40 lớp + 128 token vs llama.cpp]
```

Mốc 4–6 chỉ cần GGUF nhỏ trong test. Mốc 7 cần file ~36 GB và ~40 GB trống trên ổ đích.

---

## Mốc 4 — GEMV và giải lượng tử

### Mục tiêu

Mọi nhân ma trận-vector trong forward đọc trọng số đúng layout GGUF và ra FP32 trong ngưỡng fixture. Q4_K là kiểu bắt buộc cho model nghiệm thu.

### Việc phải làm

1. **`llmk-cpu`**
   - Hàm `dequant` theo `GgmlType` (ít nhất Q4_K, Q5_0; Q8_0/BF16 đã có phần GEMV).
   - `gemv_q4_k`, `gemv_q5_0` (scalar): một block 256 weight, scale theo spec GGUF.
   - Trait `Gemv` (hoặc enum backend): `y = W x` với `W` là slice bytes + metadata (rows, cols, ty).

2. **`ref/`**
   - `ref/REVISION`: commit Transformers / tensor naming Qwen4 đã ghim.
   - Script Python (hoặc Rust trong `tests/fixtures`) sinh vài ma trận nhỏ + vector `x` + `y` kỳ vọng FP32 (hoặc tolerance cho Q).
   - File binary hoặc embed trong test; **không** cần model 36 GB.

3. **Kiểm tra**
   - `cargo test -p llmk-cpu`: từng dtype, kích thước lẻ (không chia hết block).
   - Sau scalar ổn: module `simd` (AVX2) cho Q4_K và Q8_0, cùng ngưỡng sai số.
   - Lệnh phụ (tùy chọn): `llmk gemv-bench` in GB/s một ma trận lớn — so với `bench/q4_gemv.c` trên cùng máy.

### Xong khi

- Mọi test fixture mốc 4 pass với scalar; SIMD pass cùng ngưỡng.
- Có thể gọi `gemv_q4_k` từ test đọc tensor Q4_K trong GGUF nhỏ tự tạo.

### Không làm ở mốc 4

- Router, DeltaNet, attention đầy đủ.
- Đọc cả file 35B từ đĩa trong CI.

---

## Mốc 5 — MoE một lớp + nối Session

### Mục tiêu

Một khối MoE (router → top-8 → SwiGLU từng expert + shared expert) cho logits hidden **bit-exact** (FP32), dù mọi expert nằm trong RAM hay chỉ hai slot LRU.

### Việc phải làm

1. **`llmk-decoder/src/moe.rs`** (tên gợi ý)
   - Router: GEMV lên logits expert, softmax FP32, chọn top-8 (thứ tự tie-break cố định, ghi trong test).
   - Shared expert: resident, một lần GEMV/SwiGLU.
   - Routed: vòng `for id in top_k_sorted { session.with_expert(layer, id, |w| swiglu(...)) }`, cộng dồn bằng `sum_in_id_order`.
   - SwiGLU: `silu(gate(x)) * up(x)` qua down; ba ma trận Q4_K per expert.

2. **Resident cho MoE thử**
   - Trong test: tensor router + shared nhỏ trong GGUF; **hoặc** `HotPool` trong `Session` nạp tensor `Resident` cần cho một lớp (xem mục “Resident pool” bên dưới).

3. **Kiểm tra**
   - Config nhỏ: 4 expert, top-2, hidden 32, intermediate 16.
   - Đường A: preload tất cả expert. Đường B: `ExpertCache` 2 slot, cùng input → cùng output từng bit.
   - Đếm `read_count` đường B ≥ số expert distinct.

### Xong khi

- Test MoE nhỏ pass hai đường A/B.
   - Lỗi tensor/router in đúng tên hoặc `(layer, expert)`.

---

## Mốc 6 — Một nhóm lớp (DeltaNet + QSA + n-gram)

### Mục tiêu

Một **nhóm** đúng kiến trúc Qwen4 thu nhỏ: ví dụ 1×(3×DeltaNet+MoE) + 1×(QSA+MoE), residual bốn nhánh, n-gram ở lớp tương ứng lớp 2 trong config thật (trong fixture có thể là lớp 1).

### Việc phải làm

1. **Tách module** trong `llmk-decoder` (theo [KE_HOACH_KERNEL_RUST.md](KE_HOACH_KERNEL_RUST.md) §2):
   - `embedding.rs` — gather một hàng qua `Session`.
   - `residual4.rs` — trộn/cộng bốn stream.
   - `deltanet.rs` — gated DeltaNet + trạng thái recurrent (cấp theo `ctx`).
   - `qsa.rs` — sparse attention: indexer chọn block/token, KV ring tối đa 2048 slot/lớp (config metadata).
   - `ngram.rs` — 16 hàng từ `(t,t-1,t-2)`, conv ngắn, cổng vào 4 nhánh.
   - `block_group.rs` — ghép thứ tự một nhóm.

2. **`Session` / trạng thái phiên**
   - `QwenSession` bọc `llmk_core::Session` + buffer activation + `DeltaNetState` + `QsaCache` theo `ctx` đã khai báo lúc `open`.
   - `state_bytes` trong plan phải ≥ ước lượng KV + DeltaNet (cập nhật công thức trong `plan_file` khi biết dtype và số lớp QSA).

3. **N-gram trước lớp 0**
   - Trong `step_token`: phát `gather_tensor_rows` n-gram (và embedding) trước khi vào lớp 0; phần conv/chạy song song là mốc 8.

4. **`ref/`**
   - Fixture teacher-forced: chuỗi token ngắn, hidden sau mỗi sublayer (hoặc checksum SHA256 vector) từ Python tham chiếu.
   - Test Rust đọc fixture, chạy một nhóm, so sánh.

### Xong khi

- `cargo test -p llmk-decoder` khớp fixture trên config nhỏ (không cần 40 lớp).
- Trạng thái DeltaNet và chỉ số block QSA sau bước cuối khớp file golden.

### Rủi ro cần khóa sớm

- Đặt tên tensor GGUF vs code `classify` — liệt kê tensor bắt buộc một lớp trong comment test đầu tiên mở file Qwen4 thật (khi có).
- RoPE, norm (RMS), dtype lượng tử từng proj — bảng trong `ref/TENSORS_ONE_LAYER.md` (tự thêm khi parse file thật).

---

## Mốc 7 — Decode đầy đủ 35B

### Mục tiêu

`llmk run --model … --ids-file … --ctx 4096 --max-new 128 --ram …` sinh 128 token greedy, **cùng id** với llama.cpp (MTP tắt, cùng file GGUF Q4_K_M).

### Việc phải làm

1. **Mười nhóm lớp** — lặp module mốc 6 với metadata từ GGUF: 40 lớp, 10 nhóm, n-gram tại lớp 2 (index 1-based theo modeling).

2. **Resident pool**
   - Lúc `Session::open` (hoặc `QwenSession::open`): sau `can_run`, **mmap hoặc đọc một lần** toàn bộ tensor `Resident` vào `HotPool` (không gồm Gather/Ngram/Expert).
   - GEMV resident trỏ vào `HotPool`; chỉ expert đi cache.

3. **`step_token`**
   - Teacher-forcing cho prompt ids; autoregressive cho `max_new`.
   - Cuối: norm + `output.weight` GEMV + argmax greedy.

4. **CLI**
   - `run`/`bench` exit 0 khi sinh xong; in token ids (hoặc `--json` cho bench mốc 8).
   - Giữ exit 2 chỉ khi build thiếu tính năng compile-time (nếu còn feature flag).

5. **Nghiệm thu**
   - Máy có file GGUF và RAM theo `plan`.
   - So 128 id với llama.cpp cùng flags (document trong `ref/LLAMACPP_BASELINE.md`: commit, command line).

### Xong khi

- 128 token khớp.
- `llmk plan` với cùng `--ram` đã `can_run: yes` trước khi chạy.

---

## Resident pool (xuyên mốc 5–7)

Planner đã tính `pinned_bytes`. Runtime cần:

```text
HotPool {
  blobs: Vec<(tensor_name, Arc<[u8]> hoặc Vec<u8>)>,
  index: HashMap<name, slice>,
}
```

- Mở file GGUF, với mỗi tensor `Resident`: `read_at(data_start+offset, nbytes)` một lần (hoặc map).
- `state_bytes` trừ ra buffer KV/DeltaNet **không** nằm trong GGUF — cấp phát riêng trong `QwenSession`.
- Nếu `pinned + state > ram` → đã chặn ở `can_run`; không cố chạy.

Thứ tự implement: **trước mốc 7 bắt buộc**; mốc 5 có thể dùng tensor resident embed trong GGUF test nhỏ.

---

## Trait `Gemv` và ranh giới crate

```text
llmk-cpu:   trait Gemv { fn gemv(ty, w, rows, cols, x, y) }
llmk-decoder: chỉ gọi trait, không unsafe
llmk-core:  Session, cache, không biết Q4 math
```

Forward graph không gọi `open()` GGUF mỗi token — chỉ đọc qua `HotPool`, `with_expert`, `gather_tensor_rows`.

---

## Thứ tự viết đề xuất (từng PR nhỏ)

| Bước | Nội dung | Test |
|---:|---|---|
| 4a | Dequant block Q4_K + unit block | `llmk-cpu` |
| 4b | `gemv_q4_k` scalar + fixture `ref` | `llmk-cpu` |
| 4c | Q5_0 scalar | `llmk-cpu` |
| 4d | AVX2 Q4_K/Q8_0 | `llmk-cpu` + so GB/s |
| 5a | SwiGLU + router FP32 | unit |
| 5b | MoE + `Session::with_expert` | integration GGUF nhỏ |
| 6a | Embedding + residual4 | unit |
| 6b | DeltaNet nhỏ + state | fixture |
| 6c | QSA nhỏ + KV ring | fixture |
| 6d | N-gram gather + conv | fixture |
| 6e | Một nhóm ghép | golden file |
| 7a | `HotPool` + load resident | plan + test file nhỏ |
| 7b | 10 nhóm loop + `step_token` | model thật |
| 7c | So llama.cpp 128 token | manual + ghi log |

---

## Mốc 8 (sau forward đúng)

Không chặn mốc 7. Khi logits đúng: threading GEMV, prefetch n-gram, đo tok/s và phân loại thời gian (GEMV / expert miss / gather). Chi tiết giữ ở [KE_HOACH_KERNEL_RUST.md](KE_HOACH_KERNEL_RUST.md) mốc 8.

---

## Việc cố ý để sau mốc 7

- MTP, vision, GPU Vulkan.
- Pin khối expert theo `DINH_LY_CACHE_MOE.md` (cần trace router).
- `O_DIRECT` trên cache expert (ưu tiên sau khi đo RAM ảo vọng mốc 8).
- Đổi định dạng pack file.

---

## Định nghĩa “xong” cho người đọc plan

| Mốc | Một câu |
|---|---|
| 4 | Kernel nhân Q4_K đúng số trên tensor GGUF nhỏ. |
| 5 | Một lớp MoE + cache expert cho cùng logits. |
| 6 | Một nhóm kiến trúc Qwen4 khớp golden Python. |
| 7 | `llmk run` 128 token greedy khớp llama.cpp trên file Q4_K_M thật. |

Khi bắt đầu mốc 4, cập nhật `ref/REVISION` và commit fixture đầu tiên cùng PR `gemv_q4_k`.