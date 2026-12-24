# Refactor cấu trúc V3 (15/12/2026)

Đợt này chỉ đổi cách tổ chức mã, không đổi phép tính. Sau refactor:

- mỗi file nguồn (`.rs` và `.py`) dài tối đa 650 dòng;
- mỗi kiểu có tối đa 25 method (method của các khối `impl` cùng kiểu cộng lại, mỗi `impl Trait` tính riêng);
- mọi hằng số cấp module nằm trong crate `llmk-consts`;
- mọi lần đọc biến `LLMK_*`, kể cả trong test và example, đi qua `llmk-env`;
- mỗi hàm ngoài test dài tối đa 150 dòng (thêm ngày 24/12/2026, xem [đợt tách hàm](#đợt-tách-hàm-24122026)).

`ref/limits.py` kiểm các quy tắc này và trả mã thoát khác 0 khi có vi phạm. CI chạy script này ở job Linux.

## Quy ước khi thêm mã

- **Hằng số:** khai báo trong `crates/llmk-consts/src/<crate>/<file>.rs`, theo đúng đường dẫn file dùng nó. Tên module theo crate: `cli` (llmk-cli), `cpu` (llmk-cpu), `engine` (llmk-core), `decoder` (llmk-decoder). Chỉ số kernel GPU nằm ở `decoder::gpu::kernel`. File nguồn nhập lại bằng `use llmk_consts::...`, giữ visibility cũ (ví dụ `pub(crate) use`). Hằng số cục bộ trong hàm hoặc trong test vẫn khai báo tại chỗ.
- **Biến môi trường:** khai báo trong registry của `llmk-env`, đọc qua `llmk_env::TEN.on()`, `.parse()` hoặc `.os()`. Test chạy binary gọi `llmk_env::scrub(&mut cmd)` để xoá mọi `LLMK_*` của người chạy test khỏi tiến trình con. Test `only_llmk_env_reads_the_environment` giờ quét mọi file ngoài `llmk-env`, không chỉ `src`.
- **File dài:** tách thành module con cùng tên thư mục (`foo.rs` + `foo/bar.rs`). Module con dùng `use super::*;`, file cha khai báo `mod bar;` và `use bar::*;` với visibility đủ cho nơi gọi.

## `Device` và `Runtime`: method theo trait

`gpu::drv::Device` có 162 method. Phần lõi (`drv/mod.rs`, `launch.rs`, `graph.rs`, tổng 21 method) vẫn là `impl Device`. Phần còn lại chia thành trait, mỗi file một trait:

| Trait | File | Nội dung |
|---|---|---|
| `AttnOps` | `drv/attn.rs` | attention decode (chuẩn bị, split-K, merge) |
| `DenseOps`, `DenseAttnOps` | `drv/dense.rs`, `drv/dense/attn.rs` | đường dense của prefill theo lô |
| `GdnOps`, `GdnKernelOps` | `drv/gdn.rs`, `drv/gdn/kernels.rs` | DeltaNet: các pha, từng kernel |
| `GemvOps`, `GemvRowsOps` | `drv/gemv.rs`, `drv/gemv/rows.rs` | GEMV, GEMM nhiều hàng |
| `HcOps`, `HcBatchOps` | `drv/hc.rs`, `drv/hc/batch.rs` | HC decode, HC theo lô |
| `MemOps`, `CopyOps` | `drv/mem.rs`, `drv/mem/copy.rs` | cấp phát, chép host/device |
| `MoeOps`, `MoeManyOps`, `MoeBatchOps` | `drv/moe.rs`, `drv/moe/many.rs`, `drv/moe/batch.rs` | MoE decode, nhiều token, theo lô |
| `MoeGroupOps` | `drv/moe_group.rs` | GEMM FP16 cho nhóm expert nóng |

Mọi trait được nhập lại ở `drv::ops`. Nơi gọi method của `Device` thêm `use crate::gpu::drv::ops::*;` (`rt.rs` đã có, module con của `rt` nhận qua `use super::*`). Doc của method nằm ở khai báo trait. Thuộc tính `#[allow(...)]` và `#[cfg(test)]` có ở cả khai báo lẫn impl.

`gpu::rt::Runtime` có 36 method. 19 method trạng thái giữ ở `rt/state.rs`, 17 method cache expert chuyển sang trait `ExpertCache` (`rt/cache.rs`, chỉ dùng trong `rt`).

## Các file lớn đã tách

- `exp/forward.rs`: `chunk_dev` (901 dòng) thành `ChunkRun` (trạng thái của một lô: buffer cấp lười, bộ đếm thời gian, cờ) cùng 5 bước theo lớp trong `forward/chunk_layer.rs` và `forward/chunk_ffn.rs`. Các bước là PLE, DeltaNet lượt 1, attention theo lô, khối còn lại, FFN. `dense` đứng trước `tmp` trong `ChunkRun` để thứ tự huỷ khi lỗi giữ như cũ.
- `exp/ffn.rs`: `chunk_cpu` (612 dòng) thành `MissJob` và `CardState` cùng các hàm `miss_plans`, `miss_layer`, `upload_overlap`, `hot_groups`, `upload_plain`, `gemm_outs`, `token_outs`, `admit_misses` (`ffn/miss.rs`, `ffn/miss_card.rs`). Phần còn lại của `ffn.rs` chia vào `step`, `step_dev`, `stats`, `chunk`.
- `gpu/rt.rs`, `gpu/mod.rs`, `drv/*`, `decoder.rs`, `decode.rs`, `moe.rs`, `session/mod.rs`, `plan/perf.rs`, `cache/mod.rs`, `tune.rs`: tách theo nhóm chức năng, test inline chuyển sang `tests.rs`.
- `gpu/gen_gemv2.py`: còn phần ghép `gemv.ptx`. Kernel nằm ở `gemv2_vec.py`, `gemv2_gdn.py`, `gemv2_multi.py`, `gemv2_rows.py`. Sinh lại cho `gemv.ptx` trùng SHA với bản trước refactor.

## Đợt tách hàm (24/12/2026)

Trước đợt này 17 hàm ngoài test dài hơn 150 dòng, dài nhất 326. Giờ dài nhất 141 dòng. Không đổi phép tính, thứ tự lệnh trên card hay thứ tự huỷ khi lỗi.

Prefill theo lô (`exp/forward/`), theo thứ tự chạy:

| File | Nội dung |
|---|---|
| `prefill.rs` | Lối vào: chọn đường, cấp residual cho cả lô, lượt kiểm D5, làm nóng cache |
| `chunk.rs` | `chunk_dev`: gom hàng PLE, chạy lần lượt các lớp, đọc residual cuối |
| `chunk_run.rs` | `ChunkRun`: vùng tạm, bộ đếm thời gian và việc mọi bước dùng chung (HC cả lô, cổng, combine) |
| `chunk_layer.rs` | `LayerRun`: một lớp; PLE và lượt 1 của DeltaNet |
| `chunk_attn.rs` | Attention cả lô |
| `chunk_block.rs` | Chọn đường cho khối; lượt 2 của DeltaNet và đường từng token |
| `chunk_route.rs` | Router: trên CPU, cả lô, lượt kiểm, từng token |
| `chunk_ffn.rs` | Expert trượt, combine, chép trước expert lớp sau |

Chỗ khác:

- `exp/forward/step.rs`: một token decode, tách khỏi `prefill.rs`.
- `exp/ffn/token.rs`: chia expert của một token giữa card và CPU. `step` và `step_dev` dùng chung, trước đây mỗi bên viết một bản.
- `exp/attn/card.rs`: attention một token, gồm chọn vị trí, lõi trên card và lõi CPU.
- `gpu/drv/attn/step.rs`: các bước của `attn_step`. `Tmp` tính chỗ trong scratch, `Cache` là K/V của lớp.
- `gpu/drv/moe.rs`: `ExpertMats` giữ hình dạng expert và phần shared, dùng chung cho `moe_gpu` và `moe_gpu_many`.
- `gpu/drv/mod.rs`: macro `args!` thay 73 mảng con trỏ tham số viết tay.

Tách ra mới thấy `delta_tail` có tham số `o_out` luôn bằng 0 và một nhánh không bao giờ chạy tới, nên đã bỏ.

## Kiểm chứng

Bản trước refactor là MAIN34; bản sau là `REF34.exe`.

| Kiểm tra | MAIN34 | REF34 |
|---|---|---|
| fmt, Clippy release `-D warnings` | sạch | sạch |
| `cargo check --target aarch64-unknown-linux-gnu` | sạch | sạch (cảnh báo dead code có từ trước) |
| test release | 233 đạt, 17 bỏ qua | 233 đạt, 17 bỏ qua |
| `ref/limits.py` | 19 file dài, 2 kiểu nhiều method, 176 const, chỗ đọc env trong test | 0 vi phạm |
| ma trận 14 cấu hình HC0, dump logits (so `acc-r8h`) | 0/14 lệch | 0/14 lệch |
| cổng m5 (HC5 mặc định), 12 prompt, dump logits (so `gate/m5`) | — | 0/12 lệch |

REF34 có SHA `909bc58926cd1edd`. Log nằm ở `v3_1213/refactor/verify-ref34/`, `acc-ref34/`, `gate-m5-ref34/`.

A/B 2 cặp xen kẽ, docs_4000, `LLMK_GPU_PIN_RAM=20`, 256 token sinh. Máy rỗi, không có FFmpeg, slot thực cấp 2.719 ở mọi lượt:

| | Prefill median (khoảng) | Gen median (khoảng) |
|---|---|---|
| MAIN34 | 602,16 (601,78–602,55) | 41,39 (40,49–42,30) |
| REF34 | 601,40 (599,79–603,02) | 40,64 (39,28–42,00) |

Tỷ lệ prefill REF34/MAIN34 theo cặp là 0,997 và 1,001 (median 0,999, ΔT median −8 ms), nên prefill không đổi. Tỷ lệ gen theo cặp là 0,970 và 0,993, nhưng hai bên không sinh cùng một đoạn văn bản. Ở cặp 1, cả hai bản sinh trùng 4.256/4.256 ID. Ở cặp 2, cả MAIN34 lẫn REF34 đều lệch khỏi lượt 1 từ ID sinh thứ 36, và mỗi bản đi một nhánh khác nhau. Đây là hiện tượng đã có từ trước refactor (Neon gặp đúng điểm tách này trên MAIN32). Tốc độ decode phụ thuộc vào văn bản sinh ra, nên chênh lệch gen ở cặp 2 không dùng làm kết luận được. Hai dump logits ở trên trùng từng byte.
