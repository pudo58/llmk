# Fixture tham chiếu (mốc 4–6)

Định lý tối ưu planner (chứng minh + map hàm `llmk_core`): [DINH_LY_TOI_UU.md](../docs/DINH_LY_TOI_UU.md).

Thư mục này giữ config thu nhỏ, trace router và vector kỳ vọng để đối chiếu GEMV, MoE và một nhóm lớp Qwen4.

| Fixture | Mốc | Test |
|---|---|---|
| `fixtures/q4k_block_256.json` | 4 | `llmk-cpu` Q4_K |
| `fixtures/block_group_small.json` | 6 | `llmk-decoder/tests/block_group_golden.rs` |

Checksum hidden / DeltaNet / chỉ số QSA trong JSON trùng `crates/llmk-decoder/tests/golden_fixture.rs`. Cập nhật bằng:

```bash
cargo test -p llmk-decoder record_golden_checksums -- --ignored --nocapture
```

Ghi `REVISION` khi đã ghim commit modeling Transformers/Qwen4 thật.

### Stack `blk.{N}` (mốc 7)

- Một **nhóm** = 4 lớp: `blk.{4g}..blk.{4g+3}` (MoE router/shared resident; routed qua `ExpertCache`).
- N-gram: `blk.{L}.per_layer_token_embd.weight` (metadata `llmk.block_group.ngram_blk`, mặc định `1`).
- DeltaNet/gates toy vẫn có thể dùng `llmk.bg{g}.*`; thiếu gói nhóm `g` thì fallback heap nhóm 0.
- Nghiệm thu 128 token: `ref/LLAMACPP_BASELINE.md`, test `#[ignore]` `llamacpp_greedy_128.rs`.

### Tensor `llmk.bg0.*` (toy / CI)

Bật `llmk.block_group.enable = 1` và resident F32: `mix_gates`, `scatter_gates`, `dn_w_z/s/u/o`, tùy chọn `norm`, `ngram_kernel`, `ngram_branch_gates`. Metadata: `llmk.block_group.hidden`, v.v. `GreedyDecoder::open` tự gắn `BlockGroupRunner`. Sinh file mẫu: `write_toy_decode_gguf` trong `llmk-decoder`.