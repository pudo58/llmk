# Công thức thời gian token trên đường GPU (RTX 4060 + i5-13400F)

> **14/12/2026:** phần decode của tài liệu này đã lỗi thời (viết trước G1–G4). Công thức và hằng số hiện hành ở [MO_HINH_HIEU_NANG](MO_HINH_HIEU_NANG.md).

Bổ sung cho [định lý thời gian token](DINH_LY_THOI_GIAN_TOKEN.md). Định lý đó tính theo byte/băng thông RAM–SSD. Trên đường `--gpu` hiện tại, byte không còn là khoản lớn nhất: số lần **CPU đợi card** mới là khoản lớn nhất. Tài liệu này là giả thuyết để Claude phản biện, chưa phải định lý đã chứng minh.

## 1. Phần cứng DESKTOP-9BN2C6F

| Thành phần | Thông số | Băng thông lý thuyết |
|---|---|---|
| GPU | RTX 4060 8 GiB, GDDR6 128-bit, 8501 MHz (17 Gbps) | \(B_{\mathrm{vram}} \approx 272\) GB/s |
| PCIe | Gen4 x8 | \(B_{\mathrm{pcie}} \approx 15.8\) GB/s (thực tế ~12–13) |
| RAM | 2×16 GB DDR4-2666, hai kênh | \(B_{\mathrm{ram}} \approx 42.7\) GB/s (thực tế ~30–35) |
| CPU | i5-13400F, 10 nhân / 16 luồng | |

## 2. Công thức

\[
T_{\text{token}} \approx \underbrace{\frac{W_{\text{hot}} + (A-M)E}{B_{\text{vram}}}}_{T_{\text{vram}}}
+ \underbrace{\max\!\Big(0,\ \frac{ME}{B_{\text{ram}}^{\text{cpu}}} - T_{\text{overlap}}\Big)}_{\text{expert trượt trên CPU}}
+ \underbrace{N_{\text{sync}}\, t_{\text{rt}}}_{\text{đợi card}}
+ T_{\text{host}}
\]

- \(W_{\text{hot}}\): byte resident đọc mỗi token. Phần ghim lên card là 1.52 GiB ≈ 1.63 GB (attention, DeltaNet, shared expert, HC, router, `output.weight` 0.39 GiB).
- \(A = 320\) lượt expert/token (40 lớp × 8). \(E = 1\,769\,472\) byte (Q4_K, 3 × 512 × 2048).
- \(M\): số expert trượt cache VRAM mỗi token. Đo được \(M \approx 19.7\) (hit 297.5).
- Expert trượt được tính trên CPU **song song** với MoE trên card. \(\texttt{LLMK\_GPU\_INSERT}=2\) chép tối đa 2 expert/lớp lên card trên stream copy riêng (evict ≈ 22/token ≈ 39 MB/token qua PCIe, ≈ 3 ms, chồng được với kernel).
- \(N_{\text{sync}}\): số lần host đợi card mỗi token (`cuStreamSynchronize` + `cuMemcpyDtoH`). \(t_{\text{rt}}\): chi phí một vòng HtoD → launch → sync → DtoH trên WDDM, không tính thời gian kernel.
- \(T_{\text{host}}\): phần CPU chạy nối tiếp khi card rảnh: attention core, softmax/top-k router, PLE trên CPU, tra tensor theo tên (`format!` + quét tuyến tính `index.tensors`), cấp phát `Vec` trong `f32_named`.

## 3. Trần phần cứng

\[
T_{\text{vram}}^{\min} = \frac{1.63\,\text{GB} + 320 \times 1.77\,\text{MB}}{272\,\text{GB/s}} = \frac{2.20\,\text{GB}}{272\,\text{GB/s}} \approx 8.1\ \text{ms} \Rightarrow \approx 124\ \text{token/s}.
\]

Với \(M = 19.7\) và hit cache \(\approx 94\%\), phần CPU (\(19.7E \approx 35\) MB ở ~30 GB/s ≈ 1.2 ms) và PCIe (≈ 3 ms) nằm dưới 8.1 ms nếu chồng hoàn toàn, nên trần thực tế vẫn **≈ 110–120 token/s**. Đo được 38–41 ms/token, tức hiệu suất băng thông VRAM chỉ ≈ 20–21%. **≈ 30 ms/token là overhead**, không phải byte.

## 4. Hiệu chỉnh \(t_{\text{rt}}\) từ thí nghiệm (12/12/2026)

Hai thay đổi chỉ bớt lần đợi/chép, không đổi phép tính (token sinh ra trùng bit với bản trước):

| Thay đổi | Bớt mỗi token | \(\Delta\) đo được | Suy ra |
|---|---|---|---|
| Gộp q/k/v/indexer-k của attention thành một lần đợi | 3 sync × 10 lớp attention = 30 | attn_ms 6.98 → 6.24 (−0.74 ms) | \(t_{\text{rt}} \approx 25\ \mu s\) |
| HC: ghim norm lên card, một DtoH thay hai | 81 HtoD 32 KB + 81 DtoH | hc_ms 9.25 → 7.8 (−1.45 ms) | ≈ 18 µs mỗi cặp copy nhỏ |

Ước Đo A/B xen kẽ cùng lúc (12:58–13:03 ICT, máy chậm hơn lúc đầu: moe_ms ≈ 16.7 thay vì 12.6 ở cả hai binary):

| Binary | generate token/s (2 lần) | hc_ms | attn_ms | linear_ms | moe_ms | gemv_ms |
|---|---|---:|---:|---:|---:|---:|
| checkpoint `b1a064c` | 22.64 / 22.38 | 8.94 / 9.13 | 6.95 / 6.95 | 8.14 / 8.21 | 16.71 / 17.08 | 16.2 / 16.5 |
| bản mới | 23.58 / 23.68 (+5.1%) | 7.84 / 7.73 | 6.28 / 6.33 | 8.25 / 8.17 | 16.67 / 16.62 | 15.7 / 15.5 |

Chênh ≈ 1.9 ms/token, đúng bằng \(\Delta\)hc + \(\Delta\)attn dự đoán từ \(t_{\text{rt}}\). Nhiễu giữa các lần chạy lớn hơn mức chênh này (moe_ms 12.6 ↔ 16.9 trên cùng binary), nên luôn so A/B xen kẽ.

Ước \(N_{\text{sync}}\) hiện tại (40 lớp, ~30 DeltaNet + ~10 attention, cần Claude xác nhận từ `recurrent_layers`):

| Khối | Sync/lớp | Mỗi token |
|---|---:|---:|
| HC mix (2 lần/lớp + đầu ra) | 2 | 81 |
| DeltaNet (phase1 tải `ba`, phase2 tải `y`) | 2 | ~60 |
| Attention (q/k/v/idx gộp + output) | 2 (trước: 5) | ~20 (trước: ~50) |
| MoE (router GEMV + `moe_routed_finish`) | 2 | 80 |
| PLE, LM head | | ~5 |
| **Tổng** | | **≈ 245** (trước ≈ 275) |

\(N_{\text{sync}} t_{\text{rt}} \approx 245 \times 25\,\mu s \approx 6\) ms chỉ riêng chờ. Khoản lớn hơn là mỗi lần đợi **tuần tự hoá** card và CPU: card rảnh trong lúc CPU làm \(T_{\text{host}}\), CPU rảnh trong lúc card chạy kernel. Tổng `gemv_ms` (thời gian trong các lệnh GPU, gồm đợi) ≈ 15.6–16.6 ms, gấp đôi \(T_{\text{vram}}^{\min}\).

## 5. Đòn bẩy, theo ms/token dự kiến

Đặt \(T_0 = 38.2\) ms (26.2 token/s, sau thay đổi ở mục 4).

| Đòn bẩy | Cơ chế | Ước lượng tiết kiệm | Token/s nếu đạt |
|---|---|---:|---:|
| L1. Residual HC sống trên VRAM, `combine` trên card, block nhận/trả con trỏ device | bỏ ~81 sync HC + HtoD block | 5–7 ms | ~31–33 |
| L2. DeltaNet: sigmoid/softplus của `beta/g` trên card | phase1 không cần tải `ba` → 1 sync/lớp | ~0.8–1.5 ms | |
| L3. MoE: router GEMV trên `x` device, tải logits + `x` trong **một** sync; gain shared tính trên host từ `x` đã tải | 80 → 40 sync | ~1–2 ms | |
| L4. Lớp chỉ còn **1 sync** (sau router): L1+L2+L3 | \(N_{\text{sync}}\) 245 → ~45 | 10–14 ms | ~40–45 |
| L5. Bỏ \(T_{\text{host}}\) nóng: cache `(ty, rows, cols, &[u8])` theo lớp thay vì `format!` + quét tên mỗi lần, bỏ `f32_named` mỗi token | CPU nối tiếp | 1–3 ms (cần đo) | |
| L6. CUDA Graph cho đoạn giữa hai sync | gom ~30 launch/lớp | 1–3 ms | |
| L7. Attention core trên card | hiện ~10 lớp CPU, ngữ cảnh ≤ 656 | < 1 ms tới ctx 4k | |

Sau L4–L6, \(T\) tiến về \(T_{\text{vram}} + \) phần lộ ra của miss ≈ 10–14 ms, tức **70–100 token/s** là mục tiêu hợp lý trên máy này trước khi băng thông VRAM thành trần.

## 6. Câu hỏi mở cho Claude

1. \(t_{\text{rt}} \approx 25\ \mu s\) lấy từ hai điểm đo, nhiễu giữa các lần chạy cỡ ±8% (một lần chạy cùng binary cho 23.6 token/s do moe_ms nhảy 12.6 → 16.9). Cần microbench riêng: N lần `launch rỗng + cuStreamSynchronize + DtoH 8 KB`.
2. \(W_{\text{hot}}\) có thật sự đọc hết 1.63 GB mỗi token không (indexer q_proj chỉ chạy khi \(n_{\text{pos}} >\) top-k)? Nên đếm byte từng kernel.
3. Expert trượt trên CPU có thật chồng hết với MoE trên card không? `wait_ms` ≈ 2.4 ms gợi ý card phải đợi CPU ở một số lớp.
4. Có nên đo hiệu suất kernel GEMV (GB/s đạt được trên `q4gemv2`) để biết \(T_{\text{vram}}\) thật là 8 ms hay cao hơn?
5. Thứ tự làm đề xuất: L1 → L3 → L2 (gộp thành L4), rồi L5, L6.


## 7. L1 đã làm (12/12/2026 13:10–13:25 ICT): residual HC sống trên VRAM

**Thiết kế:** residual `hc × hidden` nằm trong buffer device suốt token. `HC_MIX` (rms → down → scale_silu → up → mix_sig) đọc residual trên card, ghi `mixed`/`inject` vào buffer riêng, **không đợi**. Block nhận `x = mixed` bằng con trỏ device. Phép cộng residual chạy bằng kernel PTX mới `hc_combine`: `R[s] += (src + extra) · gain[s]`, cộng/nhân/cộng làm tròn riêng (không fma) để trùng bit với CPU; `gain[s] = 2·sigmoid(inject[s])` tính trên host từ `inject` đọc kèm lần đợi sẵn có của block. Mỗi lớp chỉ còn lần đợi mà phần CPU thật sự cần:

| Khối | Lần đợi duy nhất | Kết quả block |
|---|---|---|
| DeltaNet | phase 1 tải `ba` (+ `inject`) | phase 2 ở lại card, cộng thẳng |
| Attention | q/k/v/idx-k một lần (+ `inject`), lõi CPU | GEMV output ở lại card |
| MoE | router trên card, tải logits + `x` + `inject` | expert trúng + shared ở lại card; expert trượt (CPU) đẩy lên làm `extra`; bỏ `moe_routed_finish` |
| PLE | đọc residual, `ple::apply` trên host, ghi lại | |
| Đầu ra | HC đầu ra rồi tải `mixed` | |

\(N_{\text{sync}}\): ≈ 245 → ≈ 90 mỗi token (bớt ≈ 155).

**A/B xen kẽ** (`bd67236` ↔ L1, 13:19–13:24 ICT, mỗi bản 2 lần):

| | generate tok/s | prefill tok/s | hc | linear | attn | moe | lm | wait | gpu_miss | evict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bd67236` | 23.61 / 23.57 | 21.37 / 21.62 | 7.7 | 8.2 | 6.3 | 16.7 | 2.0 | 2.4 | 19.8 | 21.4 |
| L1 | 25.85 / 26.29 (**+10.5%**) | 23.59 / 23.53 (+9.7%) | 3.1 | 9.4 | 6.4 | 16.4 | 2.0 | 0 | 19.9 | 21.1 |

Ms/token: 42.4 → 38.4 (**−4.0 ms**). Token sinh ra trùng bit với `bd67236` và `b1a064c`; `gpu_matches_cpu`: top-1 44/44, max |Δlogit| 0.00011.

**So với công thức:** dự đoán mục 5 là 5–7 ms (có tính phần chồng CPU/GPU). Riêng hạng tử \(N_{\text{sync}} t_{\text{rt}}\) dự đoán \(155 \times 25\,\mu s \approx 3.9\) ms; đo được 4.0 ms. Hạng tử đợi khớp tốt; phần chồng CPU/GPU chưa xuất hiện vì CPU vẫn đứng chờ ở lần đợi của mỗi block.

**Đọc số profile sau L1:** hc_ms giờ chỉ là thời gian xếp lệnh (≈ 38 µs mỗi lần HC, 81 lần ≈ 3.1 ms) — đó là \(T_{\text{host}}\): khoá Mutex, `format!` tên tensor, quét `index.tensors`, 5 lần launch. linear_ms tăng 1.2 ms vì lần đợi phase 1 của DeltaNet giờ gánh luôn thời gian kernel HC. wait_ms = 0 vì không còn `moe_routed_finish`.

**Đòn bẩy cập nhật:**
1. **L5 (giờ lớn nhất):** cache theo lớp `(DevMat, con trỏ norm)` cho HC/DeltaNet/attention/router, bỏ `format!` + quét tên + `f32_named` mỗi token. Ước 3–5 ms (hc_ms 3.1 → < 0.5, phần tương tự trong linear/attn/moe).
2. **L3b:** gain shared và softmax/top-k router trên card → MoE không cần tải `x` trừ khi có expert trượt.
3. **L2:** sigmoid/softplus của `beta/g` trên card → DeltaNet 0 lần đợi; cần exp chính xác (kiểm `gpu_matches_cpu`).
4. **L6:** CUDA Graph cho chuỗi HC + DeltaNet (khi đã 0 lần đợi).
5. Expert trượt: chồng CPU với card bằng cách xếp lớp kế trước khi CPU xong (cần router lớp kế, khó vì phụ thuộc dữ liệu).

## 8. L5 — cache trọng số theo lớp (đã làm, đo)

**Thay đổi:** `exp/weights.rs` (mới) tra tên tensor **một lần** ở token GPU đầu tiên, giữ `ResidentId` (khoảng byte trong `HotPool`) cho HC (attn/ffn/đầu ra), DeltaNet (qkv/beta/proj/conv/norm/ssm_a/dt, các vector f32 đã giải mã sẵn), attention (4 proj + out), FFN (router, 3 shared, `shared_gate` f32, dtype, độ dài phần). Đường token chỉ còn `session.resident(id)` (cắt slice, không `format!`, không tra map). Trọng số conv DeltaNet (128 KB/lớp) được ghim trên card qua `pinned_vec` khi địa chỉ ổn định (`DeltaJob.stable`), bỏ HtoD 128 KB mỗi lớp mỗi token. Model thiếu tensor nào → `Weights::load` lỗi → `step_dev` trả `None` → đường CPU/host cũ (giữ fallback). Bất biến `hc_combine` ngay sau block vẫn giữ.

**A/B xen kẽ** (L1 `9ac4e58` ↔ L5, mỗi bản 2 lần, ms/token trung bình theo profile):

| | generate tok/s | prefill tok/s | hc | linear | attn | moe | lm | ple | gpu_miss |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| L1 | 25.52 / 26.15 | 22.69 / 23.34 | 3.00 | 9.74 | 6.51 | 16.22 | 2.02 | 1.37 | 19.9 |
| L5 | 27.80 / 27.97 (**+8.0%**) | 24.99 / 21.28 (nhiễu) | 2.84 | 7.25 | 6.20 | 16.19 | 2.00 | 1.36 | 19.9 |

Ms/token: 38.7 → 35.9 (**−2.9 ms**). Token trùng bit với L1; `gpu_matches_cpu` top-1 44/44, max |Δlogit| 0.00011; fmt/clippy (-D warnings)/test đạt.

**So với dự đoán 3–5 ms:** đo 2.9 ms, sát cận dưới. Gần hết lợi đến từ DeltaNet (linear −2.5 ms: bỏ giải mã `f32_named` 32K float conv + HtoD 128 KB × 30 lớp). hc_ms chỉ giảm 0.16 ms → giả thuyết "hc_ms là `format!`/tra tên" **sai phần lớn**: 38 µs mỗi lần HC chủ yếu là 5 launch + khoá Mutex runtime, không phải tra tên.

**Nút cổ chai #1 mới:** `moe_ms` ≈ 16.2 ms (45% token). Trong đó ≈ 19.9 expert trượt/token chạy CPU (≈ 35 MB) + launch GEMV theo từng expert. Tiếp theo là linear 7.3 ms và attn 6.2 ms (lõi CPU + 1 lần đợi mỗi block), rồi launch overhead của HC (≈ 2.8 ms).

**Đòn bẩy cập nhật:**
1. **L6 (fusion/CUDA Graph):** gộp 5 kernel HC thành 1 và gộp GEMV expert trúng thành 1 launch batched (grouped GEMV) → nhắm hc 2.8 → < 1 ms và một phần moe.
2. **L3b:** router softmax/top-k + gain shared trên card → MoE bỏ tải `x` khi không có expert trượt.
3. **Expert trượt:** tăng tỉ lệ trúng cache GPU (chính sách evict theo tần suất lớp) — mỗi miss bớt ≈ 1.77 MB qua CPU.
4. **L2:** beta/g trên card → DeltaNet 0 lần đợi.

## 9. L6 — gộp HC / MoE (đã làm, đo)

**Phần A (gộp kernel HC) — không áp dụng được cho model này, đã bỏ.** Đã viết kernel `gemv_ss` (gộp `scale_silu` vào GEMV `up` f16/f32, bớt 1/5 launch), nhưng `llmk tensors` cho thấy `hc_*_up` là **Q4_K 256×8192** (down là Q4_K/Q6_K 8192×260) nên nhánh gộp không bao giờ chạy; bỏ khỏi commit để không giữ code chưa được `gpu_matches_cpu` phủ. Đo A/B với bản có `gemv_ss` (run 1–2): hc_ms không đổi → bớt launch không phải là đòn bẩy của hc. Thêm nữa: `hc_ms` trong profile **gồm cả lần đợi cuối token** (`mix_read` của HC đầu ra đợi toàn bộ MoE lớp cuối trên card), nên một phần hc_ms là thời gian GPU, không phải host.

**Phần B (MoE):**
- `moe_enqueue` nhận `x_dev`: `x` của MoE chính là `mixed` của HC ffn đã nằm trên card (căn 16 byte) → dùng thẳng, bỏ 1 HtoD/lớp (40/token). Cùng dữ liệu nên trùng bit. Đường host (`gpu_routed`) vẫn chép `x` (`x_dev = 0`).
- Thêm profile pha MoE (`moe_wait/route/enq/cpu/ins_ms`) vào dòng `LLMK_PROFILE`.

**A/B xen kẽ** (L5 `b83b117` ↔ L6, 3 cặp; ms/token trung bình 256 token sinh; cặp 3 cả máy nhanh hơn ~10% nên chỉ so trong cặp):

| cặp | bản | generate tok/s | prefill tok/s | hc | linear | attn | moe | ple | gpu_miss |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | L5 | 27.74 | 25.08 | 2.81 | 7.25 | 6.07 | 15.86 | 1.32 | 18.98 |
| 1 | L6 | 28.39 | 25.40 | 2.74 | 7.11 | 6.15 | 15.15 | 1.32 | 18.97 |
| 2 | L5 | 27.47 | 24.73 | 2.83 | 7.27 | 6.19 | 16.03 | 1.35 | 18.97 |
| 2 | L6 | 27.77 | 24.77 | 2.84 | 7.29 | 6.30 | 15.49 | 1.35 | 18.98 |
| 3 | L6 | 31.35 | 29.99 | 2.82 | 7.30 | 6.19 | 11.50 | 1.34 | 19.00 |
| 3 | L5 | 30.75 | 30.33 | 2.81 | 7.30 | 6.29 | 12.07 | 1.32 | 18.50 |

lm ≈ 2.0, evict ≈ 19/token cả hai. L6 thắng cả 3 cặp: trung bình 28.65 → 29.17 tok/s (**+1.8%**, −0.6 ms/token, gần hết ở moe). Token trùng bit với L5; `gpu_matches_cpu` 44/44, 0.00011. (Cặp 1–2 đo bản còn `gemv_ss` chưa dùng; cặp 3 là bản commit.)

**Phân rã moe_ms** (cặp 3, L6, 11.5 ms/token, 40 lớp):

| pha | ms/token | µs/lớp | là gì |
|---|---:|---:|---|
| moe_wait | 3.0 | 75 | router GEMV + `mix_read` đợi card (HC ffn + router chạy xong) |
| moe_route | 1.0 | 25 | `route` top-k + `with_experts` + `expert_cached/hold_expert` (mỗi expert 1–2 lần khoá) |
| moe_enq | 1.9 | 48 | `moe_enqueue`: HtoD weights + bảng con trỏ, ~6 launch |
| moe_cpu | 2.3 | 57 | ~0.5 expert trượt/lớp chạy CPU (chồng với card) |
| moe_ins | 2.4 | 60 | chép expert trượt lên cache card (≈ 19 × 1.77 MB ≈ 34 MB/token) |

**Đòn bẩy cập nhật (thứ tự):**
1. **moe_ins 2.4 ms:** chép expert mới đang chặn host (memcpy vào buffer ghim + HtoD). Đẩy sang luồng nền / chép sau khi xếp lớp kế, hoặc giảm `LLMK_GPU_INSERT` khi tỉ lệ trúng không tăng (gpu_miss vẫn ≈ 19 dù chép 19/token → cache đang "xoay vòng").
2. **moe_enq 1.9 ms:** gộp HtoD weights + bảng con trỏ thành 1 copy, giữ bảng con trỏ cố định theo slot cache (chỉ chép chỉ số).
3. **L3b moe_wait 3.0 ms:** softmax/top-k router trên card + đọc 8 chỉ số thay vì logits+x → bớt DtoH, cho phép xếp MoE không cần host giữa chừng.
4. **moe_route 1.0 ms:** một lần khoá cho cả 8 expert (`hold_experts` theo lô).
5. hc: gộp kernel chỉ đáng khi viết Q4_K GEMV có prologue scale+silu; lợi nhỏ.

## 10. L7 — lọc nhận expert vào cache card + gộp HtoD MoE (đã làm, đo)

**Chẩn đoán:** `gpu_miss` trong profile thực ra đếm **số lần chép expert lên card** (`hold_expert` gọi `insert_expert`), không phải số expert trượt. Thêm `moe_cpu_n` (expert chạy CPU = trượt thật) và `moe_ins_n` (số lần chép). Với chính sách cũ (`LLMK_GPU_INSERT=2`, nhận mọi expert trượt, đuổi LRU): 18.4 lần chép (≈ 33 MB) mà vẫn 20.9 expert trượt/token → cache bị xoay vòng bởi expert chỉ dùng một lần.

**Thay đổi:**
1. **Lọc nhận kiểu "trượt hai lần" (`exp/ffn.rs`):** expert trượt chỉ được chép lên card nếu đã trượt một lần trong `LLMK_GPU_ADMIT` token gần nhất (mặc định 16; 0 = như cũ). Danh sách "ma" `GHOSTS` (key → token trượt cuối), dọn khi > 65 536 mục. Ngân sách `LLMK_GPU_INSERT` vẫn giữ.
2. **Gộp HtoD trong `moe_enqueue` (`gpu/drv.rs`):** hệ số expert (`weights`) và bảng con trỏ batched đi chung một HtoD (`batch_tables(.., head)`), bớt 1 HtoD/lớp.
3. Thêm `moe_cpu_n`/`moe_ins_n` vào dòng profile.

**Quét tham số** (1 lần mỗi cấu hình, bản L7): ADMIT=0: 18.4 chép, 20.9 trượt, 31.4 tok/s · ADMIT=16: 3.8 chép, 19.4 trượt, 35.2 · ADMIT=64: 7.1 chép, 20.2 trượt, 34.7 · INSERT=1 không lọc: 3.7 chép, 19.4 trượt, 35.6 · INSERT=0: 320 trượt (mọi expert chạy CPU), 19 tok/s.

**A/B xen kẽ** (L6 `f5e7b7d` ↔ L7, 3 cặp, env sạch; ms/token trung bình 256 token sinh):

| cặp | bản | gen tok/s | prefill | hc | linear | attn | moe | wait | route | enq | cpu | ins | trượt thật | chép (gpu_miss=evict) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | L6 | 31.22 | 30.62 | 2.88 | 7.33 | 6.23 | 11.52 | 2.99 | 1.02 | 1.98 | 2.21 | 2.40 | (20.9*) | 18.43 |
| 1 | L7 | 35.57 | 32.43 | 2.73 | 6.76 | 5.87 | 8.75 | 2.82 | 1.00 | 1.56 | 2.00 | 0.52 | 19.78 | 4.01 |
| 2 | L6 | 31.52 | 30.14 | 2.84 | 7.27 | 6.15 | 11.40 | 3.00 | 1.00 | 1.92 | 2.21 | 2.37 | (20.9*) | 18.54 |
| 2 | L7 | 34.68 | 32.49 | 2.90 | 6.98 | 5.95 | 8.96 | 2.99 | 1.00 | 1.59 | 2.01 | 0.49 | 19.18 | 3.75 |
| 3 | L6 | 31.60 | 30.21 | 2.84 | 7.28 | 6.13 | 11.31 | 3.00 | 0.99 | 1.93 | 2.15 | 2.34 | (20.9*) | 18.63 |
| 3 | L7 | 34.06 | 32.46 | 2.91 | 7.03 | 6.16 | 9.17 | 3.00 | 1.04 | 1.64 | 2.07 | 0.52 | 19.18 | 3.75 |

\* bản L6 chưa có `moe_cpu_n`; 20.9 đo bằng bản L7 với `LLMK_GPU_ADMIT=0` (cùng chính sách L6).

Trung bình: generate 31.45 → **34.77 tok/s (+10.6%, −3.0 ms/token)**, prefill 30.3 → 32.5 (+7%). moe 11.41 → 8.96 ms: moe_ins 2.37 → 0.51, moe_enq 1.94 → 1.60; linear/attn cũng giảm ~0.3 ms vì pool CPU không còn bận memcpy 33 MB/token vào buffer ghim. Trượt thật giảm nhẹ (20.9 → 19.4). Token trùng bit với L6 (cả 3 lần). `gpu_matches_cpu` top-1 44/44, max |Δlogit| 0.00016 (trước 0.00011: chính sách cache khác → tập expert chạy GPU/CPU khác trong test; vẫn trong ngưỡng 1e-4 bậc).

**Không làm:** khoá gộp 8 expert trong `hold_expert` — Mutex không tranh chấp (~vài chục ns), moe_route 1.0 ms chủ yếu là `route` + `with_experts`, lợi < 0.1 ms.

**Ngân sách token sau L7** (≈ 28.8 ms): linear 6.9 · attn 6.0 · moe 9.0 (wait 3.0, cpu 2.0, enq 1.6, route 1.0, ins 0.5, phần còn lại ~0.9) · hc 2.9 · lm 2.0 · ple 1.3.

**Đòn bẩy tiếp:**
1. **L2 — DeltaNet 0 lần đợi (linear 6.9 ms, 30 lớp):** sigmoid/softplus của beta/g trên card để phase 1→2 không cần host.
2. **L3b — router top-k trên card (moe_wait 3.0 ms):** đọc 8 chỉ số thay vì logits+x.
3. **Expert trượt còn ~19/token (moe_cpu 2.0 ms):** tăng dung lượng cache (VRAM còn trống?) hoặc ưu tiên giữ expert theo tần suất lớp.
4. attn 6.0 ms: lõi attention trên CPU → đưa lên card.

## 11. L2 — DeltaNet đọc sớm `ba`, chồng host với card (đã làm, đo)

**Kiểm kê một lớp DeltaNet (trước L2):** phase 1 xếp GEMV qkv → GEMV beta → dwconv → silu → l2(q) → l2(k), rồi `stream_sync` (đợi **tất cả**) + DtoH `ba` + `mix_read` (DtoH `inject`). Host tính `beta = sigmoid`, `g = softplus(a+dt)·ssm_a` (32 head), rồi phase 2: 3 HtoD (g, beta, norm) + `gdn2` + GEMV proj, kết quả ở lại card cho `hc_combine`. Card đứng không trong lúc host đọc/tính/xếp.

**Vì sao không đưa sigmoid/softplus lên card:** host dùng `f32::exp/ln` của CRT; `ex2.approx`/`lg2.approx` trên card khác bit → token có thể lệch. Thay vào đó giữ toán trên host nhưng **bỏ lần đợi chặn card**:

**Thay đổi (`gpu/drv.rs`, `gpu/rt.rs`):**
1. Phase 1 xếp GEMV **beta trước**, rồi `cuMemcpyDtoHAsync` `ba` + `inject` (từ `hcb`) vào buffer ghim `rb_host`, ghi event `rb_event`, **rồi mới** xếp GEMV qkv/dwconv/silu/l2. Host chỉ `cuEventSynchronize(rb_event)` → nhận `ba`/`inject` sớm trong khi card còn chạy GEMV qkv (lớn nhất lớp). Kernel độc lập nên trùng bit với thứ tự cũ.
2. `rt::delta_impl` bỏ `mix_read` (inject đã đọc cùng `ba`).
3. `gdn_ptrs`: g, beta, norm gói một HtoD thay vì ba.
4. API mới: `cuEventSynchronize`, `cuMemcpyDtoHAsync_v2`; trường `rb_host/rb_cap/rb_event` (giải phóng trong `Drop`).

**A/B xen kẽ** (L7 `d17af79` ↔ L2, 3 cặp, env sạch, ms trung bình 256 token sinh):

| cặp | bản | gen tok/s | prefill | ms/token | hc | linear | attn | moe | moe_wait | trượt thật |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | L7 | 35.50 | 32.73 | 28.17 | 2.8 | 6.79 | 5.86 | 8.74 | 2.84 | 19.06 |
| 1 | L2 | 36.28 | 33.40 | 27.56 | 2.43 | 4.12 | 5.8 | 11.21 | 5.3 | 18.95 |
| 2 | L7 | 34.11 | 32.41 | 29.32 | 2.89 | 6.89 | 6.18 | 9.3 | 2.87 | 18.95 |
| 2 | L2 | 36.34 | 32.63 | 27.52 | 2.41 | 4.19 | 5.79 | 11.14 | 5.36 | 18.95 |
| 3 | L7 | 35.08 | 33.03 | 28.51 | 2.85 | 6.83 | 6.01 | 8.79 | 2.75 | 18.95 |
| 3 | L2 | 36.20 | 32.27 | 27.62 | 2.43 | 4.14 | 5.85 | 11.18 | 5.21 | 19.1 |

Trung bình: generate 34.90 → **36.27 tok/s (+3.9%, −1.08 ms/token)**; prefill 32.7 → 32.8 (không đổi). linear 6.84 → **4.15 ms (−2.7)**, hc 2.85 → 2.42, nhưng moe_wait 2.82 → **5.29 (+2.5)**: phần việc GPU của DeltaNet giờ chạy chồng với host, và lần đợi kế tiếp (router MoE) gánh phần GPU còn lại. Token trùng 656/656 với L7 ở cả 3 lần; `gpu_matches_cpu` 44/44, max |Δlogit| 0.00016 (không đổi so với L7).

**Ý nghĩa cho công thức:** lợi thực (1.1 ms) < giảm linear (2.7 ms) ⇒ token bắt đầu **bị giới hạn bởi thời gian GPU**, không còn chỉ bởi host. Hạng tử \(N_{sync} t_{rt}\) còn lại nhỏ; hạng tử \(W/B_{vram}\) và hiệu suất kernel thành chủ đạo.

**Ngân sách token sau L2** (≈ 27.6 ms): moe 11.2 (wait 5.3, cpu 1.95, enq 1.6, route 1.0, ins 0.5) · attn 5.8 · linear 4.15 · hc 2.4 · lm 2.0 · ple 1.3.

**Đòn bẩy tiếp:**
1. **Đo thời gian GPU theo kernel** (cuEvent quanh GEMV qkv, gdn2, GEMV expert batched, HC): xem GEMV Q4/Q6 đạt bao nhiêu % của 272 GB/s — moe_wait 5.3 ms giờ chủ yếu là GPU.
2. **attn 5.8 ms** (10 lớp, lõi attention trên CPU + 1 lần đợi): áp cùng mẹo "đọc sớm" (xếp q/k/v rồi đọc, chồng phần còn lại) hoặc đưa lõi attention lên card.
3. **L3b** router top-k trên card (bớt DtoH logits + x).

## 12. Đo thời gian GPU từng kernel (`LLMK_GPU_KERNEL_PROFILE=1`)

**Công cụ:** `LLMK_GPU_KERNEL_PROFILE=1` (cùng `LLMK_PROFILE=1`) ghi một cặp cuEvent quanh **mọi** launch trong `Device::enqueue_2d`, gắn khoá (kernel, rows, cols, số ma trận batched) và byte trọng số tính chính xác từ `DevMat` (Q4_K 144 B/256, Q6_K 210 B/256, F16 2 B, F32 4 B). Cuối mỗi token `profile_note` gọi `Device::kprof_flush` (đợi card, `cuEventElapsedTime`) và in `kprof span_us=.. sum_us=.. kernel:rows:cols:n=calls,us,bytes ...`. Không đặt biến: chỉ một lần kiểm `Option` mỗi launch — A/B 2 cặp `6c19bc4` 36.11/35.84 ↔ bản có công cụ 36.23/35.88 tok/s (không hồi quy), token trùng.

**Số đo** (256 token sinh của bench chuẩn, bản `6c19bc4` + công cụ):

| kernel (shape) | role | ms/tok | calls/tok | µs/call | % GPU | MB/tok | GB/s | % of 272 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `q4gemv2b:512x2048xN` | MoE gate+up batched (Q4, expert+shared) | 2.122 | 40.0 | 53.0 | 10.9 | 402.3 | 190 | 70 |
| `q6gemv2:248320x2048` | lm_head (Q6) | 1.725 | 1.0 | 1731.6 | 8.9 | 415.5 | 241 | 89 |
| `q6gemv2:12288x2048` | DeltaNet qkv+z (Q6 layers) | 1.466 | 14.0 | 104.7 | 7.6 | 289.0 | 197 | 72 |
| `q4gemv2:8192x256` | HC up (Q4, K=256) | 1.436 | 81.0 | 17.7 | 7.4 | 95.6 | 67 | 24 |
| `q4gemv2:12288x2048` | DeltaNet qkv+z (Q4 layers) | 1.262 | 16.0 | 78.9 | 6.5 | 226.5 | 179 | 66 |
| `l2_heads:0x0` | DeltaNet l2(q), l2(k) | 1.123 | 60.0 | 18.7 | 5.8 | 0.0 | – | – |
| `q4gemv2:2048x4096` | out proj (30 DeltaNet + 10 attn) | 1.102 | 40.0 | 27.5 | 5.7 | 188.7 | 171 | 63 |
| `scale_silu:0x0` | HC scale+silu | 1.032 | 81.0 | 12.7 | 5.3 | 0.0 | – | – |
| `mix_sig:0x0` | HC mix+sigmoid | 1.031 | 81.0 | 12.7 | 5.3 | 0.0 | – | – |
| `q4gemv2:260x8192` | HC down+inject (Q4) | 0.844 | 60.0 | 14.1 | 4.4 | 71.9 | 85 | 31 |
| `gemv:256x2048` | MoE router (F32) | 0.837 | 40.0 | 20.9 | 4.3 | 83.9 | 100 | 37 |
| `rms_rows:0x0` | HC rms | 0.833 | 81.0 | 10.3 | 4.3 | 0.0 | – | – |
| `q6gemv2b:2048x512xN` | MoE down batched (Q6) | 0.776 | 20.0 | 38.8 | 4.0 | 146.2 | 188 | 69 |
| `hc_combine:0x0` | HC combine | 0.663 | 80.0 | 8.3 | 3.4 | 0.0 | – | – |
| `q4gemv2b:2048x512xN` | MoE down batched (Q4) | 0.628 | 20.0 | 31.4 | 3.2 | 100.9 | 161 | 59 |
| `q4gemv2:8192x2048` | attn q (+gate) 10 + 1 | 0.543 | 11.0 | 49.4 | 2.8 | 103.8 | 191 | 70 |
| `gdn2:0x0` | DeltaNet gdn2 recurrence | 0.429 | 30.0 | 14.3 | 2.2 | 0.0 | – | – |
| `q4gemv2:64x2048` | DeltaNet beta/a (Q4) | 0.376 | 30.0 | 12.5 | 1.9 | 2.2 | 6 | 2 |
| `q6gemv2:260x8192` | HC down+inject (Q6) | 0.298 | 20.0 | 14.9 | 1.5 | 34.9 | 117 | 43 |
| `moe_mix:0x0` | MoE weighted sum | 0.174 | 40.0 | 4.3 | 0.9 | 0.0 | – | – |
| `swiglu:0x0` | MoE swiglu | 0.166 | 40.0 | 4.2 | 0.9 | 0.0 | – | – |
| `dwconv:0x0` | DeltaNet dwconv | 0.147 | 30.0 | 4.9 | 0.8 | 0.0 | – | – |
| `silu_vec:0x0` | DeltaNet silu | 0.114 | 30.0 | 3.8 | 0.6 | 0.0 | – | – |
| `q4gemv2:512x2048` | attn k/v (Q4) | 0.109 | 14.0 | 7.8 | 0.6 | 8.3 | 76 | 28 |
| `gemv:128x2048` | attn indexer (F32) | 0.083 | 10.0 | 8.3 | 0.4 | 5.2 | 63 | 23 |
| `q6gemv2:512x2048` | attn k/v (Q6) | 0.050 | 6.0 | 8.3 | 0.3 | 5.2 | 103 | 38 |
| `q4gemv2:2048x2048` | PLE/other (1/token) | 0.019 | 1.0 | 19.4 | 0.1 | 2.4 | 122 | 45 |
| `q4gemv2:256x8192` | HC output down | 0.012 | 1.0 | 12.5 | 0.1 | 1.2 | 95 | 35 |
| `q6gemv2:2048x512` | rare (<0.1/token) | 0.000 | 0.0 | 9.3 | 0.0 | 0.0 | 92 | 34 |

**Tổng:** thời gian kernel GPU **19.40 ms/token** (cận trên), đọc **2 184 MB trọng số/token** → nếu chạy ở 272 GB/s chỉ cần **8.0 ms** (khớp trần công thức 8.1 ms). Khi đo, wall = 38.1 ms/token (26.25 tok/s) và span GPU đầu→cuối token = 37.6 ms vì mỗi launch thêm 2 event; wall bình thường 27.6 ms.

**Lưu ý đọc số:** cặp event đo từ lúc event start chạy trên card tới event end. Khi card chạy nhanh hơn host xếp lệnh (kernel nhỏ nối tiếp: rms/scale_silu/mix_sig/l2/hc_combine ~8–19 µs/lần), thời gian đo **gồm cả khoảng chờ host xếp kernel** → các dòng < ~20 µs/lần là cận trên. GEMV lớn (≥ 25 µs/lần) là số thật.

**Theo nhóm (ms/token GPU):**
- **HC (81 lần × 5 kernel + 80 combine): ≈ 6.1 ms** — rms 0.83 · down 1.15 (31–43% đỉnh) · scale_silu 1.03 · up 1.44 (K=256, 24% đỉnh) · mix_sig 1.03 · combine 0.66. Chỉ đọc 202 MB → lý tưởng 0.75 ms.
- **DeltaNet (30 lớp): ≈ 5.9 ms** — qkv 2.73 (66–72%) · out proj (chung 40 lần) 1.10 · l2 1.12 · gdn2 0.43 · beta 0.38 (2% đỉnh) · dwconv+silu 0.26.
- **MoE: ≈ 4.7 ms** — expert batched 3.53 (gate/up 70%, down 59–69%) · router F32 0.84 (37%, 84 MB/token vì F32 2 MB/lớp) · swiglu+mix 0.34.
- **lm_head: 1.73 ms** (89% đỉnh — đã gần trần).
- **Attention phần GPU: ≈ 0.8 ms** (q 0.54, k/v 0.16, indexer 0.08) — attn 5.8 ms wall chủ yếu là CPU + đợi.

**Kết luận:** wall 27.6 ms = ~19 ms (cận trên) kernel GPU + ~8 ms host/CPU/khoảng trống. GEMV lớn đã ở 63–89% đỉnh; phần lãng phí lớn nhất là **chuỗi HC: ~6 ms GPU cho 202 MB** (5 kernel nhỏ × 81 + combine, GEMV K=256 và 260 hàng dùng card kém).

**Đòn bẩy #1:** **gộp HC** thành 2 kernel (rms+down+inject trong một kernel nhiều block; scale_silu+up+mix_sig trong một kernel) và gộp `hc_combine` vào block kế → nhắm 6.1 → ~1.5 ms GPU và bớt ~240 launch/token. Phải giữ thứ tự cộng để trùng bit (`hc_mix_matches_rms_silu_on_one_stream`).
**Rẻ, làm kèm:** gộp hai `l2_heads` (q, k liền nhau) thành một launch (bớt 30 launch, có thể ~0.5 ms); router F32 → giữ F32 (đổi f16 sẽ lệch bit).
**Sau đó:** GEMV Q4 `2048x4096` (63%) và qkv (66–72%) — tinh chỉnh `split`/số warp; beta `64x2048` (2% đỉnh) gộp vào GEMV qkv cùng `x`.


## 13. L8 — gộp chuỗi HC + gộp `l2_heads`

**Thay đổi (`gpu/drv.rs`, `gpu/gemv.ptx`):**
1. **`scale_silu` vào GEMV down:** kernel mới `q4gemv2ss` / `q6gemv2ss` (bản sao `q4gemv2`/`q6gemv2` + tham số `prank`, `pscale`): epilogue `mul.rn acc*scale`, hàng `< rank` thêm silu đúng y như `scale_silu` (`ex2.approx.ftz`, `add.rn`, `div.rn`, `mul.rn`). `hc_res` dùng `launch_q2_ss` khi down là Q4_K/Q6_K, `xn` căn 16, cols%256==0; còn lại giữ `launch_kind` + `launch_scale_silu`.
2. **`hc_combine` gộp vào `rms_rows` của HC kế (combine treo):** `hc_combine` vẫn chép gain/extra lên card nhưng chỉ ghi `comb_pending` (`Cell<Option<PendingComb>>`). `hc_res` kế tiếp (nếu khớp `hidden`/`total`, `src` không chồng `xn`, scratch không phải cấp lại) launch `comb_rms`: mỗi block = 1 dòng s, cùng ánh xạ thread i += 256, `R[s,i] += (src[i] (+extra[i])) * gain[s]` bằng `add.rn`/`mul.rn` như `hc_combine`, ghi lại, rồi chạy nguyên văn code `rms_rows`. Mọi đường khác đi qua `bind()` → `flush_combine()` launch combine như cũ trước lệnh của nó (giữ bất biến: ai đọc residual/scratch/`self.y` cũng thấy combine đã xong). `grow_scratch`/`free_ptr` cũng qua `bind` nên được flush trước khi giải phóng.
3. **`l2_heads` q+k một launch:** `delta_phase1` gọi `launch_l2(q_ptr, n_qk*2, eps)` (k nằm liền sau q, có `debug_assert`).

**Kiểm tra:** fmt --check, clippy `--workspace --all-targets -D warnings` (0 cảnh báo), `cargo test --workspace --release` (gồm `hc_mix_matches_rms_silu_on_one_stream`) đạt; `gpu_matches_cpu` 44/44 top-1, max |Δlogit| 0.00016 (không đổi). Token 656/656 trùng bit (hash `BB-48-08-02-5A-F8`) ở cả 6 lần A/B.

**A/B (3 cặp xen kẽ, sinh 256 token, `LLMK_PROFILE=1`, env sạch):**

| Cặp | L2 tok/s | L8 tok/s |
|---|---:|---:|
| 1 (L2 trước) | 35.85 | 37.26 |
| 2 (L8 trước) | 36.49 | 37.40 |
| 3 (L2 trước) | 36.06 | 37.08 |
| **TB** | **36.13** | **37.25 (+3.1%, 27.68 → 26.85 ms)** |

Profile TB/token (256 token cuối): hc 2.37 → 1.97 ms, linear 4.18 → 3.96, attn 5.88 → 5.90, moe 11.26 → 11.00, moe_wait 5.38 → 5.36, trượt CPU 19.6 → 19.5.

**kprof (`LLMK_GPU_KERNEL_PROFILE=1`, TB 256 token, cận trên):**

| Kernel | Trước (mục 12) | L8 |
|---|---:|---:|
| HC rms (rms_rows → comb_rms) | 0.83 | 0.85 (đã gồm combine) |
| HC down (+scale_silu) | 1.14 + 1.03 | 1.28 (q4/q6gemv2ss) |
| HC up | 1.40 | 1.21 |
| HC mix_sig | 1.03 | 1.06 |
| hc_combine | 0.66 | 0.01 (chỉ đường dự phòng) |
| **HC tổng** | **6.10** | **4.44 (−1.66)** |
| l2_heads | 1.12 (60 lần) | 0.12 (30 lần) |
| **Tổng kernel GPU** | **19.40** | **17.05 (−2.35)** |
| Launch/token | ~958 | ~788 (−170) |

**Nhận xét:** GPU bớt 2.35 ms nhưng wall chỉ bớt 0.83 ms: token giờ bị chặn bởi `moe_wait` ≈ 5.4 ms (≈19.5 expert trượt/token chạy CPU) song song với GPU.

**Đòn bẩy #1 tiếp theo:** đường MoE trượt CPU (`moe_wait` 5.4 ms ≈ 20% token): giảm số expert trượt (cache/admission thông minh hơn, prefetch expert theo router lớp trước) hoặc tăng tốc GEMV CPU cho expert trượt. Rẻ làm kèm: gộp `mix_sig` vào epilogue GEMV up (−81 launch, ~0.8 ms GPU); lm_head đã 89% đỉnh.


## 14. L9 — attention CPU: đo pha + xếp làn K + gộp head cùng kv

**Đo (`LLMK_PROFILE=1`, thêm `attn_wait/inj/core/out_ms` vào dòng profile, TB 256 token cuối, 10 lớp attention):**

| Pha | L8 | L9 |
|---|---:|---:|
| đợi card + đọc q/k/v/indexer-k (`gemv_many` sync + DtoH) | 1.46 | 1.45 |
| đọc `inject` | 0.13 | 0.13 |
| **lõi CPU** (`core`) | **3.83** | **2.56** |
| xếp GEMV output (HtoD attn + launch) | 0.34 | 0.34 |
| **attn_ms** | **5.90** | **4.6** |

Lõi CPU L8 tách ra: chuẩn bị (f32_named norm, rms, RoPE) 0.38, chọn vị trí 0.05, vòng head ≈ 3.4 ms. Tổng thời gian luồng của vòng head (đo tạm): QK 6.2, softmax 4.7, PV 7.7 ms/token. Nút chính là `dot` cộng nối tiếp (chuỗi phụ thuộc, không vector hoá được) và mỗi head tự đọc lại K/V. Kernel GPU của attention chỉ khoảng 0.8 ms, nên phần "đợi" là chờ việc GPU xếp trước đó (MoE + HC), không phải thời gian chép.

**Thay đổi (`exp/attn.rs`, `exp/state.rs`), trùng bit:**
1. `dot_lanes`: 8 tích vô hướng một lượt (8 chuỗi cộng độc lập, mỗi chuỗi đúng thứ tự và giá trị khởi đầu của `dot`, kể cả -0.0 của `Sum`).
2. `ExpState::k_lanes`: bản sao K xếp làn `[khối 8 vị trí][kv][i][làn]` ghi kèm KV cache (`push_lanes`). Khi lấy mọi vị trí (ngữ cảnh ≤ indexer top-k), `dot_block` đọc 8 vị trí liền nhau và vector hoá thành một mul+add AVX mỗi `i` (Rust không gộp FMA nên bit giữ nguyên).
3. Trong mỗi phần của `parallel_for`, các head cùng kv chạy chung: một khối K đọc một lần cho mọi head; PV đọc mỗi hàng V một lần rồi cộng vào từng head theo đúng thứ tự vị trí.
4. Test `dot_lanes_matches_dot_bitwise` so bit `dot_lanes`/`dot_block`/`push_lanes` với `dot`.

**Kiểm tra:** fmt --check, clippy `-D warnings`, `cargo test --workspace --release` (gồm `hc_mix_matches_rms_silu_on_one_stream`) đạt; `gpu_matches_cpu` 44/44, max |Δlogit| 0.00016. Token 656/656 trùng bit (`BB-48-08-02-5A-F8`) cả 6 lần.

**A/B (3 cặp xen kẽ, env sạch):**

| Cặp | L8 tok/s | L9 tok/s |
|---|---:|---:|
| 1 (L8 trước) | 37.45 | 39.28 |
| 2 (L9 trước) | 37.29 | 37.92 |
| 3 (L8 trước) | 38.08 | 39.03 |
| **TB** | **37.61** | **38.74 (+3.0%, 26.59 → 25.81 ms)** |

Profile TB/token L8 → L9: hc 1.96 → 2.04, linear 3.95 → 3.98, **attn 5.78 → 4.63**, moe 10.89 → 11.11, moe_wait 5.31 → 5.28, trượt CPU 19.4.

**Còn lại trong attn (4.6 ms):** đợi card 1.45 (việc GPU thật), softmax `exp` CRT ≈ 0.5 ms tường (giữ để trùng bit), chuẩn bị 0.38 (tra norm bằng `format!` + RoPE, có thể cache), HtoD/launch 0.34.

**Đòn bẩy #1 tiếp theo:** vẫn là `moe_wait` ≈ 5.3 ms (≈19.4 expert trượt/token chạy CPU). Rẻ trong attention: cache norm/bảng RoPE (≈0.3 ms). Đưa lõi attention lên GPU chỉ đáng làm nếu chấp nhận lệch bit nhỏ (exp/RoPE trên GPU khác CRT).


## 15. L10: thử ba hướng, chỉ giữ bảng RoPE dùng chung

**Giữ lại (`exp/rope.rs`, `exp/attn.rs`), trùng bit:** `imrope` tách thành `imrope_table` (sin/cos theo vị trí, chỉ phụ thuộc `pos` và cấu hình) và `imrope_apply`. Lõi attention tính bảng một lần mỗi lớp rồi áp cho mọi head q và k; trước đây mỗi head tính lại `powf` và `sin_cos`. `imrope` cũ gọi đúng hai hàm này nên phép tính không đổi.
- `attn_core` giảm 2.50 → 2.27 ms/token (đều ở cả 4 cặp), `attn` 4.58 → 4.33 ms.

**Đã thử và bỏ (không cải thiện tok/s):**
- **Chính sách cache expert:**
  - `LLMK_GPU_ADMIT=32`: trượt 20.3/token, 39.0 tok/s.
  - `LLMK_GPU_INSERT=4`: trượt 19.45, 39.7.
  - LRU cộng thưởng tần suất (`last + hits·W`, W = 8 hoặc 32 token): trượt 19.5 và 19.7, 39.8 và 39.0.
  - So với mặc định khoảng 19.4 trượt: số trượt đã sát đáy theo dung lượng (2 719 slot ≈ 5.4 GB; VRAM đầy), nên không giữ code thử.
- **Đo pha route MoE** (đo tạm, không giữ):
  - route 1.0 ms = softmax + top-k + `gate_dot` 0.65, `with_experts` 0.09, giữ expert 0.22.
  - enq 1.6 ms đã chỉ còn một HtoD (L7), không có gì rẻ để bớt.
- **Gộp `mix_sig` vào GEMV up HC:** chưa làm. `mix_sig` cộng qua 4 luồng (hàng `s·hidden+i`, s = 0..3) nên cần một block tính đủ 4 hàng xa nhau. Phải đổi ánh xạ hàng của `q4gemv2` sinh tự động, không vừa đợt này.

**Kiểm tra:**
- fmt --check, clippy `-D warnings` và `cargo test --workspace --release` (gồm `hc_mix_matches_rms_silu_on_one_stream`, test rope) đều đạt.
- `gpu_matches_cpu` 44/44, max |Δlogit| 0.00016.
- Token 656/656 trùng bit (`BB-48-08-02-5A-F8`).

**A/B L9 ↔ L10 (env sạch):**

| Cặp | L9 tok/s | L10 tok/s |
|---|---:|---:|
| 1 (L9 trước) | 39.29 | 38.79 |
| 2 (L10 trước) | 39.13 | 39.83 |
| 3 (L9 trước, chạy lại) | 39.00 | 39.39 |
| 4 (L10 trước) | 39.01 | 39.24 |
| **TB** | **39.11** | **39.31 (+0.5%, trong nhiễu)** |

Cặp 3 lần đầu bị nhiễu máy (L10 33.54, `moe_cpu` 4.1 ms gấp đôi), đã chạy lại. Mốc L9 hôm nay đo được 39.1 tok/s (lần trước 38.74). Một lần L10 đơn lẻ đạt 40.04.

**Phân bổ/token (L10, TB):** ple 1.27, hc 2.02, linear 3.98, attn 4.33 (đợi 1.43, lõi 2.27, out 0.34), moe 11.07 (moe_wait 5.32, route 1.0, enq 1.6, cpu 2.0, ins 0.5), trượt thật 19.4, evict 3.9.

**Đòn bẩy #1 tiếp theo:**
- `moe_wait` 5.3 ms là thời gian chờ việc GPU thật (attn out/DeltaNet + HC + router).
- Phần CPU giữa các lần đợi (route + enq + cpu ≈ 4.6 ms/token, GPU rảnh một phần) là khoảng trống lớn nhất: tách luồng xếp kernel (pipeline lớp) hoặc đưa top-k/softmax router lên GPU (lệch bit exp) để bớt quay vòng host.
- Rẻ hơn: gộp `mix_sig` vào GEMV up (đổi ánh xạ hàng), khoảng −81 launch.


## 16. L11: lõi attention lên GPU (bỏ ràng buộc trùng bit ở attention, vẫn qua `gpu_matches_cpu`)

**KV cache trên card:**
- Kích thước: n_kv 2 × head 256 = `kv_dim` 512; K+V f32 = 4 KiB mỗi vị trí mỗi lớp.
- Cấp theo slot, từng nấc 256 vị trí (1 MiB mỗi lớp mỗi nấc). Bài đo (656 vị trí, cap 768) dùng 3 MiB/lớp, tức **30 MiB cho 10 lớp** (≈ 15 slot expert 2 MB, 0.5% của 2 719).
- Trần của đường GPU là `ATTN_MAX_POS` = 2048 (= indexer top-k): tối đa 80 MiB.
- Hết VRAM thì đẩy expert LRU (`Runtime::evict_one`) rồi cấp lại.
- Trượt expert không tăng: `moe_cpu_n` 19.43 → 19.26.

**Thay đổi:**
- `gpu/gemv.ptx`, kernel mới:
  - `attn_prep`: một block 256 luồng mỗi head. RMS norm q/k rồi IMRoPE theo bảng (sin, cos) host tính (`imrope_table`); ghi k vào KV cache, chép v.
  - `attn_dec`: một block mỗi head q. QK theo warp + shuffle, softmax `ex2.approx`, P·V mỗi luồng một chiều, nhân sigmoid(gate).
- `gpu/drv.rs`:
  - `AttnLaunch`, `attn_kv_reserve`, `attn_kv_sync` (chép vị trí host có mà card chưa có, ví dụ sau đường CPU).
  - `attn_step`: GEMV q/k/v/indexer → prep → DtoH sớm (buffer ghim + event) k/v/khoá indexer mới + `inject` → decode → GEMV output vào `self.y`. Chỉ đợi tới event; decode + output chạy tiếp trong lúc host tính gain và `hc_combine` (treo như L8). `bind()` ở đầu nên combine treo được flush đúng thứ tự.
- `gpu/rt.rs`: `try_attn_dev` / `Runtime::attn_dev`. `gpu/mod.rs`: `AttnJob`, `ATTN_MAX_POS`.
- `exp/attn.rs`: `step_dev` thử đường GPU trước, rồi nối k/v/khoá indexer nhận về vào KV cache host (cả `k_lanes`), để đường CPU và indexer ngữ cảnh dài vẫn đúng.
  - `LLMK_GPU_ATTN=0` tắt.
  - Rơi về CPU khi: head ≠ 256, quá 2048 vị trí, hoặc indexer chọn tập con.

**Kiểm tra:**
- fmt --check, clippy `-D warnings` và `cargo test --workspace --release` đều đạt.
- `gpu_matches_cpu` **44/44 top-1, max |Δlogit| 0.00017** (trước 0.00016).
- **656/656 token ID vẫn trùng** (hash `BB-48-08-02-5A-F8`) ở cả 3 lần L11, dù softmax/sigmoid GPU dùng `ex2.approx`.

**A/B (3 cặp xen kẽ, env sạch):**

| Cặp | L10 tok/s | L11 tok/s |
|---|---:|---:|
| 1 (L10 trước) | 39.79 | 42.74 |
| 2 (L11 trước) | 39.29 | 43.20 |
| 3 (L10 trước) | 39.29 | 42.73 |
| **TB** | **39.46** (25.34 ms) | **42.89 (+8.7%, 23.32 ms)** |

**Phân bổ/token (TB, L10 → L11):**
- attn 4.28 → **1.82** (đợi 1.45 → 1.60, lõi 2.24 → 0.07, out 0.32 → 0).
- moe 11.06 → 11.67: moe_wait 5.33 → 6.14, vì giờ chờ cả decode GPU.
- hc 2.00 → 1.89; linear 3.96 → 3.94; ple 1.29.

**kprof L11** (cận trên, TB 256 token):
- `attn_dec` 0.84 ms (10 lần, 84 µs/lần); `attn_prep` 0.33 ms.
- Tổng kernel 17.33 ms, span 31.0 ms (có bật đo).

**Đòn bẩy #1 tiếp theo:**
- `attn_dec` chỉ có 16 block (1 block/head) nên card dùng rất ít. Chia vị trí ra nhiều block (flash-decoding/split-K, gộp bằng kernel thứ hai) có thể 0.84 → ~0.2 ms.
- Lớn hơn: khoảng CPU của MoE (route 0.9 + enq 1.5 + cpu 2.0 ms/token) và `moe_wait` 6.1 ms.
- Đưa router softmax/top-k lên card sẽ bỏ được một lần quay vòng host mỗi lớp.


## 17. L12: split-K (flash-decoding) cho `attn_dec`; router GPU chưa làm

**Thay đổi (`gpu/gemv.ptx`, `gpu/drv.rs`):**
- Kernel `attn_part`: grid (n_q, S); block (h, s) xử lý các vị trí `[s·chunk, (s+1)·chunk)`, ghi `(max, sum, pad, pad, acc[256])` chưa chuẩn hoá.
- Kernel `attn_merge`: 16 block; gộp S phần theo `exp(m_s − M)`, chia tổng, nhân sigmoid(gate).
- Số phần: S = ⌈n_pos/64⌉ kẹp trong [1, 8] (`ATTN_SPLIT_POS`, `ATTN_SPLIT_MAX`). Ở 656 vị trí là 8 phần = 128 block. S = 1 thì dùng `attn_dec` cũ.
- kprof: `attn_dec` 0.84 ms → `attn_part` 0.41 + `attn_merge` 0.05 = **0.46 ms/token**. Tổng kernel 17.33 → 17.08 ms.

**Router MoE trên GPU: chưa làm.** Pha route 0.9 ms gồm softmax/top-k/gate shared ≈ 0.65 ms CPU. Một kernel một block chạy giữa GEMV router và lần đọc về sẽ nằm trên đường găng (≈ 10 µs × 40 lớp). Host vẫn phải đọc `x` (2048 f32) cho expert trượt và vẫn cần id expert để biết trúng/trượt. Lời ước tính chỉ ≈ 0.3 ms mà dễ lật top-k khi hoà điểm, nên để sau.

**Kiểm tra:**
- fmt --check, clippy `-D warnings` và `cargo test --workspace --release` đều đạt.
- `gpu_matches_cpu` 44/44, max |Δlogit| 0.00017.
- Token 656/656 trùng (`BB-48-08-02-5A-F8`).

**A/B (3 cặp, env sạch):**

| Cặp | L11 tok/s | L12 tok/s |
|---|---:|---:|
| 1 (L11 trước) | 43.01 | 43.87 |
| 2 (L12 trước) | 43.02 | 43.76 |
| 3 (L11 trước) | 42.73 | 43.27 |
| **TB** | **42.92** (23.30 ms) | **43.63 (+1.7%, 22.92 ms)** |

**Phân bổ/token L12:** hc 1.91, linear 3.94, attn 1.84 (đợi 1.61), moe 11.21 (moe_wait 5.68 so với 6.11 ở L11; route 0.91, enq 1.45, cpu 2.09, ins 0.48), ple 1.29, trượt 19.1.

**kprof L12** (cận trên): GEMV router f32 `gemv:256:2048` 0.96 ms/40 lần (≈ 87 GB/s); HC up `q4gemv2:8192:256` 1.0 ms/81 lần (≈ 96 GB/s); `mix_sig` 0.91 ms/81 lần; `comb_rms` 0.82 ms/79 lần.


## 18. L13: băng thông kernel GPU và chi phí launch (thử, KHÔNG giữ thay đổi code)

**Mục tiêu (từ kp12_1):** router f32 `gemv:256:2048` 0.96 ms/40 lần (≈ 87 GB/s), HC up `q4gemv2:8192:256` 1.0 ms, `mix_sig` 0.91 ms, `comb_rms` 0.82 ms, beta `q4gemv2:64:2048` 0.51 ms.

**Đã thử: `gemv32u`**: bản sao của `gemv` generic, chỉ cho f32 với `cols % 512 == 0`, vòng trải 4 (4 load w + 4 load x rồi 4 fma đúng thứ tự cột cũ), bỏ nhánh F16/biên. Kết quả trùng bit với `gemv`.
- kprof (`kp13_1.txt`, chính là `kp13a`): router 0.96 → **0.65 ms**/40 lần (≈ 130 GB/s); tổng kernel 17.08 → 17.25 ms (nhiễu).
- `gpu_matches_cpu` 44/44, max |Δlogit| 0.00017; token 656/656 trùng, hash `BB-48-08-02-5A-F8`; fmt, clippy, test đều qua.
- **A/B 3 cặp xen kẽ (gen tok/s, env sạch):**

| Cặp | L12 tok/s | L13 (gemv32u) tok/s |
|---|---:|---:|
| 1 (L12 trước) | 43.87 | 43.52 |
| 2 | 43.52 | 43.82 |
| 3 | 43.86 | 43.86 |
| **TB** | **43.75** | **43.73 (±0%)** |

**Kết luận: bỏ.** GEMV router chạy chồng lên phần CPU/đợi MoE nên không nằm trên đường găng; nhanh hơn 0.3 ms ở kernel không thành tok/s. Code giữ nguyên như L12 (`9180ba6`).

**Không làm (lý do):** gộp `mix_sig` + `comb_rms` và viết lại v2 cho cols=256 (split=1 hiện kém hiệu quả) cần kernel mới lớn. Theo bài học ở trên, chỉ đáng làm nếu chúng nằm trên đường găng. Phân bổ/token cho thấy đường găng vẫn là **moe_wait 5.7 ms + MoE CPU 2.1 ms (trượt ≈ 19 expert/token)**, sau đó tới linear 3.9 ms.

**Còn lại / hướng tiếp:** giảm trượt expert (dự đoán/prefetch expert, cache tốt hơn, thêm slot), chồng CPU-MoE với GPU tốt hơn; sau đó mới tới tối ưu kernel HC/linear (`mix_sig`+`comb_rms`, Q4 cols=256).


## 19. L14: tìm khe card rỗi giữa các lần đợi (hai thử nghiệm, KHÔNG giữ code)

**Bối cảnh:** L12/L13 ở 43.6–44.0 tok/s (≈ 22.8 ms/token), tổng kernel kprof ≈ 17.1 ms, tức còn ≈ 5.8 ms card rỗi mỗi token. Muốn tới 60 tok/s (≤ 16.67 ms) phải bớt ≈ 6.2 ms.

**Đọc code (thứ tự một lớp MoE trên đường GPU):** router GEMV, rồi `stream_sync` (`moe_wait` ≈ 5.6 ms/token: card bận HC + khối + router), rồi host chọn expert (`route` 0.9) và xếp kernel (`enq` 1.45). **Trong 2.35 ms này card không có gì để chạy.** Sau đó card chạy expert trúng (≈ 90 µs/lớp) trong lúc CPU chạy expert trượt (`cpu` ≈ 52 µs/lớp) và chép expert mới (`ins` ≈ 12 µs/lớp). Phần CPU xong trước card nên không thành đuôi chờ. Ở DeltaNet và attention, lần đợi chỉ chờ tới `beta` / q,k,v (event đọc sớm từ L2/L11) trong khi GEMV qkv lớn vẫn chạy, nên host xếp phase 2 kịp và gần như không có khe.

**Thử 1: đẩy lô lệnh WDDM (`cuStreamQuery` sau mỗi nhóm lệnh, hoặc sau mỗi launch).** Giả thuyết là driver WDDM gom lệnh và chỉ gửi khi sync. Kết quả 43.47 (mỗi nhóm) / 43.73 (mỗi launch) tok/s, bằng mức nền: driver không giữ lệnh. **Bỏ.**

**Thử 2: `moe_front`.** Gộp router GEMV, đọc sớm logits + `inject` + `mixed` qua buffer ghim + event (thay hai lần `stream_sync` + hai DtoH), và xếp luôn expert shared (gate/up/swiglu/down) **trước** lần đợi. Card tính shared trong lúc host chọn expert. Đầu ra `down` của routed được ghi ngay trước ô shared để `mix_experts` cộng đúng thứ tự cũ (bản đầu dùng DtoD thì `enq` tăng +0.5 ms nên đã bỏ cách đó).
- Đúng: token 656/656 trùng, hash `BB-48-08-02-5A-F8`; `gpu_matches_cpu` 44/44, max |Δlogit| 0.00017; fmt, clippy, test đều qua.
- **A/B 3 cặp xen kẽ (env sạch):**

| Cặp | L12 tok/s | L14 (moe_front) tok/s |
|---|---:|---:|
| 1 (L12 trước) | 44.01 | 44.25 |
| 2 (L14 trước) | 43.95 | 43.15 |
| 3 (L12 trước) | 43.97 | 43.80 |
| **TB** | **43.98** | **43.73 (−0.6%, trong nhiễu)** |

- Phân bổ (TB L12 → L14): `moe_wait` 5.68 → 5.52, linear 3.89 → 3.78, nhưng `enq` 1.45 → 1.63 và `route` 0.89 → 0.97, nên tổng bằng 0. Shared chỉ ≈ 10 µs card/lớp, và các launch của nó lại cộng vào thời gian host. **Bỏ**, code giữ như L12.

**Kết luận về mốc 60 tok/s:** các khe còn lại nằm ở **thời gian host giữa lần đợi router và lần launch expert** (route + enq ≈ 2.4 ms/token, ≈ 60 µs/lớp; launch trên Windows tốn vài µs mỗi lệnh) và ở **băng thông GEMV Q4/Q6** (≈ 11.4 ms kernel). Các thay đổi nhỏ quanh lần đợi không ăn thua. Muốn bớt 6 ms cần đổi kiến trúc:
1. **Chọn expert trên card** (softmax + top-k + bảng con trỏ expert dựng trên card, gọi kernel expert gián tiếp qua bảng): bỏ hẳn khe route+enq (≈ 2.4 ms) và lần đợi router. Khó vì expert trượt vẫn cần host biết ID (đọc ID về sau, không chặn card) và phải giữ thứ tự cộng.
2. **CUDA Graph** cho chuỗi kernel cố định mỗi lớp (HC → khối → HC): bớt chi phí launch host.
3. **GEMV Q4/Q6 nhanh hơn** (≈ 160–190 GB/s so với 241 GB/s của lm_head): tối đa ≈ 2–3 ms.
4. **Ít expert trượt hơn** (≈ 19/token): CPU hiện không nằm trên đường găng, nhưng mỗi expert trượt được chuyển lên card sẽ thêm việc cho card.

Kể cả làm đủ 1 + 3 (≈ 5 ms) cũng mới quanh 55–57 tok/s. 60 tok/s cần thêm 2 hoặc phần cứng khác.


## 20. L15: băng thông GEMV Q4_K/Q6_K (thử, KHÔNG giữ code)

**Đo theo hình dạng (kp12_1, 256 token cuối, ms/token, cận trên do event kprof):**

| Kernel:rows:cols | Lần/token | ms | GB/s |
|---|---:|---:|---:|
| q4gemv2b:512:2048 (MoE gate/up) | 40 | 2.10 | 191 |
| q6gemv2:248320:2048 (lm_head) | 1 | 1.72 | 242 |
| q6gemv2:12288:2048 | 14 | 1.50 | 192 |
| q4gemv2:12288:2048 | 16 | 1.30 | 174 |
| q4gemv2:8192:256 (HC up) | 81 | 1.15 | 83 |
| q4gemv2:2048:4096 | 40 | 1.04 | 182 |
| q4gemv2ss:260:8192 (HC down) | 60 | 0.88 | 81 |
| mix_sig / comb_rms (từng phần tử) | 81 / 79 | 0.91 / 0.82 | – |
| q6gemv2b:2048:512 (MoE down) | 20 | 0.77 | 191 |

**Thử A: trải vòng ×2 trong `q4gemv2`/`q4gemv2b` (`gen_gemv2.py`).** Đọc hết load của hai siêu khối b và b+split trước, rồi cộng b rồi b+split vào cùng chuỗi `acc`, nên trùng bit (token 656/656, hash `BB-48-08-02-5A-F8`). Với cols = 2048 thì split = 1, mỗi warp đi 8 siêu khối nối tiếp, nên tưởng là thiếu load song song. kprof: **không đổi** (q4gemv2b 2.10 → 2.13 ms, 12288×2048 1.30 → 1.31 ms). Tốc độ 43.28 tok/s, bằng nền. ptxas/occupancy đã che đủ độ trễ.

**Thử B: kernel `q4gemv2r` cho cols = 256 (HC up).** Lặp hàng theo bước lưới (384 khối), hai hàng mỗi vòng, `x` đọc một lần, bỏ smem/bar.sync; trùng bit. kprof: HC up 1.15 → **1.07 ms** (−0.08 ms, ≈ 1 µs/lần). Quá nhỏ để A/B phân biệt (nhiễu ±0.5%).

**Kết luận: bỏ cả hai.** Lý do:
1. Các GEMV lớn đạt 175–195 GB/s. 241 GB/s chỉ có ở lm_head (280 MB, chạy ổn định lâu). Ma trận 1–15 MB tốn thêm vài µs khởi động/đuôi mỗi lần, nên trần thực tế ≈ 200–210 GB/s. Phần còn lấy được ≤ 0.3 ms/token.
2. Các kernel nhỏ (HC up/down, mix_sig, comb_rms, ≈ 1 MB hoặc từng phần tử) đều ≈ 10–14 µs/lần trong kprof. Đó là sàn launch + event chứ không phải băng thông, nên làm kernel nhanh hơn không ăn thua. Chỉ **gộp kernel** (ít launch hơn) hoặc **CUDA Graph** mới bớt được.
3. Ước tính cũ ở mục 19 ("GEMV nhanh hơn được 2–3 ms") là **quá lạc quan**. Con số thật ≤ 0.3–0.5 ms.


## 21. L16: chọn expert trên card (ĐÃ LÀM, giữ: +3.5%)

**Thay đổi:**
1. **Bảng expert trên card** (`rt.rs`): `ETAB_LAYERS=64` × `ETAB_EXPERTS=256` ô 32 B (gate, up, down, 0), 512 KB. Dựng toàn bộ ở lần dùng đầu (sau `sync_copies`).
   - Chèn (`insert_expert`) và đuổi (`reuse_slot`, `remove_expert`) chỉ ghi nhận ô đổi vào `etab_pending`.
   - Các ô đổi được ghi bằng HtoD nhỏ trên stream tính ngay trước `moe_route` kế, sau `wait_copies`. Bảng chỉ trỏ vào slot mới khi copy đã xong.
   - Kernel đã xếp vẫn dùng con trỏ cũ: copy vào slot cũ chạy sau `compute_done` như trước. Ô của expert bị đuổi được xoá trước lần `moe_route` kế của lớp đó.
2. **Kernel `moe_route`** (PTX viết tay, 1 khối 256 luồng):
   - softmax (ex2.approx), top-8 theo (p giảm, chỉ số tăng) như `top_k_indices`;
   - trọng số p/mass, cộng mass theo thứ tự chọn như CPU; gain = sigmoid(sg·x);
   - tra bảng, gom expert trúng theo thứ tự top-k vào bảng con trỏ batched (gate/up n=16, down n=8) và hệ số `a[9]` (`a[8]` = gain);
   - ô trống có con trỏ 0 và hệ số 0, ô `down` trống được ghi 0, nên `moe_mix` cộng đúng thứ tự cũ: trúng theo top-k, rồi shared;
   - đọc sớm ID[8], trọng số[8], cờ trúng[8], số trúng.
3. **Lưới cố định:** `q4gemv2b`/`q6gemv2b` thoát cả khối khi con trỏ trọng số = 0 (`gen_gemv2.py`, ptx giữ LF). Gate/up 16 ô, down 8 ô. Shared launch riêng vào ô 8, swiglu 9·I, `moe_mix` n = 9.
4. **Host** (`ffn.rs::gpu_route_rest`) đợi một event: lấy ID, trọng số, `x`, `inject`. Cập nhật LRU cho expert trúng (`touch_experts`), tính expert trượt trên CPU với trọng số card trả về, rồi chép expert mới như cũ.
5. `LLMK_GPU_ROUTE=0` về đường L12 (đã kiểm: 43.17 tok/s, token trùng).

**Đúng:**
- token 656/656 trùng, hash `BB-48-08-02-5A-F8`, cả với L16 lẫn `LLMK_GPU_ROUTE=0`;
- `gpu_matches_cpu` 44/44 top-1, max |Δlogit| 0.00019 (L12: 0.00017);
- fmt, clippy `-D warnings`, `cargo test --workspace --release` đều qua.

**A/B 3 cặp xen kẽ (env sạch, gen tok/s):**

| Cặp | L12 | L16 |
|---|---:|---:|
| 1 (L12 trước) | 44.14 | 45.74 |
| 2 (L16 trước) | 44.08 | 45.62 |
| 3 (L12 trước) | 43.77 | 45.27 |
| **TB** | **44.00** (22.73 ms) | **45.54 (+3.5%, 21.96 ms)** |

**Phân bổ/token (TB 3 lần, L12 → L16):** route 0.89 → 0.06, enq 1.44 → 0, moe_wait 5.66 → 5.95, cpu 2.06 → 2.27, ins 0.47 → 0.50, moe_cpu_n ≈ 19.1 → 19.6. moe 11.1 → 9.4 ms, nhưng hc 1.9 → 2.2, linear 3.9 → 4.27 và attn 1.83 → 1.99, vì card bận hơn nên các lần đợi sau dài ra.

**kprof (`kp16_1`, cận trên):** tổng kernel 17.08 → **20.00 ms** (+2.9 ms):
- `q4gemv2b` 2.10 → 3.50 ms, `q6gemv2b` 0.77 → 1.24 ms (ô trống vẫn launch khối, và shared ra khỏi batch);
- `q4gemv2` 193 → 293 lần (shared gate/up/down riêng);
- `moe_route` 0.59 ms/40 lần.

Khe host đã mất, nhưng card làm thêm việc thừa.

**Bước tiếp (cải thiện L16):**
1. Đưa shared vào bảng batched (ô 8) khi cùng kiểu với routed, bỏ ≈ 100 launch/token.
2. Lưới y theo số trúng thật thay vì 16/8 (cần đọc ngược hoặc launch gián tiếp), hoặc kernel batched tự lặp các ô có thật.
3. `moe_route` nhanh hơn: top-8 bằng một lượt bitonic thay vì 8 vòng bar.sync.

Ba việc này có thể lấy lại 1.5–2.5 ms kernel. Cộng CUDA Graph, ước tính ≈ 50–52 tok/s. 60 tok/s vẫn cần giảm mạnh thời gian kernel (gộp kernel nhỏ).


## 22. L17 — shared expert gộp vào batched + moe_route 1 warp (kết quả đo)

Thay đổi (trên L16 `ee0b8f8`):
- `moe_route` viết lại thành 1 warp (32 thread, nhãn `MW_*`): mỗi lane 8 expert (e = lane + 32j), softmax bằng ex2.approx, top-8 qua 8 vòng shfl.bfly (p giảm dần, index tăng dần, giữ đúng tie-break của CPU), gain dot 2048 + sigmoid, lane 0 làm compaction. Các slot rỗng nh..7 có w=0, a=0 và slot down bị zero hoá, nên thứ tự cộng trong `moe_mix` vẫn như cũ.
- Khi dtype/cols của shared expert khớp kinds[0]/kinds[0]/kinds[1], kernel route ghi luôn slot 8 vào bảng nên gate/up chạy n=18 và down chạy n=9 trong cùng một launch `q4gemv2b`/`q6gemv2b`. Nếu không khớp thì fallback về n=16/8 + `launch_kind` riêng như L16.
- Scratch: off_tg=a+16, off_td=off_tg+108, off_rb=off_td+54.

Đo (RTX 4060, Q4_K_M, 256 token, LLMK_PROFILE=1, xen kẽ A/B):
| cặp | L16 | L17 |
|---|---|---|
| 1 | 45.50 | 46.29 |
| 2 | 45.85 | 46.39 |
| 3 | 45.08 | 46.09 |
| TB | 45.48 | 46.26 (+1.7%) |

- Token 656/656, hash BB-48-08-02-5A-F8 ở mọi lần chạy; gpu_matches_cpu khớp top-1 44/44, max |Δlogit| 0.00018.
- LLMK_GPU_ROUTE=0: 43.02 tok/s, hash giống hệt (fallback chạy được).
- kprof kp17_1: tổng 18.40 ms (L16 20.00 ms). q4gemv2b 3.28 ms/60 (gồm cả shared; L16 3.50 + launch shared riêng), q6gemv2b 0.77 ms/20 (L16 1.24), moe_route 0.69 ms/40 (L16 0.59: bản 1 warp **không** nhanh hơn trong kprof, nhưng tổng thể vẫn thắng nên giữ lại; có thể thử lại bản 256 thread + shared slot).
- moe_ms 9.48 → ~9.2; moe_cpu_n ~19.1 (CPU vẫn là nút cổ chai, khoảng 5.9 ms moe_wait mỗi token).
