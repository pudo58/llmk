//! Bước 7 theo đoạn: PLE của cả lô tính dần từng đoạn token, để đoạn sau còn đang gom hàng
//! thì đoạn trước đã chạy GEMM key/value và conv. Từng token cùng phép tính, cùng thứ tự cộng
//! với `batch_kv` + `apply_batch`.

use super::*;

/// PLE của một lô tính theo đoạn. Chỉ sửa bản residual trên host; `finish` mới ghi lên card
/// và đổi lịch sử conv, nên bỏ giữa chừng (caller về đường cũ) không để lại dấu.
pub(crate) struct PleRun {
    /// Residual `[n, hc * hidden]` của cả lô sau lớp trước, cộng PLE tại chỗ.
    residuals: Vec<f32>,
    /// `normed` (trước conv) của các token đã tính.
    normed: Vec<f32>,
    /// Lịch sử conv trước lô.
    init: Vec<f32>,
    /// Số token đầu lô đã tính xong.
    done: usize,
}

impl PleRun {
    /// Đọc residual của `n` token từ `base` (đợi card chạy xong lớp trước).
    pub(crate) fn start(
        cfg: &ExpConfig,
        state: &ExpState,
        weights: &PleWeights,
        base: u64,
        n: usize,
    ) -> Result<Self, ExpError> {
        let width = cfg.hc * cfg.hidden;
        let kernel = cfg.ple.conv_k;
        let hist = kernel.saturating_sub(1) * cfg.ple.ngram.max(1);
        let init = state.ple_hist[weights.slot].clone();
        if kernel == 0 || init.len() != hist * width || weights.conv.len() < kernel * width {
            return Err(ExpError::Layout("PLE conv lô lệch kích thước".into()));
        }
        let mut residuals = vec![0f32; n * width];
        crate::gpu::dev_read(base, &mut residuals)?;
        Ok(Self {
            residuals,
            normed: vec![0f32; n * width],
            init,
            done: 0,
        })
    }

    /// PLE của đoạn token kế tiếp, `ples` là vector PLE từng token của đoạn. `false` khi
    /// GEMM không chạy được trên card hoặc vector lệch cỡ; caller bỏ `PleRun`.
    pub(crate) fn part(
        &mut self,
        session: &Session,
        cfg: &ExpConfig,
        weights: &PleWeights,
        ples: &[Vec<f32>],
    ) -> Result<bool, ExpError> {
        let m = ples.len();
        let Some(cols) = ples.first().map(Vec::len) else {
            return Ok(true);
        };
        let hidden = cfg.hidden;
        let width = cfg.hc * hidden;
        let (a, b) = (self.done, self.done + m);
        if b * width > self.residuals.len() {
            return Err(ExpError::Layout("đoạn PLE vượt lô".into()));
        }
        let mut xs = Vec::with_capacity(m * cols);
        for p in ples {
            if p.len() != cols {
                return Ok(false);
            }
            xs.extend_from_slice(p);
        }
        let Some((keys, values)) = super::kv_rows(session, cfg, weights, &xs, m)? else {
            return Ok(false);
        };
        let Self {
            residuals,
            normed,
            init,
            done,
        } = self;
        let norms = &weights.norms;
        let mut gated = vec![0f32; m * width];
        let gated_ptr = super::super::ffn::OutPtr(gated.as_mut_ptr());
        let normed_ptr = super::super::ffn::OutPtr(normed[a * width..].as_mut_ptr());
        let failed = std::sync::atomic::AtomicBool::new(false);
        let res: &[f32] = &residuals[a * width..b * width];
        llmk_cpu::parallel_for(m, &|start, end| {
            for i in start..end {
                // SAFETY: token `i` của đoạn chỉ ghi `gated`/`normed` đoạn `[i * width,
                // (i + 1) * width)` (tính từ đầu đoạn); các phần của pool không chồng nhau.
                let (g, nm) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(gated_ptr.get().add(i * width), width),
                        std::slice::from_raw_parts_mut(normed_ptr.get().add(i * width), width),
                    )
                };
                let ok = pre_conv(
                    cfg,
                    norms,
                    &res[i * width..(i + 1) * width],
                    &keys[i * width..(i + 1) * width],
                    &values[i * hidden..(i + 1) * hidden],
                    g,
                    nm,
                );
                if ok.is_err() {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        });
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(ExpError::Layout("PLE lô lỗi norm".into()));
        }
        // Conv nhân quả: token `t` đọc `normed` của token cũ hơn (đoạn trước hoặc đoạn này,
        // đã tính xong) hoặc lịch sử trước lô; cùng thứ tự cộng với `apply_batch`.
        let kernel = cfg.ple.conv_k;
        let dil = cfg.ple.ngram.max(1);
        let hist = kernel.saturating_sub(1) * dil;
        let w = &weights.conv;
        let normed_ref: &[f32] = normed;
        let init_ref: &[f32] = init;
        let res_ptr = super::super::ffn::OutPtr(residuals.as_mut_ptr());
        llmk_cpu::parallel_for(m, &|start, end| {
            for i in start..end {
                let t = a + i;
                // SAFETY: token `t` chỉ ghi residual đoạn `[t * width, (t + 1) * width)`; các
                // phần của pool không chồng nhau, `residuals` sống tới hết `parallel_for`.
                let res =
                    unsafe { std::slice::from_raw_parts_mut(res_ptr.get().add(t * width), width) };
                for c in 0..width {
                    let mut sum = 0.0f32;
                    for k in 0..kernel {
                        let lag = (kernel - 1 - k) * dil;
                        let sample = if lag <= t {
                            normed_ref[(t - lag) * width + c]
                        } else {
                            init_ref[(hist + t - lag) * width + c]
                        };
                        sum += w[k + kernel * c] * sample;
                    }
                    res[c] += gated[i * width + c] + super::super::math::silu(sum);
                }
            }
        });
        *done = b;
        Ok(true)
    }

    /// Ghi residual đã cộng PLE lên `base` rồi đổi lịch sử conv như `apply_batch`. Mọi token
    /// của lô phải đã tính.
    pub(crate) fn finish(
        self,
        cfg: &ExpConfig,
        state: &mut ExpState,
        weights: &PleWeights,
        base: u64,
    ) -> Result<(), ExpError> {
        let width = cfg.hc * cfg.hidden;
        let n = self.done;
        if n * width != self.residuals.len() {
            return Err(ExpError::Layout("PLE theo đoạn chưa đủ lô".into()));
        }
        crate::gpu::dev_write(base, &self.residuals)?;
        let hist = cfg.ple.conv_k.saturating_sub(1) * cfg.ple.ngram.max(1);
        let mut next = vec![0f32; hist * width];
        for j in 0..hist {
            let row = if n + j >= hist {
                &self.normed[(n + j - hist) * width..(n + j - hist + 1) * width]
            } else {
                &self.init[(n + j) * width..(n + j + 1) * width]
            };
            next[j * width..(j + 1) * width].copy_from_slice(row);
        }
        state.ple_hist[weights.slot] = next;
        Ok(())
    }
}
