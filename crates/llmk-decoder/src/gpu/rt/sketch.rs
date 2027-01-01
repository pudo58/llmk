//! Dựng bản phác 2 bit của LM head lúc mở model và giữ nó trên card.

use super::*;
use crate::gpu::drv::Sketch;
use llmk_consts::decoder::gpu::sketch::{CUT, DENSE_SPARE, LOW, MIN_SLOTS};

/// Số hàng xếp xen kẽ trong một nhóm: một warp đọc trọn một dòng cache mỗi từ.
fn lanes() -> usize {
    32
}

/// Bản phác của các hàng Q6_K trong `weight`: `(bit, [scale, sai số] mỗi hàng)`.
///
/// Hàng `w` xấp xỉ bằng `scale * v`, `v` cột = `±1 ± LOW`. `scale` lấy từ `|w|² / (w · v)` nên phần
/// của `x` cùng hướng với `w` không bị co lại. Sai số là `|w - scale * v| / sqrt(cols)`: nhân với
/// `|x|` ra độ lệch chuẩn của điểm thô.
pub(super) fn sketch_rows(weight: &[u8], rows: usize, cols: usize) -> Option<(Vec<u32>, Vec<f32>)> {
    let words = cols / 16;
    let row_bytes = cols / 256 * 210;
    if rows == 0 || weight.len() != rows * row_bytes {
        return None;
    }
    let mut bits = vec![0u32; rows.next_multiple_of(lanes()) * words];
    let mut meta = vec![0f32; rows * 2];
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let step = rows.div_ceil(threads).next_multiple_of(lanes());
    let jobs = bits
        .chunks_mut(step * words)
        .zip(meta.chunks_mut(step * 2))
        .zip(weight.chunks(step * row_bytes));
    let ok = std::sync::atomic::AtomicBool::new(true);
    std::thread::scope(|scope| {
        for ((bits, meta), weight) in jobs {
            let ok = &ok;
            scope.spawn(move || {
                let mut w = vec![0f32; cols];
                for (row, raw) in weight.chunks_exact(row_bytes).enumerate() {
                    for (block, out) in raw
                        .as_chunks::<210>()
                        .0
                        .iter()
                        .zip(w.as_chunks_mut::<256>().0)
                    {
                        if llmk_cpu::dequant_block_q6_k(block, out).is_err() {
                            ok.store(false, Relaxed);
                        }
                    }
                    let base = row / lanes() * lanes() * words + row % lanes();
                    let [scale, err] = sketch_row(&w, |word, value| {
                        bits[base + word * lanes()] = value;
                    });
                    meta[row * 2] = scale;
                    meta[row * 2 + 1] = err;
                }
            });
        }
    });
    // Hàng không hữu hạn thì không có cận: bỏ cả bản phác.
    (ok.into_inner() && meta.iter().all(|v| v.is_finite())).then_some((bits, meta))
}

fn sketch_row(w: &[f32], mut put: impl FnMut(usize, u32)) -> [f32; 2] {
    let square: f64 = w.iter().map(|v| f64::from(*v).powi(2)).sum();
    let cut = CUT * (square / w.len() as f64).sqrt() as f32;
    let mut dot = 0f64;
    let mut size = 0f64;
    for (word, group) in w.as_chunks::<16>().0.iter().enumerate() {
        let mut value = 0u32;
        for (col, &v) in group.iter().enumerate() {
            // Hai dấu cùng chiều là giá trị lớn, ngược chiều là giá trị nhỏ.
            let sign = v >= 0.0;
            let low = sign == (v.abs() >= cut);
            let at = col / 4 * 8 + col % 4;
            value |= u32::from(sign) << at | u32::from(low) << (at + 4);
            let level = f64::from(if sign { 1.0 } else { -1.0f32 } + if low { LOW } else { -LOW });
            dot += f64::from(v) * level;
            size += level * level;
        }
        put(word, value);
    }
    if dot <= 0.0 {
        return [0.0, (square / w.len() as f64).sqrt() as f32];
    }
    let scale = square / dot;
    // |w - s v|² = |w|² - 2 s (w·v) + s² |v|², với s (w·v) = |w|².
    let left = (scale * scale * size - square).max(0.0);
    [scale as f32, (left / w.len() as f64).sqrt() as f32]
}

/// Bản phác LM head của runtime.
pub(super) trait SketchRuntime {
    /// Dựng bản phác cho `output.weight`. Bỏ qua khi `LLMK_GPU_G4` nhỏ hơn 2, ma trận không hợp, hoặc
    /// VRAM nên để cho expert. `layout` là (byte một slot, số expert).
    fn open_sketch(&mut self, session: &Session, layout: (u64, u64)) -> Result<(), GpuError>;

    /// Đọc `mixed` và xếp lượt chọn token. `false`: chưa làm gì.
    fn pick_ahead(&mut self, mixed: &mut [f32]) -> Result<bool, GpuError>;

    /// Token của `x`: lấy từ lượt đã xếp trước nếu đúng vector đó, không thì chạy cả lượt.
    fn greedy_fast(&mut self, mat: DevMat, x: &[f32]) -> Result<Option<u32>, GpuError>;

    /// Như `greedy_fast`, cho ít nhất `k` token đứng đầu (`SketchOps::top_sketch`).
    fn leaders_fast(
        &mut self,
        mat: DevMat,
        x: &[f32],
        k: usize,
    ) -> Result<Option<Vec<(f32, u32)>>, GpuError>;
}

impl SketchRuntime for Runtime {
    fn open_sketch(
        &mut self,
        session: &Session,
        (slot, experts): (u64, u64),
    ) -> Result<(), GpuError> {
        if llmk_env::GPU_G4.parse::<u64>().unwrap_or(2) < 2 {
            return Ok(());
        }
        let Ok(weight) = session.resident_tensor("output.weight") else {
            return Ok(());
        };
        let Some(mat) = self.resident.get(&HostKey::of(weight)) else {
            return Ok(());
        };
        if !matches!(mat.kind, DevKind::Q6) || !Sketch::takes(mat.cols) {
            return Ok(());
        }
        let (of, rows, cols) = (mat.ptr, mat.rows, mat.cols);
        let bits_bytes = rows.next_multiple_of(lanes()) * cols / 4;
        let meta_end = (bits_bytes + rows * 8).next_multiple_of(256);
        let bytes = meta_end + Sketch::work_bytes(rows, cols);
        let (free, _) = self.dev.mem_info()?;
        if experts == 0 && free < bytes as u64 + DENSE_SPARE {
            return Ok(());
        }
        let room = |used: u64| {
            free.saturating_sub(RESERVE + SSM_BUDGET + DECODE_WORK + used)
                .checked_div(slot)
                .unwrap_or(u64::MAX)
        };
        let (before, after) = (room(0), room(bytes as u64));
        if after < experts && (after < MIN_SLOTS as u64 || before >= experts) {
            return Ok(());
        }
        let Some((bits, meta)) = sketch_rows(weight, rows, cols) else {
            return Ok(());
        };
        let ptr = self.dev.alloc(bytes)?;
        // SAFETY: `u32` đã khởi tạo, đọc đúng số byte của vec.
        let raw = unsafe { std::slice::from_raw_parts(bits.as_ptr().cast(), bits_bytes) };
        let meta_at = ptr + bits_bytes as u64;
        self.dev.upload(ptr, raw)?;
        // SAFETY: như trên, cho `f32`.
        let raw = unsafe { std::slice::from_raw_parts(meta.as_ptr().cast(), rows * 8) };
        self.dev.upload(meta_at, raw)?;
        self.sketch = Some(Sketch {
            of,
            bits: ptr,
            meta: meta_at,
            work: ptr + meta_end as u64,
        });
        Ok(())
    }

    fn pick_ahead(&mut self, mixed: &mut [f32]) -> Result<bool, GpuError> {
        let (Some((key, rows, top)), Some(sketch)) = (self.ahead.plan, self.sketch) else {
            return Ok(false);
        };
        let Some(mat) = self.resident.get(&key).filter(|mat| mat.rows == rows) else {
            return Ok(false);
        };
        let mat = DevMat {
            ptr: mat.ptr,
            rows: mat.rows,
            cols: mat.cols,
            kind: mat.kind,
        };
        self.dev.mix_and_pick(mat, sketch, mixed, top)
    }

    fn greedy_fast(&mut self, mat: DevMat, x: &[f32]) -> Result<Option<u32>, GpuError> {
        let Some(sketch) = self.sketch else {
            return Ok(None);
        };
        if self.ahead.take(x, 0) {
            return self.dev.pick_wait();
        }
        self.dev.greedy_sketch(mat, sketch, x)
    }

    fn leaders_fast(
        &mut self,
        mat: DevMat,
        x: &[f32],
        k: usize,
    ) -> Result<Option<Vec<(f32, u32)>>, GpuError> {
        let Some(sketch) = self.sketch else {
            return Ok(None);
        };
        if self.ahead.take(x, k) {
            return self.dev.top_wait();
        }
        self.dev.top_sketch(mat, sketch, x, k)
    }
}

/// Lượt chọn token xếp trước cho token đang chạy.
#[derive(Default)]
pub(super) struct LmAhead {
    /// LM head, số hàng, và số token cần lấy (0: chỉ token đứng đầu). `None` khi token này không cần
    /// chọn trên card.
    plan: Option<(HostKey, usize, usize)>,
    /// Vector đã giao cho card cùng số token cần lấy, chưa lấy kết quả.
    sent: Option<(Vec<f32>, usize)>,
}

impl LmAhead {
    /// Lượt đang chờ có đúng là của `x` và `top` không. Lượt chờ bị bỏ dù đúng hay sai.
    fn take(&mut self, x: &[f32], top: usize) -> bool {
        self.sent.take().is_some_and(|(sent, asked)| {
            asked == top
                && sent.len() == x.len()
                && sent.iter().zip(x).all(|(a, b)| a.to_bits() == b.to_bits())
        })
    }
}

/// Token kế có chọn token bằng `weight` (`rows` hàng) trên đầu ra của lớp cuối hay không. `top` bằng 0
/// thì lấy token đứng đầu (`try_greedy`), khác 0 thì lấy chừng ấy token (`try_leaders`).
pub(crate) fn lm_plan(plan: Option<(&[u8], usize)>, top: usize) {
    let mut slot = access();
    if let Some(rt) = slot.as_mut() {
        rt.ahead = LmAhead {
            plan: plan.map(|(weight, rows)| (HostKey::of(weight), rows, top)),
            sent: None,
        };
    }
}

/// Đọc đầu ra lớp cuối vào `mixed`, và nếu token này chọn bằng LM head trên card thì giao luôn lượt
/// chọn, để card chạy nó trong lúc host ghi sổ.
pub(crate) fn mix_ahead(mixed: &mut [f32]) -> Result<(), GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Err(GemvError::Device(
            llmk_env::tr!("GPU đã tắt giữa token", "GPU shut down mid-token").into(),
        ));
    };
    let err = |err: GpuError| GemvError::Device(err.msg);
    if rt.pick_ahead(mixed).map_err(err)? {
        let top = rt.ahead.plan.map_or(0, |plan| plan.2);
        rt.ahead.sent = Some((mixed.to_vec(), top));
        return Ok(());
    }
    rt.dev.mix_read(&mut [], Some(mixed)).map_err(err)
}
