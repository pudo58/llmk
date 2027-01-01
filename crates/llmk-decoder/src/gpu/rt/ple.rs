//! PLE lớp 1 của một lô trên card: cấp một vùng, GEMM key/value giữ trên card, chạy `ple.ptx`,
//! vá ca khó bằng hàm CPU caller đưa vào. Thứ tự cộng như `exp/ple.rs`, nên residual trùng bit.

use super::super::PleSpec;
use super::super::drv::PleLaunch;
use super::*;
use llmk_consts::decoder::gpu::rt::ple::HARD_CAP;

/// Vùng device của một lô PLE.
pub(crate) struct PleBufs {
    block: u64,
    key: DevMat,
    value: DevMat,
    x: u64,
    launch: PleLaunch,
    base: u64,
    width: usize,
    cols: usize,
    done: usize,
    n: usize,
    part_max: usize,
}

fn as_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 không có byte đệm; độ dài tính bằng byte của cùng vùng nhớ.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

fn as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    // SAFETY: như `as_bytes`; mọi mẫu bit là f32 hợp lệ.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), std::mem::size_of_val(v)) }
}

fn dev_err(err: GpuError) -> GemvError {
    GemvError::Device(err.msg)
}

/// Cấp vùng và nạp norm, conv, lịch sử conv. `None` khi ma trận key/value không ở card hoặc
/// kích thước không hợp kernel: caller tính trên CPU như cũ.
pub(crate) fn ple_begin(spec: &PleSpec<'_>) -> Result<Option<PleBufs>, GemvError> {
    let mut slot = access();
    let Some(rt) = slot.as_mut() else {
        return Ok(None);
    };
    let width = spec.hc * spec.hidden;
    let hist = spec.kern.saturating_sub(1) * spec.dil;
    let fits = spec.hidden.is_multiple_of(4)
        && spec.kern >= 1
        && spec.part_max > 0
        && spec.init.len() == hist * width
        && spec.conv.len() >= spec.kern * width
        && [spec.norm_key, spec.norm_query, spec.norm_conv]
            .iter()
            .all(|v| v.len() == width)
        && u32::try_from((hist + spec.part_max) * width).is_ok();
    if !fits {
        return Ok(None);
    }
    let (Some(key), Some(value)) = (
        rt.resident_mat(spec.key_w, width, spec.cols),
        rt.resident_mat(spec.value_w, spec.hidden, spec.cols),
    ) else {
        return Ok(None);
    };
    if ![key.kind, value.kind]
        .iter()
        .all(|k| matches!(k, DevKind::Q4 | DevKind::Q6))
        || !spec.cols.is_multiple_of(256)
    {
        return Ok(None);
    }
    let pad = |floats: usize| (floats * 4).next_multiple_of(256);
    let parts = [
        width,
        width,
        width,
        spec.kern * width,
        (hist + spec.part_max) * width,
        spec.part_max * spec.cols,
        spec.part_max * width,
        spec.part_max * spec.hidden,
        spec.part_max * spec.hc,
        4 + HARD_CAP * 2,
    ];
    let total: usize = parts.iter().map(|&f| pad(f)).sum();
    let block = loop {
        match rt.dev.alloc(total) {
            Ok(ptr) => break ptr,
            Err(err) if err.code == CUDA_OOM => {
                if !rt.evict_vram().map_err(dev_err)? {
                    return Ok(None);
                }
                rt.full = true;
                rt.shrunk = true;
            }
            Err(err) => return Err(dev_err(err)),
        }
    };
    let mut at = [0u64; 10];
    let mut off = block;
    for (slot, &f) in at.iter_mut().zip(&parts) {
        *slot = off;
        off += pad(f) as u64;
    }
    let launch = PleLaunch {
        keys: at[6],
        values: at[7],
        res: spec.base,
        ring: at[4],
        gate: at[8],
        hard: at[9],
        norm_key: at[0],
        norm_query: at[1],
        norm_conv: at[2],
        conv: at[3],
        m: 0,
        hc: spec.hc as u32,
        hidden: spec.hidden as u32,
        kern: spec.kern as u32,
        dil: spec.dil as u32,
        hist: hist as u32,
        cap: HARD_CAP as u32,
        eps: spec.eps,
        scale: 1.0 / (spec.hidden as f32).sqrt(),
    };
    let bufs = PleBufs {
        block,
        key,
        value,
        x: at[5],
        launch,
        base: spec.base,
        width,
        cols: spec.cols,
        done: 0,
        n: spec.n,
        part_max: spec.part_max,
    };
    let loaded = [
        (at[0], spec.norm_key),
        (at[1], spec.norm_query),
        (at[2], spec.norm_conv),
        (at[3], &spec.conv[..spec.kern * width]),
        (at[4], spec.init),
    ]
    .into_iter()
    .try_for_each(|(dst, src)| rt.dev.htod_bytes(dst, as_bytes(src)));
    if let Err(err) = loaded {
        rt.dev.free_ptr(block);
        return Err(dev_err(err));
    }
    Ok(Some(bufs))
}

/// Số ca khó vừa ghi, và (chỉ số, giá trị) của chúng.
fn read_hard(dev: &Device, l: &PleLaunch) -> Result<(Vec<u32>, Vec<f32>), GemvError> {
    let mut count = [0u8; 4];
    dev.ple_read(l.hard, &mut count).map_err(dev_err)?;
    let n = u32::from_le_bytes(count) as usize;
    if n > l.cap as usize {
        return Err(GemvError::Device(llmk_env::text!(
            "PLE: {n} ca khó vượt {}",
            "PLE: {n} hard cases exceed {}",
            l.cap
        )));
    }
    let mut idx = vec![0u32; n];
    let mut val = vec![0f32; n];
    if n > 0 {
        // SAFETY: u32 không có byte đệm; mọi mẫu bit là u32 hợp lệ.
        let idx_bytes =
            unsafe { std::slice::from_raw_parts_mut(idx.as_mut_ptr().cast::<u8>(), n * 4) };
        dev.ple_read(l.hard + 16, idx_bytes).map_err(dev_err)?;
        let vals = l.hard + 16 + u64::from(l.cap) * 4;
        dev.ple_read(vals, as_bytes_mut(&mut val))
            .map_err(dev_err)?;
    }
    Ok((idx, val))
}

impl PleBufs {
    /// PLE của `m` token kế tiếp; `xs` là vector PLE `[m, cols]`. `sigmoid`, `silu` là hàm CPU
    /// cho ca khó. Lỗi giữa chừng để residual của lô đã sửa một phần: caller trả lỗi.
    pub(crate) fn part(
        &mut self,
        xs: &[f32],
        m: usize,
        sigmoid: fn(f32) -> f32,
        silu: fn(f32) -> f32,
    ) -> Result<(), GemvError> {
        if m == 0 {
            return Ok(());
        }
        if m > self.part_max || xs.len() != m * self.cols || self.done + m > self.n {
            return Err(GemvError::Device(
                llmk_env::tr!("PLE: đoạn lệch kích thước", "PLE: part size mismatch").into(),
            ));
        }
        let mut slot = access();
        let Some(rt) = slot.as_mut() else {
            return Err(GemvError::Device(
                llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
            ));
        };
        let dev = &mut rt.dev;
        let l = PleLaunch {
            res: self.base + (self.done * self.width * 4) as u64,
            m: m as u32,
            ..self.launch
        };
        dev.htod_bytes(self.x, as_bytes(xs)).map_err(dev_err)?;
        dev.launch_q2_multi(self.key, self.x, l.keys, m)
            .map_err(dev_err)?;
        dev.launch_q2_multi(self.value, self.x, l.values, m)
            .map_err(dev_err)?;
        dev.memset_zero(l.hard, 16).map_err(dev_err)?;
        dev.ple_gate(&l).map_err(dev_err)?;
        let (idx, val) = read_hard(dev, &l)?;
        if !idx.is_empty() {
            let mut gates = vec![0f32; m * l.hc as usize];
            dev.ple_read(l.gate, as_bytes_mut(&mut gates))
                .map_err(dev_err)?;
            for (&i, &x) in idx.iter().zip(&val) {
                gates[i as usize] = sigmoid(x);
            }
            dev.htod_bytes(l.gate, as_bytes(&gates)).map_err(dev_err)?;
        }
        dev.ple_norm(&l).map_err(dev_err)?;
        dev.memset_zero(l.hard, 16).map_err(dev_err)?;
        dev.ple_conv(&l).map_err(dev_err)?;
        let (idx, mut val) = read_hard(dev, &l)?;
        if !idx.is_empty() {
            for v in &mut val {
                *v = silu(*v);
            }
            let vals = l.hard + 16 + u64::from(l.cap) * 4;
            dev.htod_bytes(vals, as_bytes(&val)).map_err(dev_err)?;
            dev.ple_fix(&l, idx.len() as u32).map_err(dev_err)?;
        }
        // Vòng normed: `hist` hàng cuối (gồm cả đoạn này) về đầu cho đoạn sau.
        let row = (self.width * 4) as u64;
        let hist = l.hist as usize;
        if hist > 0 {
            let src = l.ring + m as u64 * row;
            if m >= hist {
                dev.dtod(l.ring, src, hist * self.width * 4)
                    .map_err(dev_err)?;
            } else {
                let mut tail = vec![0f32; hist * self.width];
                dev.ple_read(src, as_bytes_mut(&mut tail))
                    .map_err(dev_err)?;
                dev.htod_bytes(l.ring, as_bytes(&tail)).map_err(dev_err)?;
            }
        }
        self.done += m;
        Ok(())
    }

    /// Đợi xong, trả `hist` hàng normed cuối (lịch sử conv mới) và thả vùng. Mọi token của lô
    /// phải đã tính.
    pub(crate) fn finish(mut self) -> Result<Vec<f32>, GemvError> {
        if self.done != self.n {
            return Err(GemvError::Device(
                llmk_env::tr!(
                    "PLE trên card chưa đủ lô",
                    "PLE on the card has not received the whole batch"
                )
                .into(),
            ));
        }
        let mut hist = vec![0f32; self.launch.hist as usize * self.width];
        {
            let mut slot = access();
            let Some(rt) = slot.as_mut() else {
                return Err(GemvError::Device(
                    llmk_env::tr!("GPU đã tắt giữa lô", "GPU shut down mid-batch").into(),
                ));
            };
            rt.dev
                .ple_read(self.launch.ring, as_bytes_mut(&mut hist))
                .map_err(dev_err)?;
        }
        self.release();
        Ok(hist)
    }

    fn release(&mut self) {
        let block = std::mem::take(&mut self.block);
        if block == 0 {
            return;
        }
        let mut slot = access();
        if let Some(rt) = slot.as_mut() {
            // `cuMemFree` đợi mọi DMA đang chạy, kể cả lô expert nạp sẵn: để cuối lô mới trả.
            rt.later.push(block);
        }
    }
}

impl Drop for PleBufs {
    fn drop(&mut self) {
        self.release();
    }
}
