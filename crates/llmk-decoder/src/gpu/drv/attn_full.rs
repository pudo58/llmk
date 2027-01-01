//! Attention nhìn cả prefix cho head 128 và 64 (`attn_full.ptx`): lõi dùng chung, và cả lô prefill.

use super::super::{DenseBatch, FullShape};
use super::dense::{Gemm, KvForm, gemm_kind};
use super::moe::Fp4Kernels;
use super::*;
use llmk_consts::decoder::gpu::drv::attn_full::{
    FIXED, GROUP_MAX, PART_HEAD, SPLIT_MAX, SPLIT_POS, TILE, WARPS, WIDE_MIN, WIDE_ROWS,
};

/// Số khối chia nhau `n_pos` vị trí của ít token. Lô nhiều token đã đủ khối nên không chia.
pub(super) fn full_splits(tokens: usize, n_pos: usize) -> usize {
    if tokens > TILE {
        return 1;
    }
    n_pos.div_ceil(SPLIT_POS).clamp(1, SPLIT_MAX)
}

/// Số f32 vùng tạm của `tokens` token, chia `splits` khối.
pub(super) fn full_part_len(s: FullShape, tokens: usize, splits: usize) -> usize {
    tokens * splits * WARPS * s.n_q * (s.head + PART_HEAD)
}

/// Kiểu số của các phép chiếu. Qwen3-30B và gpt-oss giữ FP16: thời gian của chúng nằm ở expert.
fn proj_kind(shape: FullShape) -> Gemm {
    if shape.fixed() || shape.sinks {
        Gemm::Half
    } else {
        gemm_kind()
    }
}

/// Vùng tạm của `lot` (byte từ đầu vùng dense).
struct LotMap {
    tile: usize,
    /// Trọng số FP16 của đầu ra; q, k, v nằm ở đầu vùng.
    out_w: usize,
    raw: usize,
    /// Chỉ khi hidden phải đệm: đầu vào đã đệm và đầu ra chưa cộng bias.
    wide: usize,
    q: usize,
    att: usize,
    tmp: usize,
    table: usize,
    part: usize,
    end: usize,
}

impl LotMap {
    fn new(window: usize, s: FullShape) -> Self {
        let (width, rows) = (s.n_q * s.head, s.raw_rows());
        // Lô rộng cần nhiều khối mỗi lượt để đủ việc cho mọi SM.
        let tile = if s.fixed() { window / 2 } else { window };
        let tile = tile.clamp(64, if s.fixed() { 256 } else { 512 });
        let tile = tile.next_multiple_of(64);
        let kind = proj_kind(s);
        let cols = s.cols();
        let out_w = kind.bytes(rows, cols);
        let raw = out_w + kind.bytes(s.hidden, width);
        let q = raw + tile * rows * 4;
        let att = q + tile * width * 4;
        let tmp = att + tile * width * 4;
        // Đầu vào của một tile, hoặc một mẻ trọng số lúc giải.
        let mut work = kind.bytes(tile, width.max(cols));
        work = work.max(kind.load_tmp(rows, s.hidden));
        work = work.max(kind.load_tmp(s.hidden, width));
        if s.sinks {
            work = work.max(width * s.hidden * 2);
        }
        let wide = tmp + work;
        let table = wide + if s.sinks { tile * cols * 4 } else { 0 };
        let part = table + tile * s.head * 4;
        // Tile lẻ cuối có thể ít token nên chia nhiều khối, nhưng không quá phần của `split` token.
        let split = if s.wide(tile) { WIDE_MIN } else { tile };
        let end = part + full_part_len(s, split, 1) * 4;
        Self {
            tile,
            out_w,
            raw,
            wide,
            q,
            att,
            tmp,
            table,
            part,
            end,
        }
    }
}

/// Số byte vùng tạm của `full_lot`.
pub(super) fn full_lot_bytes(window: usize, shape: FullShape) -> usize {
    LotMap::new(window, shape).end
}

impl FullShape {
    /// Hàng q, k, v ghép liền sau phép chiếu (f32).
    fn raw_rows(self) -> usize {
        (self.n_q + 2 * self.n_kv) * self.head
    }

    /// Số cột của trọng số q, k, v sau khi đệm: phép nhân theo khối cần bội của 256.
    fn cols(self) -> usize {
        self.hidden.next_multiple_of(256)
    }

    /// Cửa sổ dưới dạng tham số kernel.
    fn seen(self) -> u32 {
        match self.window {
            0 => u32::MAX,
            n => n as u32,
        }
    }

    /// Số token một khối giữ: 32 hàng q chia theo số head mỗi nhóm.
    fn tile(self) -> usize {
        TILE * (GROUP_MAX / (self.n_q / self.n_kv))
    }

    /// `tokens` token đi `wide_part`, không cần vùng tạm của các phần.
    fn wide(self, tokens: usize) -> bool {
        !self.fixed() && tokens >= WIDE_MIN
    }

    /// `full_*` đóng sẵn hình dạng này.
    pub(super) fn fixed(self) -> bool {
        (self.n_q, self.n_kv, self.head) == (FIXED.0, FIXED.1, 128) && !self.pairs && !self.bias
    }

    /// `[prep, part, merge, wide]` nhận số head qua tham số.
    fn kernels(self) -> [usize; 4] {
        if self.head == 64 {
            [K_SPAN64_PREP, K_SPAN64_PART, K_SPAN64_MERGE, K_WIDE64_PART]
        } else {
            [K_SPAN_PREP, K_SPAN_PART, K_SPAN_MERGE, K_WIDE_PART]
        }
    }
}

/// Con trỏ của một lần `full_prep`.
pub(crate) struct FullPrep {
    pub shape: FullShape,
    /// Hàng q, k, v thô của token đầu. Hàng của token kế cách `raw_rows` f32.
    pub raw: [u64; 3],
    /// Trọng số norm q, k, hoặc `[bias, 0]` khi `shape.bias`; 0 khi model không có.
    pub norms: [u64; 2],
    /// `(sin, cos)` của `head / 2` cặp mỗi token.
    pub table: u64,
    pub q: u64,
    /// Hàng K, V của token đầu trong cache.
    pub new: [u64; 2],
    pub tokens: usize,
    pub eps: f32,
    /// Vùng ghim trong RAM nhận thêm bản sao hàng K rồi hàng V của token duy nhất, do chính kernel ghi; 0 là
    /// không. `full_*` không có tham số này.
    pub host: u64,
}

/// Con trỏ của một lần `full_core`.
pub(crate) struct FullCore {
    pub shape: FullShape,
    /// q đã chuẩn hoá và xoay, `[token, n_q, head]`.
    pub q: u64,
    /// Vùng K, V của lớp từ vị trí 0. Đã cấp tròn 16 vị trí.
    pub k: u64,
    pub v: u64,
    /// Vùng tạm `full_part_len`.
    pub part: u64,
    /// Đầu ra `[token, n_q, head]`.
    pub out: u64,
    /// Số vị trí trước token đầu.
    pub base: usize,
    pub tokens: usize,
    pub splits: usize,
    /// Sink của từng head, 0 khi model không có.
    pub sinks: u64,
}

pub(crate) trait AttnFullOps {
    /// Norm (nếu có) và RoPE cho q, k; ghi K/V mới vào cache.
    fn full_prep(&self, job: &FullPrep) -> Result<(), GpuError>;

    /// Token `t` nhìn các vị trí `0..=base + t`; K/V của mọi token trong lượt đã nằm trong cache.
    fn full_core(&self, job: &FullCore) -> Result<(), GpuError>;

    /// Attention của cả lô: chiếu, ghi K/V, lõi, chiếu ra `j.out`, và xếp lệnh đọc K/V mới về host.
    /// `mats` là q, k, v, output; `norms` là vector norm q, k trên card.
    fn full_lot(
        &mut self,
        plan: &DenseBatch,
        j: &super::super::FullAttention<'_>,
        mats: &[DevMat; 4],
        norms: [u64; 2],
    ) -> Result<(), GpuError>;
}

impl AttnFullOps for Device {
    fn full_prep(&self, job: &FullPrep) -> Result<(), GpuError> {
        let s = job.shape;
        let [mut raw, mut rk, mut rv] = job.raw;
        let [mut qn, mut kn] = job.norms;
        let [mut ko, mut vo] = job.new;
        let (mut tab, mut qo, mut eps) = (job.table, job.q, job.eps);
        let mut half = (s.head / 2) as u32;
        let (cols, rows) = ((s.n_q + s.n_kv) as u32, job.tokens as u32);
        if s.fixed() && qn != 0 && job.host == 0 {
            let mut args = args![raw, rk, rv, qn, kn, tab, half, qo, ko, vo, eps];
            return self.enqueue_2d(
                self.kernels[K_FULL_PREP],
                cols,
                rows,
                s.head as u32,
                &mut args,
            );
        }
        let (mut nq, mut nkv) = (s.n_q as u32, s.n_kv as u32);
        let mut norm = match (qn, s.bias) {
            (0, _) => 0u32,
            (_, false) => 1,
            (_, true) => 2,
        };
        let mut pairs = u32::from(s.pairs);
        let mut host = job.host;
        let mut args = args![
            raw, rk, rv, qn, kn, tab, half, qo, ko, vo, eps, nq, nkv, norm, pairs, host
        ];
        self.enqueue_2d(
            self.kernels[s.kernels()[0]],
            cols,
            rows,
            s.head as u32,
            &mut args,
        )
    }

    fn full_core(&self, job: &FullCore) -> Result<(), GpuError> {
        let (mut q, mut k, mut v, mut part, mut out) = (job.q, job.k, job.v, job.part, job.out);
        let mut base = job.base as u32;
        let mut count = job.tokens as u32;
        let [_, span_part, span_merge, wide] = job.shape.kernels();
        let (mut sinks, mut window) = (job.sinks, job.shape.seen());
        if job.shape.wide(job.tokens) {
            let (mut nq, mut nkv) = (job.shape.n_q as u32, job.shape.n_kv as u32);
            let per = WIDE_ROWS / (job.shape.n_q / job.shape.n_kv);
            return self.enqueue_2d(
                self.kernels[wide],
                nkv,
                job.tokens.div_ceil(per) as u32,
                WIDE_ROWS as u32,
                &mut args![q, k, v, out, base, count, nq, nkv, sinks, window],
            );
        }
        let mut splits = job.splits as u32;
        let mut parts = splits * WARPS as u32;
        let (mut nq, mut nkv) = (job.shape.n_q as u32, job.shape.n_kv as u32);
        let grid = (nkv * splits, job.tokens.div_ceil(job.shape.tile()) as u32);
        let threads = WARPS as u32 * WARP;
        // `span_*` thêm số head, cửa sổ và sink ở cuối danh sách tham số.
        let mut args = args![q, k, v, part, base, count, splits, nq, nkv, window];
        let mut last = args![part, out, parts, nq, sinks];
        let (lone, merge, a, m) = if job.shape.fixed() {
            (K_FULL_PART, K_FULL_MERGE, 7, 3)
        } else {
            (span_part, span_merge, 10, 5)
        };
        self.enqueue_2d(self.kernels[lone], grid.0, grid.1, threads, &mut args[..a])?;
        self.enqueue_2d(
            self.kernels[merge],
            nq,
            count,
            job.shape.head as u32,
            &mut last[..m],
        )
    }

    fn full_lot(
        &mut self,
        plan: &DenseBatch,
        j: &super::super::FullAttention<'_>,
        mats: &[DevMat; 4],
        norms: [u64; 2],
    ) -> Result<(), GpuError> {
        self.bind()?;
        // Bảng RoPE được chép không đợi từ `j.table`: khi lỗi giữa chừng, đợi stream trước khi trả.
        lot(self, plan, j, mats, norms).inspect_err(|_| {
            let _ = self.stream_sync();
        })
    }
}

fn lot(
    dev: &mut Device,
    plan: &DenseBatch,
    j: &super::super::FullAttention<'_>,
    mats: &[DevMat; 4],
    norms: [u64; 2],
) -> Result<(), GpuError> {
    let shape = j.shape;
    let (head, hidden, rows) = (shape.head, shape.hidden, shape.raw_rows());
    let width = shape.n_q * head;
    let raw_kv = (shape.n_kv * head * 4) as u64;
    // Cache trên card là FP16.
    let kv_row = raw_kv / 2;
    let (kv, cap, base) = dev.attn_kv[j.slot];
    let (k, v) = (kv, kv + cap as u64 * kv_row);
    if j.n == 0 || base + j.n > cap || j.table.len() != j.n * head {
        return Err(GpuError::msg(llmk_env::tr!(
            "attention cả prefix sai kích thước",
            "full-prefix attention has the wrong size"
        )));
    }
    let map = LotMap::new(plan.window, shape);
    if map.end > Device::dense_bytes(plan) {
        return Err(GpuError::msg(llmk_env::tr!(
            "attention cả prefix vượt vùng tạm",
            "full-prefix attention exceeds the temporary buffer"
        )));
    }
    let at = |off: usize| plan.ptr + off as u64;
    let (raw, tmp) = (at(map.raw), at(map.tmp));
    let kind = proj_kind(shape);
    if shape.sinks {
        load_padded(dev, &mats[..3], shape.cols(), plan.ptr, tmp)?;
    } else {
        dev.gemm_load(kind, &mats[..3], plan.ptr, tmp)?;
    }
    dev.gemm_load(kind, &mats[3..], at(map.out_w), tmp)?;
    for start in (0..j.n).step_by(map.tile) {
        let m = map.tile.min(j.n - start);
        let row = (start * hidden * 4) as u64;
        let table = &j.table[start * head..(start + m) * head];
        dev.htod_bytes(at(map.table), f32_bytes(table))?;
        let cols = shape.cols();
        let mut from = (j.x + row, hidden);
        if shape.sinks {
            dev.fp4_rows(from.0, 0, at(map.wide), (m, hidden, cols))?;
            from = (at(map.wide), cols);
        }
        dev.gemm(kind, from, plan.ptr, raw, tmp, (m, rows, cols))?;
        let rk = raw + (width * 4) as u64;
        let old = (base + start) as u64 * kv_row;
        dev.full_prep(&FullPrep {
            shape,
            raw: [raw, rk, rk + raw_kv],
            norms,
            table: at(map.table),
            q: at(map.q),
            new: [k + old, v + old],
            tokens: m,
            eps: j.eps,
            host: 0,
        })?;
        dev.full_core(&FullCore {
            shape,
            q: at(map.q),
            k,
            v,
            part: at(map.part),
            out: at(map.att),
            base: base + start,
            tokens: m,
            splits: full_splits(m, base + start + m),
            sinks: if shape.sinks { norms[1] } else { 0 },
        })?;
        let (att, wo) = (at(map.att), at(map.out_w));
        let to = j.out + row;
        if shape.sinks {
            // Chỗ của đầu vào đã đệm giờ rảnh. Bias đứng sau các sink.
            let bare = at(map.wide);
            dev.gemm(kind, (att, width), wo, bare, tmp, (m, hidden, width))?;
            dev.memset_zero(to, m * hidden * 4)?;
            let bias = norms[1] + (shape.n_q * 4) as u64;
            dev.fp4_add((bare, bias), (0, 0, 1.0), to, (m, hidden))?;
        } else {
            dev.gemm(kind, (att, width), wo, to, tmp, (m, hidden, width))?;
        }
    }
    let new = [k, v].map(|p| p + base as u64 * kv_row);
    let form = if shape.fixed() || shape.sinks {
        KvForm::Half
    } else {
        KvForm::Side
    };
    dev.kv_back_start(new, j.n * kv_row as usize, form)?;
    dev.attn_kv[j.slot].2 = base + j.n;
    Ok(())
}

/// Giải `mats` ra FP16, mỗi hàng đệm 0 tới `cols` cột, nối liền nhau ở `dst`. `tmp` đủ một ma trận chưa đệm.
fn load_padded(
    dev: &Device,
    mats: &[DevMat],
    cols: usize,
    dst: u64,
    tmp: u64,
) -> Result<(), GpuError> {
    let mut at = dst;
    for mat in mats {
        dev.expand_dense(*mat, tmp)?;
        // Hai giá trị FP16 đi như một f32: kernel chỉ chép.
        dev.fp4_rows(tmp, 0, at, (mat.rows, mat.cols / 2, cols / 2))?;
        at += (mat.rows * cols * 2) as u64;
    }
    Ok(())
}
