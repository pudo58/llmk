//! Prefill: W[N,K] và X[M,K] f16, tích lũy và đầu ra f32.
use super::super::DenseBatch;
use super::*;

macro_rules! args {
    ($($p:ident),+ $(,)?) => { [$(std::ptr::addr_of_mut!($p).cast::<c_void>()),+] };
}

impl Device {
    pub(super) fn expand_dense(&self, mat: DevMat, dst: u64) -> Result<(), GpuError> {
        let kind = match mat.kind {
            DevKind::Q4 => 0,
            DevKind::Q6 => 1,
            _ => return Err(GpuError::msg("dense cần Q4_K/Q6_K")),
        };
        self.launch_dequant(mat.ptr, dst, (mat.rows * mat.cols / 256) as u32, kind)
    }

    /// x16 chứa đủ hàng đệm tới bội 64. K chia hết 256, N chia hết 256.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dense(
        &self,
        mut x: u64,
        stride: usize,
        mut w: u64,
        mut y: u64,
        mut x16: u64,
        rows: usize,
        cols: usize,
        width: usize,
        wide: bool,
    ) -> Result<(), GpuError> {
        let (tile_m, tile_n, kernel) = if wide {
            (16, 256, K_DENSE_WIDE)
        } else {
            (64, 64, K_DENSE)
        };
        if rows == 0
            || rows > 32768
            || stride < width
            || !stride.is_multiple_of(2)
            || !width.is_multiple_of(256)
            || !cols.is_multiple_of(tile_n)
        {
            return Err(GpuError::msg("dense lệch kích thước"));
        }
        let mut m = rows as u32;
        let mut n = cols as u32;
        let mut k = width as u32;
        let mut s = stride as u32;
        self.enqueue_2d(
            self.kernels[K_CAST_ROWS],
            k / 256,
            rows.next_multiple_of(tile_m) as u32,
            128,
            &mut args![x, x16, m, k, s],
        )?;
        self.enqueue_2d(
            self.kernels[kernel],
            rows.div_ceil(tile_m) as u32,
            n / tile_n as u32,
            128,
            &mut args![x16, w, y, m, n, k],
        )
    }
}

const QKVZ_W: usize = 12288 * 2048 * 2;
const PROJ_W: usize = 2048 * 4096 * 2;
impl Device {
    pub(crate) fn dense_bytes(plan: &DenseBatch) -> usize {
        QKVZ_W + PROJ_W + plan.window * (12288 * 4 + 4096 * 2 + 4096 * 4 + 8192 * 4)
    }

    pub(crate) fn dense_ba(
        &mut self,
        beta: DevMat,
        x: u64,
        ba: u64,
        n: usize,
        host: &mut [f32],
        stage: u8,
    ) -> Result<(), GpuError> {
        self.bind()?;
        if stage >= 3 {
            self.launch_q2_multi(beta, x, ba, n)?;
        } else {
            for t in 0..n as u64 {
                self.launch_kind(beta, x + t * 8192, ba + t * 256)?;
            }
        }
        self.read_f32(ba, host)
    }

    /// Chỉ chia activation theo cửa sổ. Giải lượng tử hai ma trận một lần mỗi lớp.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dense_delta(
        &mut self,
        plan: &DenseBatch,
        [qkv, proj]: [DevMat; 2],
        x: u64,
        ba: u64,
        gb: &[f32],
        conv: u64,
        hist: u64,
        state: u64,
        norm: u64,
        eps: f32,
        out: u64,
    ) -> Result<(), GpuError> {
        let n = gb.len() / 64;
        let cap = plan.window as u64;
        let wi = plan.ptr;
        let wo = wi + QKVZ_W as u64;
        let raw = wo + PROJ_W as u64;
        let tmp = raw + cap * 12288 * 4;
        let r = tmp + cap * 4096 * 2;
        self.htod_bytes(ba, f32_bytes(gb))?;
        // Giữ gb tới khi DMA hoàn tất, kể cả khi launch sau đó lỗi.
        let run = (|| {
            self.expand_dense(qkv, wi)?;
            if plan.stage >= 2 {
                self.expand_dense(proj, wo)?;
            }
            for t0 in (0..n).step_by(plan.window) {
                let m = (n - t0).min(plan.window);
                let x0 = x + t0 as u64 * 8192;
                let y0 = out + t0 as u64 * 8192;
                self.dense(x0, 2048, wi, raw, tmp, m, 12288, 2048, plan.wide)?;
                self.delta_window(
                    plan.stage,
                    m,
                    raw,
                    ba + t0 as u64 * 256,
                    conv,
                    hist,
                    state,
                    norm,
                    eps,
                    r,
                )?;
                if plan.stage == 1 {
                    for t in 0..m as u64 {
                        self.launch_kind(proj, r + t * 16384, y0 + t * 8192)?;
                    }
                }
                if plan.stage >= 2 {
                    self.dense(r, 4096, wo, y0, tmp, m, 2048, 4096, plan.wide)?;
                }
            }
            Ok(())
        })();
        run.and(self.stream_sync())
    }

    /// r chứa [M,4096] đầu ra và [M,8192] tạm cho QK/V.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn delta_window(
        &self,
        stage: u8,
        m: usize,
        mut raw: u64,
        ba: u64,
        mut conv: u64,
        mut hist: u64,
        mut state: u64,
        mut norm: u64,
        mut eps: f32,
        mut r: u64,
    ) -> Result<(), GpuError> {
        let mut count = m as u32;
        let mut qk = r + m as u64 * 4096 * 4;
        let mut v = qk + m as u64 * 4096 * 4;
        let mut g0 = ba;
        if stage >= 3 {
            self.enqueue_2d(
                self.kernels[K_CONV_ROWS],
                64,
                count,
                128,
                &mut args![raw, hist, conv, qk, count],
            )?;
            self.enqueue(
                self.kernels[K_CONV_COMMIT],
                64,
                128,
                &mut args![raw, hist, count],
            )?;
            self.launch_l2(qk, m * 32, eps)?;
        }
        if stage >= 4 {
            self.enqueue(
                self.kernels[K_RECUR],
                1024,
                128,
                &mut args![state, qk, v, g0, r, count],
            )?;
            let mut z = raw + 32768;
            self.enqueue_2d(
                self.kernels[K_RMS_GATE],
                32,
                count,
                128,
                &mut args![r, z, norm, eps],
            )?;
        } else {
            for t in 0..m as u64 {
                let row = raw + t * 12288 * 4;
                let g = g0 + t * 256;
                let o = r + t * 4096 * 4;
                let (q, vt) = if stage >= 3 {
                    (qk + t * 16384, v + t * 16384)
                } else {
                    self.launch_dwconv(row, hist, conv, row, 8192, 4)?;
                    self.launch_silu(row, 8192)?;
                    self.launch_l2(row, 32, eps)?;
                    (row, row + 16384)
                };
                self.gdn_prepared(
                    state,
                    q,
                    q + 8192,
                    vt,
                    row + 32768,
                    g,
                    g + 128,
                    norm,
                    16,
                    32,
                    128,
                    eps,
                    o,
                )?;
            }
        }

        Ok(())
    }
}

impl Device {
    /// D1/D3. Từng hàng chỉ đọc prefix đến chính token đó dù KV đã ghi cả cửa sổ.
    pub(crate) fn attention_dense(
        &mut self,
        plan: &DenseBatch,
        j: &mut super::super::DenseAttention<'_>,
        mats: &[DevMat],
        qn: u64,
        kn: u64,
    ) -> Result<(), GpuError> {
        self.bind()?;
        // RoPE dùng bản sao async từ j.table. Khi lỗi giữa hai lần đọc,
        // đợi stream trước khi trả quyền sở hữu bảng về cho caller.
        self.attention_dense_inner(plan, j, mats, qn, kn)
            .inspect_err(|_| {
                let _ = self.stream_sync();
            })
    }

    fn attention_dense_inner(
        &mut self,
        plan: &DenseBatch,
        j: &mut super::super::DenseAttention<'_>,
        mats: &[DevMat],
        mut qn: u64,
        mut kn: u64,
    ) -> Result<(), GpuError> {
        let (k, cap, base) = self.attn_kv[j.slot];
        let v = k + cap as u64 * 2048;
        let n = j.selected.len();
        if n == 0
            || base + n > cap
            || j.new_k.len() != n * 512
            || j.new_v.len() != n * 512
            || j.table.len() > n * 256
            || !j.table.len().is_multiple_of(2 * n)
        {
            return Err(GpuError::msg("attention batch sai kích thước"));
        }
        let width = j.table.len() / n;
        let mut half = (width / 2) as u32;
        let mut eps = j.eps;
        let mut nq = 16u32;
        let wi = plan.ptr;
        let wo = wi + 36 * 1024 * 1024;
        // Giới hạn vùng partial split-K. Cửa sổ 64 vẫn đủ khi arena đã thu nhỏ.
        let tile = (plan.window / 2).clamp(64, 256).next_multiple_of(64);
        let mut raw = wo + PROJ_W as u64;
        let mut rk = raw + 8192 * 4;
        let mut rv = rk + 512 * 4;
        let mut qo = raw + tile as u64 * 36864;
        let att = qo + tile as u64 * 16384;
        let tmp = att + tile as u64 * 16384;
        let parts = tmp + tile as u64 * 8192;
        let mut tab = parts + tile as u64 * 133120;
        let sel = tab + tile as u64 * 1024;
        let end = wi + Self::dense_bytes(plan) as u64;
        let mut dst = wi;
        for &mat in &mats[..3] {
            self.expand_dense(mat, dst)?;
            dst += (mat.rows * mat.cols * 2) as u64;
        }
        self.expand_dense(mats[3], wo)?;
        let mut meta = Vec::<f32>::new();
        for start in (0..n).step_by(tile) {
            let m = tile.min(n - start);
            let count = m as u32;
            let mut ko = k + (base + start) as u64 * 2048;
            let mut vo = v + (base + start) as u64 * 2048;
            attention_metadata(&mut meta, base + start, &j.selected[start..start + m])?;
            if sel + meta.len() as u64 * 4 > end {
                return Err(GpuError::msg("attention vượt workspace"));
            }
            self.upload_staged(sel, f32_bytes(&meta))?;
            if width != 0 {
                self.htod_bytes(tab, f32_bytes(&j.table[start * width..(start + m) * width]))?;
            }
            self.dense(
                j.x + start as u64 * 8192,
                2048,
                wi,
                raw,
                tmp,
                m,
                9216,
                2048,
                plan.wide,
            )?;
            self.enqueue_2d(
                self.kernels[K_PREP_ROWS],
                18,
                count,
                256,
                &mut args![raw, rk, rv, qn, kn, tab, half, qo, ko, vo, eps, nq],
            )?;
            self.attention_core_rows(count, qo, k, v, parts, sel, raw, att)?;
            self.dense(
                att,
                4096,
                wo,
                j.out + start as u64 * 8192,
                tmp,
                m,
                2048,
                4096,
                plan.wide,
            )?;
        }
        self.read_f32(k + base as u64 * 2048, j.new_k)?;
        self.read_f32(v + base as u64 * 2048, j.new_v)?;
        self.attn_kv[j.slot].2 = base + n;
        Ok(())
    }
}

impl Device {
    /// E: shared expert [2048,512], cùng gate/up với B, mọi token theo thứ tự.
    pub(super) fn dense_shared(
        &self,
        mut x: u64,
        mut y: u64,
        mut wg: u64,
        rows: usize,
    ) -> Result<(), GpuError> {
        let mut wu = wg + 2048 * 512 * 2;
        let mut wd = wu + 2048 * 512 * 2;
        let mut xh = wd + 2048 * 512 * 2;
        let padded = rows.next_multiple_of(16) as u32;
        let mut h = xh + padded as u64 * 2048 * 2;
        let mut m = rows as u32;
        let mut k = 2048u32;
        let mut s = k;
        let mut f = 512u32;
        self.enqueue_2d(
            self.kernels[K_CAST_ROWS],
            8,
            padded,
            128,
            &mut args![x, xh, m, k, s],
        )?;
        self.enqueue_2d(
            self.kernels[K_MMA_GU],
            4,
            padded / 16,
            128,
            &mut args![xh, wg, wu, h, k, f],
        )?;
        self.enqueue_2d(
            self.kernels[K_DENSE_WIDE],
            padded / 16,
            8,
            128,
            &mut args![h, wd, y, m, k, f],
        )
    }
}

// Mỗi hàng ghi số vị trí, số phần, độ dài phần và offset theo đơn vị u32.
pub(super) fn attention_metadata(
    meta: &mut Vec<f32>,
    base: usize,
    selected: &[Vec<u32>],
) -> Result<(), GpuError> {
    let m = selected.len();
    meta.clear();
    meta.resize(4 * m, 0.);
    for (i, positions) in selected.iter().enumerate() {
        let pos = base + i + 1;
        let (len, off) = if positions.is_empty() {
            (pos, 0)
        } else {
            let off = meta.len();
            if positions.iter().any(|&p| p as usize >= pos) {
                return Err(GpuError::msg("indexer vượt prefix"));
            }
            meta.extend(positions.iter().copied().map(f32::from_bits));
            (positions.len(), off)
        };
        let splits = len.div_ceil(64).clamp(1, 8);
        if len > 8 * 2048 {
            return Err(GpuError::msg("split-K quá dài"));
        }
        let header = [len, splits, len.div_ceil(splits), off].map(|v| f32::from_bits(v as u32));
        meta[4 * i..4 * i + 4].copy_from_slice(&header);
    }

    Ok(())
}

impl Device {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_core_rows(
        &self,
        count: u32,
        mut qo: u64,
        mut k: u64,
        mut v: u64,
        mut parts: u64,
        mut sel: u64,
        mut raw: u64,
        mut att: u64,
    ) -> Result<(), GpuError> {
        self.enqueue_2d(
            self.kernels[K_PART_ROWS],
            128,
            count,
            256,
            &mut args![qo, k, v, parts, sel],
        )?;
        self.enqueue_2d(
            self.kernels[K_MERGE_ROWS],
            16,
            count,
            256,
            &mut args![parts, raw, att, sel],
        )?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_prefix_rejects_future_indices() {
        let mut meta = Vec::new();
        assert!(attention_metadata(&mut meta, 2048, &[vec![2049]]).is_err());
        attention_metadata(&mut meta, 2048, &[vec![0, 2048], vec![0, 2049]]).unwrap();
        assert_eq!(meta[3].to_bits(), 8);
        assert_eq!(meta[7].to_bits(), 10);
    }

    #[test]
    fn split_attention_matches_prefix_and_sparse_means() {
        let Some(mut dev) = super::super::tests::open_or_skip() else {
            return;
        };
        // Q,K,gate=0 nên softmax đều, gain 1/2. Kiểm tra cả hai nhóm head
        // và các vị trí tương lai đã ghi vào KV nhưng chưa được phép đọc.
        let n = 5;
        let base = 2046;
        let sel_rows = [
            vec![],
            vec![],
            vec![1, 1024, 2048],
            (0..1950).step_by(3).collect(),
            vec![2050],
        ];
        let mut meta = Vec::new();
        attention_metadata(&mut meta, base, &sel_rows).unwrap();
        let sizes = [
            n * 4096,
            2052 * 512,
            2052 * 512,
            n * 16 * 8 * 260,
            meta.len(),
            n * 9216,
            n * 4096,
        ];
        let ptrs = sizes.map(|s| dev.alloc(s * 4).unwrap());
        for (p, s) in ptrs.into_iter().zip(sizes) {
            dev.zero_dev(p, s * 4).unwrap();
        }
        let [q, k, v, parts, sel, raw, att] = ptrs;
        let vals: Vec<f32> = (0..2052 * 512)
            .map(|i| (i / 512 + (i % 512) / 256 * 1024) as f32)
            .collect();
        dev.upload(v, f32_bytes(&vals)).unwrap();
        dev.upload(sel, f32_bytes(&meta)).unwrap();
        dev.attention_core_rows(n as u32, q, k, v, parts, sel, raw, att)
            .unwrap();
        let mut got = vec![0.; n * 4096];
        dev.finish_into(att, &mut got).unwrap();
        for (t, row) in got.as_chunks::<4096>().0.iter().enumerate() {
            let s = &sel_rows[t];
            let (sum, len) = if s.is_empty() {
                let len = base + t + 1;
                ((len - 1) * len / 2, len)
            } else {
                (s.iter().sum::<u32>() as usize, s.len())
            };
            // Cộng offset của cả head trước khi chia như PV, chỉ làm tròn một lần.
            for (i, &f) in row.iter().enumerate() {
                let total = sum + len * 1024 * (i / 2048);
                assert_eq!(f, total as f32 / len as f32 * 0.5, "row {t} channel {i}");
            }
        }
        for p in ptrs {
            dev.free_ptr(p);
        }
    }
}
