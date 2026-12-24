//! Khoá khối của indexer ở 8 bit, và chọn các khối điểm cao nhất.
//!
//! Điểm của khối là tổng qua bốn head của `max(0, query · khoá)`. Với 400.000 token mỗi query phải chấm
//! 100.000 khối, nên khoá xếp sẵn cho lệnh nhân 8 bit: mỗi nhóm 8 khoá, bốn chiều liền nhau của từng khoá.

use llmk_consts::decoder::exp::long::{LANE, LANE_BYTES, PROBE, SAMPLE, SLACK, TILE, TOGETHER};

use super::Rows;

#[derive(Clone, Default)]
pub(crate) struct Index8 {
    /// Khoá cộng 128, để dùng lệnh nhân không dấu với có dấu.
    pub(super) keys: Rows<u8, LANE_BYTES>,
    pub(super) scale: Rows<f32, LANE>,
    count: usize,
}

/// Query ở 8 bit, bốn chiều liền nhau gộp thành một số.
pub(super) struct Query {
    pub(super) packed: [[i32; 32]; 4],
    /// 128 lần tổng query mỗi head: phần dư do khoá đã cộng 128.
    pub(super) bias: [i32; 4],
}

impl Query {
    pub(super) fn new(q: &[f32]) -> Self {
        let top = q.iter().fold(0f32, |m, v| m.max(v.abs()));
        let inv = if top > 0.0 { 127.0 / top } else { 0.0 };
        let mut out = Self {
            packed: [[0; 32]; 4],
            bias: [0; 4],
        };
        for (h, head) in q.as_chunks::<128>().0.iter().take(4).enumerate() {
            for (g, dims) in head.as_chunks::<4>().0.iter().enumerate() {
                let bytes = dims.map(|v| (v * inv).round_ties_even() as i8);
                out.bias[h] += 128 * bytes.iter().map(|&b| i32::from(b)).sum::<i32>();
                out.packed[h][g] = i32::from_le_bytes(bytes.map(|b| b as u8));
            }
        }
        out
    }
}

/// Các khối đạt ngưỡng: (điểm, số thứ tự).
pub(super) type Hits = Vec<(f32, u32)>;

impl Index8 {
    pub(crate) fn len(&self) -> usize {
        self.count
    }

    /// Dài thêm tới `count` khoá có nội dung bất kỳ.
    pub(super) fn grow(&mut self, count: usize) {
        self.keys.grow(count.div_ceil(LANE));
        self.scale.grow(count.div_ceil(LANE));
        self.count = self.count.max(count);
    }

    pub(crate) fn bytes(&self) -> usize {
        self.keys.bytes() + self.scale.bytes()
    }

    /// Khoá và hệ số của nhóm `at`.
    pub(super) fn lane(&self, at: usize) -> (&[u8], &[f32]) {
        (self.keys.row(at), self.scale.row(at))
    }

    pub(crate) fn truncate(&mut self, count: usize) {
        self.count = self.count.min(count);
        self.keys.truncate(self.count.div_ceil(LANE));
        self.scale.truncate(self.count.div_ceil(LANE));
    }

    /// Thêm một khoá đã chuẩn hoá.
    pub(crate) fn push(&mut self, key: &[f32]) {
        let (lane, at) = (self.count / LANE, self.count % LANE);
        if at == 0 {
            self.keys.grow(lane + 1);
            self.scale.grow(lane + 1);
        }
        let top = key.iter().fold(0f32, |m, v| m.max(v.abs()));
        let inv = if top > 0.0 { 127.0 / top } else { 0.0 };
        let row = self.keys.row_mut(lane);
        for (g, dims) in key.as_chunks::<4>().0.iter().enumerate() {
            for (d, v) in dims.iter().enumerate() {
                let byte = (v * inv).round_ties_even() as i32 + 128;
                row[g * 32 + at * 4 + d] = byte as u8;
            }
        }
        self.scale.row_mut(lane)[at] = top / 127.0;
        self.count += 1;
    }

    /// Chấm các nhóm `lanes` trong `blocks` khối đầu, thêm những khối đạt `least` vào `out`.
    fn scan(
        &self,
        q: &Query,
        lanes: std::ops::Range<usize>,
        blocks: usize,
        least: f32,
        out: &mut Hits,
    ) {
        for lane in lanes {
            let (keys, scale) = (self.keys.row(lane), self.scale.row(lane));
            let from = out.len();
            #[cfg(target_arch = "x86_64")]
            let done = if vnni() {
                // SAFETY: vừa kiểm CPU có AVX2 và AVX-VNNI; `row` trả đủ 1.024 byte và 8 số.
                unsafe { score_vnni(keys, scale, q, least, (lane * LANE) as u32, out) };
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done = false;
            if !done {
                score_plain(keys, scale, q, least, (lane * LANE) as u32, out);
            }
            // Nhóm cuối có thể chứa khối chưa có ở vị trí này.
            if (lane + 1) * LANE > blocks {
                let keep = out[from..]
                    .iter()
                    .filter(|hit| (hit.1 as usize) < blocks)
                    .count();
                out.truncate(from + keep);
            }
        }
    }

    /// Ngưỡng mà chừng `SLACK * keep` khối đạt được, đoán từ một phần các nhóm.
    pub(super) fn guess(&self, q: &Query, blocks: usize, keep: usize) -> f32 {
        let lanes = blocks / LANE;
        if lanes < 4 * SAMPLE || blocks < 2 * SLACK * keep {
            return f32::MIN;
        }
        let mut hits = Vec::with_capacity(blocks / SAMPLE + LANE);
        for lane in (0..lanes).step_by(SAMPLE.max(lanes / PROBE)) {
            self.scan(q, lane..lane + 1, blocks, f32::MIN, &mut hits);
        }
        let rank = hits.len() * SLACK * keep / blocks;
        let (_, at, _) = hits.select_nth_unstable_by(rank, |a, b| b.0.total_cmp(&a.0));
        at.0
    }

    /// `keep` khối điểm cao nhất trong `blocks` khối đầu, số thứ tự tăng dần. Bằng điểm thì khối đứng trước
    /// được chọn.
    pub(crate) fn pick(&self, q: &[f32], blocks: usize, keep: usize) -> Vec<u32> {
        let q = Query::new(q);
        let least = self.guess(&q, blocks, keep);
        let parts = blocks.div_ceil(LANE).div_ceil(TILE);
        let slots: Vec<_> = (0..parts).map(|_| std::sync::OnceLock::new()).collect();
        let run = |least: f32| {
            llmk_cpu::parallel_for(parts, &|start, end| {
                for (part, slot) in slots.iter().enumerate().take(end).skip(start) {
                    let lanes = part * TILE..((part + 1) * TILE).min(blocks.div_ceil(LANE));
                    let mut hits = Hits::new();
                    self.scan(&q, lanes, blocks, least, &mut hits);
                    let _ = slot.set(hits);
                }
            });
        };
        run(least);
        let hits: Hits = slots
            .into_iter()
            .filter_map(|s| s.into_inner())
            .flatten()
            .collect();
        self.settle(&q, blocks, keep, hits)
    }

    /// Như `pick` cho nhiều hàng liền nhau; `blocks[i]` khối đầu thuộc về hàng `i`.
    pub(crate) fn pick_rows(
        &self,
        queries: &[f32],
        blocks: &[usize],
        keep: usize,
    ) -> Vec<Vec<u32>> {
        let n = blocks.len();
        let out: Vec<_> = (0..n).map(|_| std::sync::OnceLock::new()).collect();
        llmk_cpu::parallel_for(n.div_ceil(TOGETHER), &|start, end| {
            for group in start..end {
                let rows = group * TOGETHER..((group + 1) * TOGETHER).min(n);
                let q: Vec<_> = rows
                    .clone()
                    .map(|i| Query::new(&queries[i * 512..(i + 1) * 512]))
                    .collect();
                let least: Vec<_> = rows
                    .clone()
                    .zip(&q)
                    .map(|(i, q)| self.guess(q, blocks[i], keep))
                    .collect();
                let mut hits = vec![Hits::with_capacity(4 * SLACK * keep); q.len()];
                let most = blocks[rows.end - 1].div_ceil(LANE);
                for tile in (0..most).step_by(TILE) {
                    for (r, i) in rows.clone().enumerate() {
                        let end = (tile + TILE).min(blocks[i].div_ceil(LANE));
                        if tile < end {
                            self.scan(&q[r], tile..end, blocks[i], least[r], &mut hits[r]);
                        }
                    }
                }
                for ((i, q), hits) in rows.zip(&q).zip(hits) {
                    let _ = out[i].set(self.settle(q, blocks[i], keep, hits));
                }
            }
        });
        out.into_iter()
            .map(|row| row.into_inner().unwrap_or_default())
            .collect()
    }

    /// Giữ `keep` khối đứng đầu. Ngưỡng đoán cao quá thì chấm lại hết.
    pub(super) fn settle(&self, q: &Query, blocks: usize, keep: usize, mut hits: Hits) -> Vec<u32> {
        if hits.len() < keep.min(blocks) {
            hits.clear();
            self.scan(q, 0..blocks.div_ceil(LANE), blocks, f32::MIN, &mut hits);
        }
        if keep < hits.len() {
            hits.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            hits.truncate(keep);
        }
        let mut picked: Vec<u32> = hits.into_iter().map(|hit| hit.1).collect();
        picked.sort_unstable();
        picked
    }
}

#[cfg(target_arch = "x86_64")]
fn vnni() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("avxvnni")
}

fn score_plain(keys: &[u8], scale: &[f32], q: &Query, least: f32, first: u32, out: &mut Hits) {
    let mut total = [0i32; LANE];
    for (packed, bias) in q.packed.iter().zip(q.bias) {
        let mut sums = [-bias; LANE];
        for (group, q) in keys.as_chunks::<32>().0.iter().zip(packed) {
            let q = q.to_le_bytes().map(|b| i32::from(b as i8));
            for (sum, key) in sums.iter_mut().zip(group.as_chunks::<4>().0) {
                for (k, q) in key.iter().zip(q) {
                    *sum += i32::from(*k) * q;
                }
            }
        }
        for (total, sum) in total.iter_mut().zip(sums) {
            *total += sum.max(0);
        }
    }
    for (i, (total, scale)) in total.iter().zip(scale).enumerate() {
        let score = *total as f32 * scale;
        if score >= least {
            out.push((score, first + i as u32));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn score_vnni(
    keys: &[u8],
    scale: &[f32],
    q: &Query,
    least: f32,
    first: u32,
    out: &mut Hits,
) {
    use std::arch::x86_64::*;
    let mut sums = [_mm256_setzero_si256(); 4];
    for (g, group) in keys.as_chunks::<32>().0.iter().enumerate() {
        // SAFETY: `group` đủ 32 byte, `loadu` không đòi căn hàng.
        let k = unsafe { _mm256_loadu_si256(group.as_ptr().cast()) };
        for (sum, q) in sums.iter_mut().zip(&q.packed) {
            *sum = _mm256_dpbusd_avx_epi32(*sum, k, _mm256_set1_epi32(q[g]));
        }
    }
    let zero = _mm256_setzero_si256();
    let mut total = zero;
    for (sum, bias) in sums.into_iter().zip(q.bias) {
        let sum = _mm256_sub_epi32(sum, _mm256_set1_epi32(bias));
        total = _mm256_add_epi32(total, _mm256_max_epi32(sum, zero));
    }
    // SAFETY: `scale` có đúng 8 số.
    let scale = unsafe { _mm256_loadu_ps(scale.as_ptr()) };
    let score = _mm256_mul_ps(_mm256_cvtepi32_ps(total), scale);
    let mut hit = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(score, _mm256_set1_ps(least)));
    if hit == 0 {
        return;
    }
    let mut value = [0f32; LANE];
    // SAFETY: `value` có đúng 8 số.
    unsafe { _mm256_storeu_ps(value.as_mut_ptr(), score) };
    while hit != 0 {
        let i = hit.trailing_zeros();
        out.push((value[i as usize], first + i));
        hit &= hit - 1;
    }
}
