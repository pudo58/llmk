//! Chọn khối cho cả lô với card chấm điểm. Kết quả trùng với `Index8::pick_rows`: điểm là số nguyên nên hai bên
//! tính ra như nhau, và CPU vẫn là bên chọn trong số khối đạt ngưỡng.

use llmk_consts::decoder::exp::long::{CARD_ROWS, LANE, SLACK};
use llmk_consts::decoder::gpu::drv::long::{SCAN_PART, SCAN_TILE};

use super::index::{Hits, Query};
use super::*;
use crate::gpu::{KeyLanes, ScanBox, ScanRow};

/// Query của một phần, cùng số khối thuộc về nó.
type Part = Vec<(Query, usize)>;

impl Index8 {
    /// Như `pick_rows`, giao từng đoạn hàng cho `done(hàng đầu, khối của từng hàng)` ngay khi chọn xong để bên
    /// gọi xếp việc cho card trong lúc chọn đoạn kế. `query(i, chỗ ghi)` tính query đã chuẩn hoá của hàng `i`.
    /// `false`: card không nhận, chưa làm gì.
    pub(crate) fn pick_on_card<E: From<llmk_cpu::GemvError>>(
        &self,
        query: &(dyn Fn(usize, &mut [f32]) + Sync),
        blocks: &[usize],
        keep: usize,
        mut done: impl FnMut(usize, Vec<Vec<u32>>) -> Result<(), E>,
    ) -> Result<bool, E> {
        // Ít khối thì ngưỡng đoán không loại được gì.
        let few = blocks.first().is_none_or(|&b| b < 2 * SLACK * keep);
        if few || blocks.len() < CARD_ROWS {
            return Ok(false);
        }
        let keys = KeyLanes {
            count: blocks[blocks.len() - 1].div_ceil(LANE),
            lane: &|at| self.lane(at),
        };
        if !crate::gpu::scan_start(keys)? {
            return Ok(false);
        }
        let parts = blocks.len().div_ceil(SCAN_PART);
        let send = |part: usize| -> Result<Part, E> {
            let rows = part * SCAN_PART..((part + 1) * SCAN_PART).min(blocks.len());
            let made: Vec<_> = rows.clone().map(|_| std::sync::OnceLock::new()).collect();
            llmk_cpu::parallel_for(rows.len(), &|from, to| {
                for (i, made) in made.iter().enumerate().take(to).skip(from) {
                    let at = rows.start + i;
                    let mut row = [0f32; 512];
                    query(at, &mut row);
                    let q = Query::new(&row);
                    let least = self.guess(&q, blocks[at], keep);
                    let _ = made.set((q, least));
                }
            });
            let made = made.into_iter().filter_map(|row| row.into_inner());
            let (mut rows_out, mut part_out) = (Vec::with_capacity(rows.len()), Part::new());
            for ((q, least), &blocks) in made.zip(&blocks[rows]) {
                rows_out.push(ScanRow {
                    packed: q.packed,
                    bias: q.bias,
                    least,
                    blocks: blocks as u32,
                });
                part_out.push((q, blocks));
            }
            crate::gpu::scan_part(part, &rows_out)?;
            Ok(part_out)
        };
        let mut next = Some(send(0)?);
        for part in 0..parts {
            let now = next.take().unwrap_or_default();
            // Card chấm phần kế trong lúc CPU chọn phần này.
            if part + 1 < parts {
                next = Some(send(part + 1)?);
            }
            let got = crate::gpu::scan_wait(part)?;
            done(part * SCAN_PART, self.choose(&now, got, keep))?;
        }
        Ok(true)
    }

    /// Chọn `keep` khối cho từng query của một phần từ các khối card trả về.
    fn choose(&self, part: &Part, got: ScanBox, keep: usize) -> Vec<Vec<u32>> {
        let out: Vec<_> = part.iter().map(|_| std::sync::OnceLock::new()).collect();
        llmk_cpu::parallel_for(part.len().div_ceil(SCAN_TILE), &|from, to| {
            for tile in from..to {
                let rows = tile * SCAN_TILE..((tile + 1) * SCAN_TILE).min(part.len());
                let mut hits = vec![Hits::with_capacity(4 * SLACK * keep); rows.len()];
                // Danh sách tràn thì để trống: `settle` chấm lại cả hàng trên CPU.
                for hit in got.tile(tile).unwrap_or_default() {
                    hits[(hit.tag >> 24) as usize].push((hit.score, hit.tag & 0xFF_FFFF));
                }
                for ((i, (q, blocks)), hits) in rows.clone().zip(&part[rows]).zip(hits) {
                    let _ = out[i].set(self.settle(q, *blocks, keep, hits));
                }
            }
        });
        out.into_iter()
            .map(|row| row.into_inner().unwrap_or_default())
            .collect()
    }
}
