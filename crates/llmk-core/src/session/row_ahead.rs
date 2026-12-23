//! Đọc trước hàng bảng gather cho một lô prefill, chia thành vài đoạn token.
//!
//! Nhóm luồng riêng đọc mọi hàng thiếu của cả lô ngay từ đầu, đoạn trước xong trước, trong lúc luồng
//! chính tính lớp đầu. Lượt gom của từng đoạn vẫn đi qua `RowCache` như thường, chỉ lấy byte từ
//! đây thay vì đọc file, nên nội dung và thứ tự LRU của cache không đổi.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::*;
use crate::cache::{CacheError, Hush, RandomRead, RowKey};
use llmk_consts::engine::cache::ROW_AHEAD_CHUNK as CHUNK;

struct Shared {
    /// Offset các hàng cần đọc; tăng dần trong mỗi đoạn, không hàng nào có mặt hai lần.
    positions: Vec<u64>,
    /// Khúc hàng trong `positions`; khúc không vắt qua hai đoạn.
    chunks: Vec<Range<usize>>,
    data: Vec<OnceLock<Vec<u8>>>,
    row: usize,
    next: AtomicUsize,
    stop: AtomicBool,
    /// Số khúc đã xong theo đoạn, và lỗi đọc đầu tiên.
    done: Mutex<(Vec<usize>, Option<CacheError>)>,
    wake: Condvar,
    /// Đoạn chứa mỗi khúc.
    part_of: Vec<usize>,
}

/// Lượt đọc trước đang chạy. Bỏ nó thì các luồng dừng sau khúc đang đọc.
pub struct RowAhead {
    shared: Arc<Shared>,
    /// Khúc của từng đoạn.
    parts: Vec<Range<usize>>,
    head: Option<std::thread::JoinHandle<()>>,
}

fn worker(mut file: FileReader, s: &Shared) {
    loop {
        let at = s.next.fetch_add(1, Ordering::Relaxed);
        let Some(chunk) = s.chunks.get(at).filter(|_| !s.stop.load(Ordering::Relaxed)) else {
            return;
        };
        let mut out = vec![0u8; chunk.len() * s.row];
        let read = s.positions[chunk.clone()]
            .iter()
            .zip(out.chunks_mut(s.row))
            .try_for_each(|(&pos, dst)| file.read_at(pos, dst));
        let failed = read.is_err();
        let _ = s.data[at].set(out);
        let mut done = s.done.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(err) = read {
            done.1.get_or_insert(err);
        }
        done.0[s.part_of[at]] += 1;
        drop(done);
        s.wake.notify_all();
        if failed {
            return;
        }
    }
}

impl RowAhead {
    /// Bắt đầu đọc các hàng của `parts` chưa có trong `cache`. `None` khi ít hàng (đọc lúc gom là
    /// đủ nhanh) hoặc không tạo được luồng.
    pub(super) fn start(
        reader: &FileReader,
        cache: &RowCache,
        plan: GatherPlan,
        parts: &[Vec<u32>],
        threads: usize,
        hush: Option<Hush>,
    ) -> Option<Self> {
        const MIN_ROWS: usize = 4096;
        let mut seen = std::collections::HashSet::new();
        let mut positions = Vec::new();
        let mut chunks = Vec::new();
        let mut part_of = Vec::new();
        let mut spans = Vec::with_capacity(parts.len());
        for (part, rows) in parts.iter().enumerate() {
            let from = positions.len();
            for &row in rows {
                let key = RowKey {
                    table_base: plan.base,
                    row,
                };
                if u64::from(row) < plan.rows && seen.insert(row) && !cache.contains(key) {
                    positions.push(plan.base + u64::from(row) * plan.row_bytes as u64);
                }
            }
            positions[from..].sort_unstable();
            let first = chunks.len();
            for at in (from..positions.len()).step_by(CHUNK) {
                chunks.push(at..(at + CHUNK).min(positions.len()));
                part_of.push(part);
            }
            spans.push(first..chunks.len());
        }
        if threads < 2 || positions.len() < MIN_ROWS {
            return None;
        }
        let shared = Arc::new(Shared {
            data: chunks.iter().map(|_| OnceLock::new()).collect(),
            positions,
            chunks,
            row: plan.row_bytes,
            next: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            done: Mutex::new((vec![0; parts.len()], None)),
            wake: Condvar::new(),
            part_of,
        });
        let first = reader.reopen_buffered().ok()?;
        let s = shared.clone();
        // Tạo luồng mất khoảng 0,1 ms mỗi luồng khi đã nạp driver CUDA: để luồng đầu làm việc đó.
        let head = std::thread::Builder::new()
            .name("llmk-row-ahead".into())
            .spawn(move || {
                // Expert nhường ổ đĩa tới khi mọi hàng đã đọc.
                let _hush = hush;
                std::thread::scope(|scope| {
                    for _ in 1..threads {
                        let Ok(file) = first.reopen_buffered() else {
                            break;
                        };
                        let s = &s;
                        let spawned = std::thread::Builder::new()
                            .spawn_scoped(scope, move || worker(file, s));
                        if spawned.is_err() {
                            break;
                        }
                    }
                    worker(first, &s);
                });
            })
            .ok()?;
        Some(Self {
            shared,
            parts: spans,
            head: Some(head),
        })
    }

    /// Đợi đoạn `part` đọc xong rồi chép các hàng ở `positions` (tăng dần) vào `buf`. Hàng không
    /// có trong đoạn này và các đoạn trước, hoặc lượt đọc trước lỗi, thì đọc bằng `reader`.
    pub(super) fn fill(
        &self,
        part: usize,
        reader: &mut FileReader,
        positions: &[u64],
        buf: &mut [u8],
    ) -> Result<(), CacheError> {
        let s = &*self.shared;
        let broken = {
            let mut done = s.done.lock().unwrap_or_else(|e| e.into_inner());
            while done.1.is_none() && (0..=part).any(|k| done.0[k] < self.parts[k].len()) {
                done = s.wake.wait(done).unwrap_or_else(|e| e.into_inner());
            }
            done.1.is_some()
        };
        for (&pos, dst) in positions.iter().zip(buf.chunks_mut(s.row)) {
            match self.find(part, pos).filter(|_| !broken) {
                Some(src) => dst.copy_from_slice(src),
                None => reader.read_at(pos, dst)?,
            }
        }
        Ok(())
    }

    fn find(&self, part: usize, pos: u64) -> Option<&[u8]> {
        let s = &*self.shared;
        (0..=part).rev().find_map(|k| {
            let span = self.parts[k].clone();
            let chunks = &s.chunks[span.clone()];
            let at = chunks.partition_point(|c| s.positions[c.end - 1] < pos);
            let chunk = chunks.get(at)?;
            let i = s.positions[chunk.clone()].binary_search(&pos).ok()?;
            let data = s.data[span.start + at].get()?;
            Some(&data[i * s.row..(i + 1) * s.row])
        })
    }
}

impl Drop for RowAhead {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        if let Some(head) = self.head.take() {
            let _ = head.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_match_the_file_and_fall_back_for_other_rows() {
        const ROW: usize = 8;
        const ROWS: u32 = 20_000;
        let path = std::env::temp_dir().join(format!("llmk-ahead-{}.bin", std::process::id()));
        let bytes: Vec<u8> = (0..ROWS)
            .flat_map(|r| (u64::from(r) * 7919).to_le_bytes())
            .collect();
        std::fs::write(&path, [&[9u8; 5][..], &bytes].concat()).unwrap();
        let mut reader = FileReader::open(&path).unwrap();
        let plan = GatherPlan {
            base: 5,
            rows: u64::from(ROWS),
            row_bytes: ROW,
            ty: crate::GgmlType::F32,
        };
        let mut cache = RowCache::new(1 << 20);
        let known = RowKey {
            table_base: 5,
            row: 3,
        };
        cache.insert_row(known, vec![1; ROW]).unwrap();
        let parts = [
            (0..6000).map(|i| (i * 7) % ROWS).collect::<Vec<u32>>(),
            (0..6000).map(|i| (i * 11 + 1) % ROWS).collect(),
        ];
        let ahead = RowAhead::start(&reader, &cache, plan, &parts, 8, None).unwrap();
        assert!(ahead.find(1, plan.base + 3 * ROW as u64).is_none());
        for (k, rows) in parts.iter().enumerate() {
            let mut want: Vec<u32> = rows.clone();
            want.push(19_999);
            want.sort_unstable();
            want.dedup();
            let positions: Vec<u64> = want
                .iter()
                .map(|&r| plan.base + u64::from(r) * ROW as u64)
                .collect();
            let mut buf = vec![0u8; positions.len() * ROW];
            ahead.fill(k, &mut reader, &positions, &mut buf).unwrap();
            for (&r, got) in want.iter().zip(buf.chunks(ROW)) {
                assert_eq!(
                    got,
                    (u64::from(r) * 7919).to_le_bytes(),
                    "đoạn {k} hàng {r}"
                );
            }
        }
        assert!(RowAhead::start(&reader, &cache, plan, &[vec![1, 2]], 8, None).is_none());
        drop(ahead);
        drop(reader);
        let _ = std::fs::remove_file(&path);
    }
}
